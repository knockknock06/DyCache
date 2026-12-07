"""ALISA's token-level SWA and scheduling with the Fig. 18 FP16 KV format."""
import math
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
import triton
import triton.language as tl

from multimodel_engine import Engine
from multimodel_kernels import rotate

METHOD = 'alisa_swa_fp16'
KV_DTYPE = torch.float16
KV_BYTES = 2


@triton.jit
def gather_fp16(resident, staged, replay, ids, staging_rows, target,
                HISTORY: tl.constexpr, BATCH: tl.constexpr, WIDTH: tl.constexpr,
                ROWS: tl.constexpr, HOST_END: tl.constexpr, REPLAY_END: tl.constexpr,
                TILE_R: tl.constexpr, TILE_D: tl.constexpr):
    row = tl.program_id(0)*TILE_R+tl.arange(0, TILE_R)
    batch = tl.program_id(1)
    channel_tiles = tl.cdiv(WIDTH, TILE_D)
    kind = tl.program_id(2)//channel_tiles
    channel = (tl.program_id(2)%channel_tiles)*TILE_D+tl.arange(0, TILE_D)
    position = tl.load(ids+batch*ROWS+row, row < ROWS, 0)
    offset = ((batch*HISTORY+position[:, None]-HOST_END)*2+kind)*WIDTH+channel[None, :]
    valid = (row[:, None] < ROWS) & (channel[None, :] < WIDTH)
    value = tl.load(resident+offset, valid & (position[:, None] >= HOST_END), 0)
    if HOST_END:
        cold = (position >= REPLAY_END) & (position < HOST_END)
        slot = tl.load(staging_rows+batch*(ROWS//2)+row, (row < ROWS//2) & cold, 0)
        cold_offset = (slot[:, None]*2+kind)*WIDTH+channel[None, :]
        from_host = tl.load(staged+cold_offset, valid & cold[:, None], 0)
        value = tl.where(cold[:, None], from_host, value)
    if REPLAY_END:
        replay_offset = ((batch*REPLAY_END+position[:, None])*2+kind)*WIDTH+channel[None, :]
        restored = tl.load(replay+replay_offset, valid & (position[:, None] < REPLAY_END), 0)
        value = tl.where(position[:, None] < REPLAY_END, restored, value)
    out = ((kind*BATCH+batch)*WIDTH+channel[None, :]//128*128)*ROWS
    out += row[:, None]*128+channel[None, :]%128
    tl.store(target+out, value, valid)


class AlisaEngine(Engine):
    def __init__(self, key, context=15360, budget=1024, max_steps=80, fixed_75_hit=False):
        super().__init__(key, context, budget, max_steps)
        self.window = budget // 2
        self.fixed_75_hit = fixed_75_hit
        self.host_end = 0
        self.recompute_end = self.host_start = 0
        self.phase_number = 1
        self.study = {}

    def initialize_policy(self):
        # The paper scheduler is calibrated at the target operating point.
        # The base engine's fixed Quest miss ratio is not used.
        pass

    def release(self):
        for name in ('resident', 'host_kv', 'host_stage', 'device_stage', 'stage_stream',
                     'stage_ready', 'stage_free', 'scores', 'weights_to_expire', 'replay_ids',
                     'audit_scores', 'attention_kv'):
            setattr(self, name, None)
        super().release()

    def allocate(self, method, batch, audit=False):
        if method != METHOD:
            raise ValueError(method)
        self.B, self.method, self.audit, self.profile = batch, method, audit, False
        self.audit_rows = []
        total = self.context + self.max_steps
        old_end = self.host_end
        if self.fixed_75_hit and (self.budget % 4 or min(
                old_end, self.context-self.window+1-old_end) < self.budget//4):
            raise ValueError('The fixed 75% hit workload requires one quarter of the budget in each global tier')
        shape = (self.L, batch)
        self.resident = torch.empty(*shape, total-old_end, 2, self.D,
                                    device='cuda', dtype=KV_DTYPE)
        self.host_start = self.recompute_end
        if old_end:
            self.host_kv = torch.empty(*shape, old_end-self.host_start, 2, self.D, dtype=KV_DTYPE)
            stage_shape = (2, batch*self.window, 2, self.D)
            self.host_stage = torch.empty(*stage_shape, dtype=KV_DTYPE, pin_memory=True)
            self.device_stage = torch.empty(*stage_shape, dtype=KV_DTYPE, device='cuda')
            self.stage_stream = torch.cuda.Stream()
            self.stage_ready = [torch.cuda.Event() for _ in range(2)]
            self.stage_free = [torch.cuda.Event() for _ in range(2)]
            for event in self.stage_ready + self.stage_free:
                event.record()
        self.scores = torch.zeros(*shape, total, device='cuda')
        # Each expired dense-prefill attention row is needed only once.
        self.weights_to_expire = torch.empty(self.max_steps, *shape, self.context,
                                             device='cuda', dtype=torch.float16)
        self.attention_kv = torch.empty(2, batch, self.KH, self.budget, 128,
                                        device='cuda', dtype=torch.float16)
        self.reset_study()

    def reset_study(self):
        self.study = {'cpu_to_gpu_kv_bytes': [0]*self.max_steps,
                      'recomputed_kv_rows': [0]*self.max_steps}

    def _project_prompt(self, layer_index, x, positions):
        attn = self.layers[layer_index].self_attn
        hidden = self.layers[layer_index].input_layernorm(x)
        q = rotate(attn.q_proj(hidden).half(), positions, self.cos, self.sin, self.QH)
        k, v, _ = self.kv(layer_index, hidden)
        k = rotate(k, positions, self.cos, self.sin, self.KH)
        return q, k, v.reshape(-1, self.KH, 128)

    def _advance_prompt(self, layer, x, q, k, v, batch=1):
        with sdpa_kernel([SDPBackend.FLASH_ATTENTION]):
            out = F.scaled_dot_product_attention(
                q.reshape(batch, -1, self.QH, 128).transpose(1, 2),
                k.reshape(batch, -1, self.KH, 128).transpose(1, 2),
                v.reshape(batch, -1, self.KH, 128).transpose(1, 2),
                is_causal=True, enable_gqa=self.gqa,
            )
        x = x + layer.self_attn.o_proj(out.transpose(1, 2).reshape(-1, self.H).bfloat16())
        for start in range(0, len(x), 512):
            chunk = x[start:start+512]
            chunk.add_(layer.mlp(layer.post_attention_layernorm(chunk)))
        return x

    def _seed_scores(self, layer, sample, q, k):
        # SWA is seeded with the preceding window of exact causal-prefill
        # attention probabilities, reduced across query heads (Algorithm 1).
        first = self.context-self.window
        span = self.QH // self.KH
        keys = k.permute(1, 2, 0)
        positions = self.positions[:self.context]
        scores = self.scores[layer, sample, :self.context]
        for start in range(first, self.context, 16):
            end = min(start+16, self.context)
            queries = q[start:end].reshape(end-start, self.KH, span, 128)
            queries = queries.permute(1, 0, 2, 3).reshape(self.KH, -1, 128)
            logits = torch.bmm(queries, keys[:, :, :end]).float().mul_(128**-0.5)
            logits = logits.view(self.KH, end-start, span, end)
            mask = positions[:end][None, :] > positions[start:end, None]
            logits.masked_fill_(mask[None, :, None, :], -torch.inf)
            weights = logits.softmax(-1).mean((0, 2)).half()
            scores[:end].add_(weights.sum(0, dtype=torch.float32))
            expire = min(self.max_steps-(start-first), end-start)
            if expire > 0:
                dst = self.weights_to_expire[start-first:start-first+expire, layer, sample]
                dst.zero_()
                dst[:, :end].copy_(weights[:expire])

    def _store_prompt(self, layer, sample, k, v):
        keys, values = k.flatten(1), v.flatten(1)
        hot = self.resident[layer, sample, :self.context-self.host_end]
        hot[:, 0].copy_(keys[self.host_end:])
        hot[:, 1].copy_(values[self.host_end:])
        for start in range(self.host_start, self.host_end, 1024):
            end = min(start+1024, self.host_end)
            packed = torch.stack((keys[start:end], values[start:end]), dim=1)
            self.host_kv[layer, sample, start-self.host_start:end-self.host_start].copy_(packed)

    @torch.inference_mode()
    def prefill(self, prompts):
        start = time.perf_counter()
        seeds = []
        self.replay_ids = prompts[:, :self.recompute_end].cuda()
        for sample, prompt in enumerate(prompts):
            x = self.model.model.embed_tokens(prompt.cuda())
            for index, layer in enumerate(self.layers):
                q, k, v = self._project_prompt(index, x, self.positions[:self.context])
                self._seed_scores(index, sample, q, k)
                self._store_prompt(index, sample, k, v)
                x = self._advance_prompt(layer, x, q, k, v)
            logits = self.model.lm_head(self.model.model.norm(x[-1:]))
            if not torch.isfinite(logits).all().item():
                raise RuntimeError('Nonfinite prefill logits')
            seeds.append(logits.argmax(-1))
            print('PREFILL', self.key, self.method, sample+1, '/', self.B, flush=True)
        if self.audit:
            self.audit_scores = self.scores.clone()
        torch.cuda.synchronize()
        self.prefill_seconds = time.perf_counter()-start
        return torch.cat(seeds)

    def _replay(self, last_layer):
        """Replay the deleted causal prefix from its original token IDs."""
        if last_layer < 0:
            return ()
        per_layer = []
        positions = self.positions[:self.recompute_end].repeat(self.B)
        x = self.model.model.embed_tokens(self.replay_ids).flatten(0, 1)
        for index in range(last_layer+1):
            q, k, v = self._project_prompt(index, x, positions)
            kv = torch.stack((k.flatten(1), v.flatten(1)), dim=1)
            per_layer.append(kv.view(self.B, self.recompute_end, 2, self.D))
            if index < last_layer:
                x = self._advance_prompt(self.layers[index], x, q, k, v, self.B)
        return per_layer

    def _prefetch(self, layer, cpu_global, bounds, step):
        slot = layer % 2
        self.stage_ready[slot].synchronize()
        total = 0
        for sample, (begin, end) in enumerate(bounds[layer]):
            ids = cpu_global[layer, sample, begin:end]
            if end > begin:
                torch.index_select(self.host_kv[layer, sample], 0, ids-self.host_start,
                                   out=self.host_stage[slot, total:total+len(ids)])
                total += len(ids)
            self.study['recomputed_kv_rows'][step] += begin
        with torch.cuda.stream(self.stage_stream):
            self.stage_stream.wait_event(self.stage_free[slot])
            self.device_stage[slot, :total].copy_(self.host_stage[slot, :total], non_blocking=True)
            self.stage_ready[slot].record()
        self.study['cpu_to_gpu_kv_bytes'][step] += total*2*self.D*KV_BYTES

    def _gather(self, layer, indices, staging_rows, replayed):
        source = self.resident[layer]
        slot = layer % 2
        stage = self.device_stage[slot] if self.host_end else source
        use_replay = layer < len(replayed)
        if self.host_end:
            torch.cuda.current_stream().wait_event(self.stage_ready[slot])
        gather_fp16[(triton.cdiv(self.budget, 16), self.B, 2*triton.cdiv(self.D, 256))](
            source, stage, replayed[layer] if use_replay else source, indices,
            staging_rows if self.host_end else indices, self.attention_kv,
            source.shape[1], self.B, self.D, self.budget, self.host_end,
            self.recompute_end, 16, 256,
        )
        if self.host_end:
            self.stage_free[slot].record()
        return self.attention_kv

    def _attend(self, q, packed):
        grouped_q = q.reshape(self.B, self.KH, self.QH//self.KH, 128)
        k, v = packed.unbind(0)
        logits = torch.matmul(grouped_q, k.transpose(-1, -2)).float().mul_(128**-0.5)
        prob = logits.softmax(-1)
        out = torch.matmul(prob.half(), v).reshape(self.B, self.H)
        return out, prob.mean((1, 2)), k, v

    @torch.inference_mode()
    def decode(self, tokens, step):
        position = self.context+step
        local_start = position-self.window+1
        with self.phase('swa_selection'):
            scores = self.scores[:, :, :local_start]
            if self.fixed_75_hit:
                quota = self.budget//4
                miss_ids = scores[:, :, :self.host_end].topk(quota, sorted=False).indices
                hit_ids = scores[:, :, self.host_end:].topk(quota, sorted=False).indices+self.host_end
                global_ids = torch.cat((miss_ids, hit_ids), dim=-1)
            else:
                global_ids = scores.topk(self.window, sorted=False).indices
            staging_rows = None
            if self.host_end:
                global_ids = global_ids.sort(dim=-1).values
                cold = (global_ids >= self.recompute_end) & (global_ids < self.host_end)
                staging_rows = (cold.flatten(1).cumsum(-1, dtype=torch.int32)-1).view_as(global_ids)
                cpu_global = global_ids.cpu()
                limits = torch.tensor([self.recompute_end, self.host_end]).expand(self.L, self.B, -1)
                bounds = torch.searchsorted(cpu_global, limits.contiguous()).tolist()
            local = self.positions[local_start:position+1].expand(self.L, self.B, -1)
            indices = torch.cat((global_ids, local), dim=-1)
        with self.phase('token_recompute'):
            last = -1
            if self.host_end:
                self._prefetch(0, cpu_global, bounds, step)
            if self.recompute_end:
                last = max((layer for layer, ranges in enumerate(bounds)
                            if any(begin for begin, _ in ranges)), default=-1)
            replayed = self._replay(last)
        x = self.model.model.embed_tokens(tokens)
        positions = self.positions[position:position+1].expand(self.B)
        for index, layer in enumerate(self.layers):
            with self.phase('qkv_projection'):
                h = layer.input_layernorm(x)
                q = rotate(layer.self_attn.q_proj(h).half(), positions, self.cos, self.sin, self.QH)
                k, v, _ = self.kv(index, h)
                k = rotate(k, positions, self.cos, self.sin, self.KH).flatten(1)
                kv = torch.stack((k, v), dim=1)
            with self.phase('kv_cache_write_gather'):
                self.resident[index, :, position-self.host_end].copy_(kv)
                packed = self._gather(index, indices[index],
                                      None if staging_rows is None else staging_rows[index], replayed)
                if self.host_end and index+1 < self.L:
                    self._prefetch(index+1, cpu_global, bounds, step)
            with self.phase('attention_and_score_update'):
                out, weights, gathered_k, gathered_v = self._attend(q, packed)
                self.scores[index, :, :self.context].sub_(self.weights_to_expire[step, index])
                self.scores[index].scatter_add_(1, indices[index], weights)
            if self.audit:
                ref = F.scaled_dot_product_attention(
                    q[:, :, None], gathered_k, gathered_v, enable_gqa=self.gqa,
                ).reshape(self.B, self.H)
                rel = ((out.float()-ref.float()).norm()/ref.float().norm().clamp_min(1e-6)).item()
                assert math.isfinite(rel) and rel < .015, (self.key, index, step, rel)
                assert (global_ids[index] < local_start).all().item()
                if self.fixed_75_hit:
                    assert all(end == self.budget//4 for _, end in bounds[index])
                assert torch.isfinite(weights).all().item()
                audit = self.audit_scores[index]
                audit[:, :self.context] -= self.weights_to_expire[step, index].float()
                audit.scatter_add_(1, indices[index], weights)
                assert torch.allclose(audit, self.scores[index], atol=2e-5, rtol=1e-5)
                self.audit_rows.append({'layer': index, 'step': step, 'sdpa_relative_l2': rel})
            with self.phase('output_projection_mlp'):
                x = x + layer.self_attn.o_proj(out.bfloat16())
                x = x + layer.mlp(layer.post_attention_layernorm(x))
        with self.phase('lm_head'):
            self.last_logits = self.model.lm_head(self.model.model.norm(x)).float()
        return self.last_logits.argmax(-1)
