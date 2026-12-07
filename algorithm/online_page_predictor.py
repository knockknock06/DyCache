"""Reference implementation of the online KV-page predictor + resident-set manager
used in the h->KV conversion experiments.

Problem setting
---------------
A page-sparse attention method (e.g. Quest) scores every KV page (16 tokens/page)
at each decode step and attends only to the top-K pages. We keep just a small
fraction (e.g. 10% of current pages) of the KV cache materialized ("resident");
all other pages exist only as hidden states and must be converted (hidden->KV)
before they can be attended to. The predictor decides, before each step, which
pages to keep resident so that (a) the pages the sparse method will actually
select are already materialized (few misses), and (b) pages are not needlessly
converted back and forth (little churn).

Scheme (per attention head, all strictly causal):
  score:      sumwin_w4_t16 -- score_t(p) = sum_{i=1..W} exp(-rank_{t-i}(p) / tau),
              where rank_{t-i}(p) is page p's position in the sparse method's own
              full page ranking at step t-i (a free byproduct of its scoring).
              Only the last W steps are kept; there is NO unbounded accumulation.
              This recency-only design is what fixes the stale-LFU failure mode
              (54% of the LFU baseline's misses were pages selected at t-1 that
              old high-count pages crowded out of the cache).
  warmup:     for the first `warmup` steps keep ALL pages resident. Right after
              prefill the full KV is on the GPU anyway, so eviction can simply be
              delayed while (i) the post-prefill attention re-organization -- which
              no causal predictor can track -- plays out, and (ii) the rank window
              fills up. Costs no compute; only delays memory release.
  admission:  hysteresis -- a non-resident page is prefetched only when its score
              rank enters top-A with A ~= K (the selection size), NOT whenever it
              enters top-capacity. Pages oscillating around the capacity boundary
              (rank ~cap +/- 20) never trigger transfers; without this, boundary
              thrashing was ~95% of all conversions.
  miss:       selected-but-not-resident pages are converted on demand (this is the
              only synchronous, critical-path cost) and then inserted into the
              resident set -- the conversion is already paid, keep it.
  eviction:   free (drop / demote to hidden state). Always evicts the lowest-score
              resident and never exceeds capacity; selected pages are protected
              when the selection fits. If selection exceeds capacity, retain the
              highest-scored selected pages and treat the rest as transient demand.

Per-step cost is O(P) (P = current page count): one table lookup, one W-row sum,
two argpartitions. State is W*P floats + one resident bitmap.

Causality: the prediction/prefetch decision for step t uses only rankings from
steps t-1..t-W. The current step's selection is touched only by the on-demand
miss path (a reaction, not a prediction) and by bookkeeping that affects step t+1
onwards.

Usage (simulation over one head's log):
  python online_page_predictor.py LOG.jsonl [--cap-ratio 0.10] [--sel-ratio 0]
    --sel-ratio 0 (default): use the logged selected_chunks (fixed token budget);
    --sel-ratio 0.07: re-derive selection as top-ceil(0.07 * current_pages) of the
    logged ranking (dynamic budget scenario).
Log format: one JSON line per decode step with num_chunks, ranked_chunks (FULL
ranking of all existing pages), and selected_chunks.
"""
import argparse
import json
import math

import numpy as np

# Sentinel rank for pages absent from a ranking (weight table maps it to 0.0).
ABSENT = 30000


class OnlinePagePredictor:
    """Per-(layer, head) resident-set manager.

    Call order per decode step t:
        observe_prev_ranking(ranking of step t-1)   # causal input
        prefetch = begin_step(num_pages, K)         # predict + admit, BEFORE attention
        ... sparse attention runs, selects pages ...
        missed = end_step(selected_pages)           # on-demand conversions, AFTER
    `prefetch` conversions can run asynchronously; `missed` are critical-path.
    """

    def __init__(self, tau=16.0, window=4, warmup=128, cap_ratio=0.10, cap_floor=0,
                 admit_extra=1.0, max_pages=8192):
        self.tau = tau                    # rank->weight temperature (insensitive in 8..32)
        self.window = window              # W: how many recent rankings to sum
        self.warmup = warmup              # delayed-eviction steps (0 = strict budget from step 0)
        self.cap_ratio = cap_ratio        # resident capacity = ceil(cap_ratio * current pages)
        self.cap_floor = cap_floor        # optional floor, e.g. 2*K, guards short sequences
        self.admit_extra = admit_extra    # A = ceil(admit_extra * K); keep 1.0 when capacity < 2K
        # Precomputed rank->weight table: w[r] = exp(-r/tau); deep ranks contribute 0.
        self.wtab = np.exp(-np.arange(ABSENT + 1) / tau).astype(np.float32)
        self.wtab[2048:] = 0.0
        # Ring buffer of the last W rank-weight rows (row i overwritten every W steps).
        self.buf = np.zeros((window, max_pages), np.float32)
        # Which pages currently have materialized KV.
        self.resident = np.zeros(max_pages, bool)
        self.t = 0                        # current decode step
        self.cap = 0                      # capacity decided in begin_step, reused in end_step

    # ---- causal input: the PREVIOUS step's full page ranking ----
    def observe_prev_ranking(self, ranked_pages):
        """Convert step t-1's ranking into weights and push into the ring buffer."""
        row = np.full(self.buf.shape[1], ABSENT, np.int32)
        row[np.asarray(ranked_pages, np.int32)] = np.arange(len(ranked_pages))
        self.buf[(self.t - 1) % self.window] = self.wtab[row]

    def _score(self):
        # sumwin score: sum of exp(-rank/tau) over the last W steps. Pages that were
        # consistently near the top score high; a single lucky rank scores low.
        return self.buf.sum(axis=0)

    # ---- prediction phase: run BEFORE step t's attention ----
    def begin_step(self, num_pages, selection_size):
        """Decide prefetches for step t. Returns page ids to convert hidden->KV
        (asynchronously). Uses only information from steps < t."""
        cap = max(int(math.ceil(num_pages * self.cap_ratio)), self.cap_floor)
        self.cap = cap
        if self.t < self.warmup:
            # Delayed eviction: everything stays resident, no conversions, and the
            # ring buffer keeps warming up in observe_prev_ranking().
            self.resident[:num_pages] = True
            return []
        score = self._score()
        if self.t == self.warmup:
            # One-time shrink from full residency down to capacity. Eviction is free,
            # so this transition costs no conversions.
            self.resident[:] = False
            self.resident[np.argpartition(-score[:num_pages], cap - 1)[:cap]] = True
        # Hysteresis admission: only pages whose score-rank enters top-A are pulled in.
        # A ~= selection size K, NOT the (much larger) capacity -- pages hovering near
        # the capacity boundary are irrelevant to the top-K selection and admitting
        # them is pure churn.
        A = min(int(math.ceil(selection_size * self.admit_extra)), cap)
        top_a = np.argpartition(-score[:num_pages], A - 1)[:A]
        cand = top_a[~self.resident[top_a]]
        if len(cand):
            self._evict(score, int(self.resident.sum()) + len(cand) - cap)
            self.resident[cand] = True
        return cand.tolist()  # -> asynchronous hidden->KV conversions (prefetch)

    # ---- reaction phase: run AFTER the sparse method picked step t's pages ----
    def end_step(self, selected_pages):
        """Account for step t's actual selection. Returns missed page ids: these were
        converted on demand (critical path). When demand exceeds capacity, only
        the highest-scored selected pages can remain resident afterwards."""
        sel = np.asarray(selected_pages, np.int32)
        missed = sel[~self.resident[sel]]
        if self.t >= self.warmup and len(sel) > self.cap:
            # A shared physical page can be requested by many query heads. The
            # selection union may exceed the resident capacity; retaining all of
            # it would make the simulation silently violate the cache budget.
            score = self._score()
            keep = sel[np.argpartition(-score[sel], self.cap - 1)[:self.cap]]
            self.resident[:] = False
            self.resident[keep] = True
            self.t += 1
            return missed.tolist()
        if self.t >= self.warmup and len(missed):
            score = self._score()
            score[sel] = np.inf  # pages needed THIS step are never eviction victims
            self._evict(score, int(self.resident.sum()) + len(missed) - self.cap)
        # Miss-insert: the conversion is already paid; keeping the page costs nothing
        # and hot pages tend to be re-selected soon.
        self.resident[missed] = True
        self.t += 1
        return missed.tolist()

    def _evict(self, score, overflow):
        """Drop the `overflow` lowest-score residents (free: KV is discarded/demoted)."""
        if overflow <= 0:
            return
        res_idx = np.flatnonzero(self.resident)
        order = res_idx[np.argsort(score[res_idx])]
        self.resident[order[:overflow]] = False


def simulate(path, cap_ratio, sel_ratio, warmup=128):
    """Replay one head's ranking log through the predictor and report the average
    per-step conversion volume (prefetch + miss) and its critical-path miss part."""
    recs = []
    with open(path) as f:
        for line in f:
            if line.strip():
                recs.append(json.loads(line))
    T = len(recs)
    pred = OnlinePagePredictor(cap_ratio=cap_ratio, warmup=warmup)
    conv = miss = 0
    for t, r in enumerate(recs):
        if t > 0:
            pred.observe_prev_ranking(recs[t - 1]["ranked_chunks"])
        n = int(r["num_chunks"])
        if sel_ratio > 0:
            # Dynamic-budget scenario: selection = top-ceil(sel_ratio * pages) of the
            # logged ranking (valid because the sparse method's selection is exactly
            # its ranking prefix; verified for Quest).
            k = int(math.ceil(n * sel_ratio))
            sel = r["ranked_chunks"][:k]
        else:
            sel = r.get("selected_chunks_by_rank") or r["selected_chunks"]
        prefetched = pred.begin_step(n, len(sel))
        missed = pred.end_step(sel)
        if t >= warmup:  # steady-state accounting only (warmup converts nothing)
            conv += len(prefetched) + len(missed)
            miss += len(missed)
    steps = T - warmup
    print(f"steps={steps} conv={conv*16/steps:.1f} tok/step (miss {miss*16/steps:.1f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("log")
    ap.add_argument("--cap-ratio", type=float, default=0.10)
    ap.add_argument("--sel-ratio", type=float, default=0.0)
    a = ap.parse_args()
    simulate(a.log, a.cap_ratio, a.sel_ratio)
