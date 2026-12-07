"""Capacity and restoration settings for the sequence-length sweep."""

from sequence_length import compute_ms_total, compute_per_layer, method_restore, storage_for


class Args:
    attention_budget_ratio = 0.07
    ours_restore_min = 5
    ours_restore_anchor_seq_len = 1000
    ours_restore_growth_per_1k = 25.0 / 7.0
    hidden_size = 4096
    num_heads = 32
    num_kv_heads = 32
    num_layers = 32
    intermediate_size = 11008
    bytes_per_element = 2
    kv_fraction = 0.10
    hidden_fraction = 0.90


def restore_for(args, seq_len, method):
    if method == "Ours":
        offset_1k = (seq_len - args.ours_restore_anchor_seq_len) / 1000.0
        return max(0, int(round(args.ours_restore_min + offset_1k * args.ours_restore_growth_per_1k)))
    return method_restore(args, seq_len, method)
