"""EXP-14 A. Logical-order PyTorch replay of the frozen PG-19 windows."""
import math
import random
from collections import Counter
from statistics import fmean, stdev

import torch
from transformers import DynamicCache

from exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze import _fake_pages10
from exp_11_quality import _prefill
from exp_12_part_a import _tail
from exp_13_quality import _copy_cache


SEEDS = (101, 102, 103, 104, 105)
BASE = ("Unconstrained", "Shared_PA", "Layer_b")
FIELDS = ("KLD", "PPL")


def _shuffle(state, heads, seed):
    rng = random.Random(seed)
    out = []
    for i in range(0, len(state), 2 * heads):
        pairs = list(zip(state[i:i+heads], state[i+heads:i+2*heads], strict=True))
        bucket_counts = Counter(pairs)
        rng.shuffle(pairs)
        k, v = zip(*pairs)
        out.extend(k)
        out.extend(v)
        if Counter(zip(out[i:i+heads], out[i+heads:i+2*heads])) != bucket_counts:
            raise RuntimeError("Layer bucket histogram changed")
    return tuple(out)


class _TailCache(DynamicCache):
    """Read both widths from one prefix. Materialize only the layer in use."""
    def __init__(self, cache):
        super().__init__()
        self.layers = cache.layers
        self.high = []
        for layer in self.layers:
            pair = []
            for raw, axis in ((layer.keys, "channel"), (layer.values, "token")):
                high = raw.clone()
                pages = raw[:, :, 128:-128].unflatten(2, (-1, 128))
                hi = high[:, :, 128:-128].unflatten(2, (-1, 128))
                hi.copy_(_fake_pages10(pages, 4, 128, axis, "BF16_32b"))
                pages.copy_(_fake_pages10(pages, 2, 128, axis, "BF16_32b"))
                pair.append(high)
            self.high.append(pair)

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        layer = self.layers[layer_idx]
        return tuple(torch.cat((torch.where(self.mask[layer_idx, kv], high, low), tail), -2)
                     for kv, (high, low, tail) in enumerate(zip(
                         self.high[layer_idx], (layer.keys, layer.values), (key_states, value_states))))


def _book(model, tokens, masks):
    cache, last = _prefill(model, tokens[:-256])
    targets = torch.tensor(tokens[-256:], device=model.device)
    tail = targets[None, :-1]
    first = model.lm_head(last[:, -1]).float().log_softmax(-1).gather(1, targets[:1, None])
    ref = _tail(model, _copy_cache(cache, False), tail).float().log_softmax(-1)
    prob = ref.exp()
    live = _TailCache(cache)
    scores = []
    for mask in masks.values():
        live.mask = mask
        q = _tail(model, live, tail).float().log_softmax(-1)
        # The first prediction is the identical, unmodified prefill logit.
        kl = ref.new_zeros(())
        for i in range(0, 255, 32):
            kl += (prob[i:i+32] * (ref[i:i+32] - q[i:i+32])).sum()
        nll = -torch.cat((first, q.gather(1, targets[1:, None]))).mean()
        scores.append(torch.stack((kl / 256, nll)))
        del q
    return {s: dict(KLD=kl, PPL=math.exp(nll))
            for s, (kl, nll) in zip(masks, torch.stack(scores).tolist())}


def _mean(rows):
    return {k: fmean(r[k] for r in rows) for k in FIELDS}


def _spread(rows):
    out = {}
    for k in FIELDS:
        x = [r[k] for r in rows]
        out[k] = dict(mean=fmean(x), std=stdev(x), min=min(x), max=max(x))
    return out


def _summarize(rows):
    per_seed = {str(s): _mean([r["WithinLayer_Shuffle"][str(s)] for r in rows]) for s in SEEDS}
    means = {k: _mean([r[k] for r in rows]) for k in BASE}
    means["WithinLayer_Shuffle"] = _mean(per_seed.values())
    u, pa, lb, sh = (means[k]["KLD"] for k in (*BASE, "WithinLayer_Shuffle"))
    return dict(n=len(rows), per_book=rows, mean=means, per_seed=per_seed,
                shuffle_summary=_spread(per_seed.values()),
                KLD_decomposition=dict(
                    Layer_b_minus_Shuffle=lb-sh, Shuffle_minus_Unconstrained=sh-u,
                    Layer_b_minus_Unconstrained=lb-u, Shared_PA_minus_Unconstrained=pa-u,
                    Layer_b_minus_Shared_PA=lb-pa, Shuffle_minus_Shared_PA=sh-pa,
                    Unconstrained_reduction_vs_Shuffle_pct=100*(1-u/sh),
                    Shuffle_minus_Unconstrained_share_of_Layer_b_gap=(sh-u)/(lb-u) if lb != u else None,
                    Layer_b_minus_Shuffle_share_of_Layer_b_gap=(lb-sh)/(lb-u) if lb != u else None))


@torch.inference_mode()
def run(model, books, tables, result, save):
    heads = model.config.num_key_value_heads
    layouts = {}
    for b in ("2.625", "3.000"):
        tab = tables[b]
        states = layouts[b] = {name: tuple(tab[key]) for name, key in
                               zip(BASE, ("NLGN_Unverified", "Shared_PA", "Layer_b"))}
        states.update({s: _shuffle(states["Unconstrained"], heads, s) for s in SEEDS})
        result.setdefault(b, {})
    masks = {s: torch.tensor(s, device=model.device, dtype=torch.bool).view(-1, 2, heads, 1, 1)
             for s in dict.fromkeys(s for v in layouts.values() for s in v.values())}
    for n in (4096, 16384):
        if all(str(n) in result[b] for b in layouts):
            continue
        rows = {b: [] for b in layouts}
        for book in books:
            values = _book(model, book["ids"][-n:], masks)
            for b, states in layouts.items():
                shuffled = {str(s): values[states[s]] for s in SEEDS}
                rows[b].append(dict(id=book["id"], WithinLayer_Shuffle=shuffled,
                                    shuffle_summary=_spread(shuffled.values()),
                                    **{k: values[states[k]] for k in BASE}))
        for b in layouts:
            result[b][str(n)] = _summarize(rows[b])
        save()
    return 0
