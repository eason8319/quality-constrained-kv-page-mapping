"""EXP-13 M2. Score native logical and once-permuted weights on frozen Dev_Val."""
import copy
import itertools
from statistics import fmean

import torch
from transformers import AutoTokenizer

import exp_12_part_a as a
from exp_11_quality import _baseline, _prefill


def _logical_ranges(table, heads):
    # Contiguous runs in the original order. No head reindexing at evaluation.
    layers = []
    for i in range(0, len(table), 2 * heads):
        pairs = zip(table[i:i + heads], table[i + heads:i + 2 * heads])
        groups, first = [], 0
        for pair, items in itertools.groupby(pairs):
            end = first + len(list(items))
            groups.append((first, end, tuple(4 if x == 3 else 2 for x in pair)))
            first = end
        layers.append(groups)
    return layers


def _copy_cache(cache, clone_data):
    live = copy.copy(cache)
    live.layers = [copy.copy(layer) for layer in cache.layers]
    if clone_data:
        for layer in live.layers:
            layer.keys = layer.keys.clone()
            layer.values = layer.values.clone()
    return live


def _pg_prefix(model, ids):
    tokens = torch.tensor([ids], device=model.device)
    out = model.model(input_ids=tokens[:, :-256], use_cache=True)
    return out.past_key_values, out.last_hidden_state, tokens[:, -256:-1]


def _logical_pg(model, book, n, layouts, control, compare_spa):
    cache, pre, tail = _pg_prefix(model, book["ids"][-n:])
    # DynamicLayer appends with cat, replacing tensors only in the copied layers.
    ref = a._tail(model, _copy_cache(cache, False), tail)
    row = dict(id=book["id"])
    if compare_spa:
        spa = a._apply_physical_cache(_copy_cache(cache, True), layouts["Shared_PA"])
        row["Shared_PA"] = a._kld(ref, a._tail(model, spa, tail))
        del spa
    logits = a._tail(model, a._apply_physical_cache(cache, layouts["logical"]), tail)
    row["logical"] = a._kld(ref, logits)
    return row, ref.cpu(), (pre.cpu(), logits.cpu()) if control else None


def _offline_pg(model, book, n, ranges, stored):
    row, ref, control = stored
    cache, pre, tail = _pg_prefix(model, book["ids"][-n:])
    logits = a._tail(model, a._apply_physical_cache(cache, ranges), tail)
    row["offline"] = a._kld(ref.to(model.device), logits)
    if control is None:
        return row, None
    logical_pre, logical_logits = (x.to(model.device) for x in control)
    tail_peak = (logical_logits.float() - logits.float()).abs().amax()
    peak = tail_peak
    # Match EXP-12 A2 over all 4095 causal positions, including the BF16 prefix.
    for i in range(0, pre.size(1), 32):
        p = model.lm_head(pre[:, i:i + 32])
        q = model.lm_head(logical_pre[:, i:i + 32])
        peak = torch.maximum(peak, (p.float() - q.float()).abs().amax())
    return row, dict(id=book["id"], max_abs_logits=peak.item(), tail_max_abs_logits=tail_peak.item(),
                     KLD_logical=row["logical"], KLD_offline=row["offline"],
                     abs_KLD_difference=abs(row["logical"] - row["offline"]))


def _uuid(model, tok, sample, layouts):
    e08 = _baseline().e08
    end = sample["meta"]["stage1_end"]
    cache, _ = _prefill(model, sample["ids"][:end])
    tail = torch.tensor([sample["ids"][end:]], device=model.device)
    row = dict(id=sample["meta"]["id"])
    for i, (name, ranges) in enumerate(layouts.items()):
        live = _copy_cache(cache, True) if i + 1 < len(layouts) else cache
        a._apply_physical_cache(live, ranges)
        hidden = model.model(input_ids=tail, past_key_values=live, use_cache=True).last_hidden_state
        first = model.lm_head(hidden[:, -1:])
        text = e08.greedy08(model, tok, live, first, 48, True)[0]
        score = e08._b_score08(text, sample["expected"])
        row[name] = score["Exact_Match"]
        row[name+"_scores"] = score
        del live
    return row


def _means(rows, factor=1):
    return {key: factor * fmean(row[key] for row in rows)
            for key in ("logical", "offline", "Shared_PA")}


@torch.inference_mode()
def run(arch, spec, tables, result, save, model=None):
    """Leave the model in physical order for reuse by M3b."""
    val = a.read(a.ROOT / a.OLD / "private" / f"data-{arch}.json")["val"]
    books = val["dense"]
    uuids = next(iter(val["uuid"].values())) if arch != "mistral" else []
    if (val["split"]["test_split_touched"] or len(books) != 16
            or [s["id"] for s in books] != val["split"]["pg19_frozen_ids"]
            or (arch != "mistral" and (len(uuids) != 16
                or [s["meta"]["id"] for s in uuids] != val["split"]["uuid_ids"]))):
        raise ValueError("Frozen Dev_Val cohort mismatch")
    frozen = tables["3.000"]
    lut, perm = frozen["NLGN_Unverified"], frozen["NLGN_Unverified_physical_to_logical"]
    layouts = {name: _logical_ranges(state, spec["shape"][2])
               for name, state in (("logical", lut), ("Shared_PA", frozen["Shared_PA"]))}
    ranges = a._bucket_ranges(lut, perm)
    if model is None:
        model = a._load_model(spec)
    tok = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True) if uuids else None
    result.update(split="Dev_Val", budget="3.000", W=1, runtime_inverse_gather=False,
                  KLD_reference="Logical dense BF16 at each reduction setting",
                  suffix_targets=256, m2a={}, m2b={"pg19": {}})
    cohorts = ((False, 4096, books[:4]), (True, 4096, books), (True, 16384, books))
    mm = torch.backends.cuda.matmul
    logical = {}
    try:
        for flag, n, samples in cohorts:
            mm.allow_bf16_reduced_precision_reduction = flag
            for i, book in enumerate(samples):
                logical[flag, n, i] = _logical_pg(model, book, n, layouts, n == 4096 and i < 4, flag)
        uuid_rows = [_uuid(model, tok, s, layouts) for s in uuids]
        a._offline(model, perm)
        for flag, n, samples in cohorts:
            mm.allow_bf16_reduced_precision_reduction = flag
            controls, rows = [], []
            for i, book in enumerate(samples):
                row, error = _offline_pg(model, book, n, ranges, logical.pop((flag, n, i)))
                rows.append(row)
                if error is not None:
                    controls.append(error)
            if controls:
                un, off = (fmean(r[k] for r in controls) for k in ("KLD_logical", "KLD_offline"))
                result["m2a"][str(flag).lower()] = dict(
                    allow_bf16_reduced_precision_reduction=flag, n=4, context=4096,
                    compared_positions_per_book=4095, KLD_logical=un, KLD_offline=off,
                    abs_KLD_difference=abs(un - off),
                    max_per_book_abs_KLD_difference=max(r["abs_KLD_difference"] for r in controls),
                    max_abs_logits=max(r["max_abs_logits"] for r in controls), per_book=controls)
            if flag:
                means = _means(rows)
                drift = 100 * (means["offline"] / means["logical"] - 1)
                result["m2b"]["pg19"][str(n)] = dict(
                    n=len(rows), mean_KLD=means, relative_KLD_drift_pct=drift,
                    offline_minus_Shared_PA_KLD=means["offline"] - means["Shared_PA"], per_book=rows)
            save()
            if n == 16384 and drift > 10:
                raise RuntimeError(f"KILL: {arch} offline 16K PG-19 KLD worsened {drift:.6f}%")
        if uuids:
            for sample, row in zip(uuids, uuid_rows):
                row.update(_uuid(model, tok, sample, {"offline": ranges}))
            means = _means(uuid_rows, 100)
            drop = means["logical"] - means["offline"]
            result["m2b"]["uuid_16k"] = dict(
                n=len(uuid_rows), needle_count=int(next(iter(val["uuid"]))), EM_pt=means,
                mean_scores={k:{field:fmean(r[k+"_scores"][field] for r in uuid_rows)
                                for field in ("Exact_Match","Clean_EM","Char_Acc")} for k in means},
                UUID_drop_pt=drop, offline_minus_Shared_PA_pt=means["offline"] - means["Shared_PA"],
                per_prompt=uuid_rows)
            save()
            if drop >= 12.5:
                raise RuntimeError(f"KILL: {arch} offline 16K UUID dropped {drop:g} pt")
    finally:
        mm.allow_bf16_reduced_precision_reduction = True
    return model
