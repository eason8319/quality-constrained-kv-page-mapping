"""EXP-13 M1 and M3 reductions over measured cells. No GPU or dataset access."""
from collections import defaultdict
from statistics import fmean


UNC = ("Unconstrained_Split", "Unconstrained_FusedLUT", "Unconstrained_HoistedLUT")
SPA = ("Shared_PA_2bucket", "Shared_PA_FusedLUT", "Shared_PA_HoistedLUT")
DENSE = "BF16_Dense"
ENDPOINTS = ("Uniform_2g128", "Uniform_4g128", DENSE)
BEST = {"Best_Unc": UNC, "Best_Dual_Unc": (UNC[0], UNC[2]), "Best_SPA": SPA}


def _timings(layouts):
    return {name: row["full_model"]["median_us"] for name, row in layouts.items()}


def _best(us):
    return {k: min(us[name] for name in names) for k, names in BEST.items()
            if all(name in us for name in names)}


def _ratios(us):
    best = _best(us)
    return dict(Best_Unc_to_Best_SPA=best["Best_Unc"] / best["Best_SPA"],
                Best_Dual_Unc_to_Best_SPA=best["Best_Dual_Unc"] / best["Best_SPA"],
                **{key + "_us": value for key, value in best.items()})


def _delta(current, prior):
    a, b = dict(current, **_best(current)), dict(prior, **_best(prior))
    return {mode: dict(Budget_Verify_us=b[mode], delta_us=a[mode] - b[mode],
                       delta_pct=100 * (a[mode] / b[mode] - 1))
            for mode in (*UNC, *SPA, *BEST) if mode in a and mode in b}


def _stats(values):
    return dict(n=len(values), mean=fmean(values), min=min(values), max=max(values))


def _aggregate(rows):
    groups = {name: defaultdict(list) for name in ("by_budget_batch", "by_batch")}
    for key, ratios, deltas in rows:
        budget, _, batch = key.split("/")
        groups["by_budget_batch"][budget + "/" + batch].append((ratios, deltas))
        groups["by_batch"][batch].append((ratios, deltas))
    def reduce(cells):
        stats = {label: _stats([ratios[label] for ratios, _ in cells]) for label in cells[0][0]}
        comparisons = defaultdict(lambda: defaultdict(list))
        for _, deltas in cells:
            for source, changes in deltas.items():
                for mode, delta in changes.items():
                    comparisons[source][mode].append(delta)
        for source, modes in comparisons.items():
            stats[source] = {mode: {k: _stats([v[k] for v in values]) for k in ("delta_us", "delta_pct")}
                             for mode, values in modes.items()}
        return stats
    return {group: {key: reduce(cells) for key, cells in sorted(cases.items())}
            for group, cases in groups.items()}


def _compose(cell, writes, nonattention):
    layouts = {}
    for name, timing in cell["layouts"].items():
        cost = writes["append_us"] if name == DENSE else writes["write_amortized_us"]
        attn = timing["full_model"]["median_us"]
        total = nonattention + attn + cost
        mode = "resident_cuda_graph" if timing["mode"] == "resident_cuda_graph" else "sum_per_layer"
        layouts[name] = dict(attention_mode=mode, kv_bytes=timing["full_model"]["kv_bytes"],
                             nonattention_us=nonattention, attention_us=attn,
                             write_amortized_us=cost, synthesized_us=total, write_pct=100*cost/total,
                             write_proxy=name != DENSE and (cell["budget"] != "3.000" or name not in UNC))
    us = {name: row["synthesized_us"] for name, row in layouts.items()}
    for name, row in layouts.items():
        row["speedup_vs_BF16_Dense"] = us[DENSE] / us[name]
    return dict(layouts=layouts, **_ratios(us))


def summarize(m1, m3, old):
    """Fill benchmark tables in place, returning M3b residency accounts for config."""
    m1["aggregation"] = ("Equal-weight statistics over cell ratios and median latencies. "
                         "Best_Unc and Best_SPA use all three kernels. Best_Dual_Unc uses Split and HoistedLUT. "
                         "Deltas are current minus Budget_Verify, percentages relative to Budget_Verify.")
    m3["synthesis_method"] = (
        "Sum independent medians. Attention mode describes KV-only residency. "
        "BF16_Dense uses append only. All quantized layouts use the same model/batch "
        "Unconstrained@3.000 append + pack_page/128. write_proxy marks other layouts or budgets. "
        "Single graph includes append. Amortized single graph adds pack_page/128 outside capture "
        "for quantized KV. Deviations are signed percentages relative to the synthesized time.")
    memory, attn_rows, decode_rows = {}, [], []
    for arch, model in m1.get("models", {}).items():
        previous = old[arch]["triton"]
        old_uuid = previous["device"]["gpu_uuid"]
        cells = model.get("cells", {})
        same = (m1["gpu_uuid"].removeprefix("GPU-") == old_uuid if m1.get("gpu_uuid") else
                not any("remeasured_Budget_Verify" in c for c in cells.values()))
        model["historical_comparison"] = dict(EXP12_gpu_uuid=old_uuid, same_physical_gpu=same,
                                              matched_hardware=same)
        write = m3.get("models", {}).get(arch, {})
        if same and write.get("write") and "nonattention" not in write:
            write.update(nonattention=old[arch]["e2e"]["nonattention"], nonattention_source="EXP-12 A3")
        elif "nonattention" in write:
            write.setdefault("nonattention_source", "EXP-13")
        timing_rows, sums = [], []
        for key, cell in cells.items():
            original = previous["cells"][key]["layouts"]
            layouts = cell["layouts"]
            if same:
                for name in ENDPOINTS:
                    if name in layouts:
                        continue
                    if name == "Uniform_4g128" and (cell["context"], cell["batch"]) == (16384, 16):
                        layouts[name] = model["gate"]
                    else:
                        row = original[name]
                        layouts[name] = dict(full_model=row["full_model"],
                                             mode=("resident_cuda_graph" if row["mode"] == "resident_cuda_graph"
                                                   else "sum_per_layer"),
                                             timing_source="EXP-12 archive / " + row["timing_source"])
            current = _timings(layouts)
            historical = ("vs_EXP12_Budget_Verify" if same else
                          "vs_EXP12_Budget_Verify_unmatched_hardware")
            changes = {historical: _delta(current, _timings(original))}
            if cell.get("remeasured_Budget_Verify"):
                changes["vs_same_card_Budget_Verify"] = _delta(current, _timings(cell["remeasured_Budget_Verify"]))
            cell.update(changes)
            cell["median_latency_ratios"] = {
                name: {ref: current[name] / current[ref] for ref in ENDPOINTS if ref in current}
                for name in (*UNC, *SPA)}
            timing_rows.append((key, _ratios(current), changes))
            b = str(cell["batch"])
            writes = write.get("write", {}).get(b)
            base = write.get("nonattention", {}).get(b)
            if not (writes and base and DENSE in layouts) or writes["max_abs_err"] != 0:
                continue
            stitched = _compose(cell, writes, base["median_us"])
            write.setdefault("synthesis", {})[key] = stitched
            sums.append((key, {k: v for k, v in stitched.items() if k != "layouts"}, {}))
            for name, measured in write.get("monolithic", {}).get(key, {}).items():
                memory.setdefault(arch, {}).setdefault(key, {})[name] = measured["residency"]
                actual = measured["monolithic_e2e_us"]
                if actual is None:
                    continue
                target = stitched["layouts"][name]["synthesized_us"]
                amortized = actual + (writes["pack_page_us"]/128 if name != DENSE else 0)
                measured.update(synthesized_us=target, deviation_pct=100*(actual/target - 1),
                                monolithic_plus_amortized_pack_us=amortized,
                                amortized_deviation_pct=100*(amortized/target - 1))
        if timing_rows:
            model["summary"] = _aggregate(timing_rows)
            attn_rows.extend(timing_rows)
        if sums:
            write["summary"] = _aggregate(sums)
            decode_rows.extend(sums)
    m1["summary"] = _aggregate(attn_rows)
    m3["summary"] = _aggregate(decode_rows)
    return memory
