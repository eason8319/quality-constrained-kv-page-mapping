"""Blind-validation metrics. All latency differences are per decode step."""
from itertools import combinations
from math import isfinite
from statistics import fmean


CANDIDATE_ORDER = tuple(f"{kernel}/{pps}" for kernel in ("Cartesian_Hoisted", "Factored_Hoisted", "Split")
                        for pps in (1, 2, 4, 8))
CANDIDATES = set(CANDIDATE_ORDER)
CARTESIAN = {key for key in CANDIDATES if key.startswith("Cartesian_Hoisted/")}
CORRECTION = ("qwen/4096/4", "mistral/4096/4", "qwen3/4096/16", "llama/4096/16")
CONTROLS = ("qwen/16384/4", "mistral/16384/4")


def _reduction(isolated, probe):
    return 100 * (isolated - probe) / isolated if isolated > 0 else None


def _pair(row, a, b):
    if a != b:
        for pair in row["confirmation"]:
            if {a, b} == {pair["A"], pair["B"]}:
                return pair["ms_per_step"], "confirmation"
    return row["screen"]["ms_per_step"], "same_candidate" if a == b else "screen"


def summarize_cell(row):
    a, probe, oracle = row["Iso_Best"], row["Probe_Best"], row["Oracle_Best"]
    isolated_ms, probe_ms = row["isolated"]["ms_per_step"], row["probe"]["ms_per_step"]
    # When isolation picked the oracle, retain the nondegenerate runner-up contrast.
    b = row["Iso_Top2"][1] if a == oracle else oracle
    e2e_ms, source = _pair(row, a, b)
    margin = isolated_ms[b] - isolated_ms[a]
    diff = e2e_ms[a] - e2e_ms[b]
    row["criterion"] = dict(A=a, B=oracle, B_runner=b if a == oracle else None, comparison_B=b,
                            e2e_source=source, m_ms=margin, delta_A_minus_delta_B_ms=diff + margin,
                            predicted_delta_A_minus_delta_B_ms=probe_ms[a] - probe_ms[b] + margin)

    for strategy, candidate in (("isolated", a), ("probe", probe)):
        times, source = _pair(row, candidate, oracle)
        delta = times[candidate] - times[oracle]
        row[f"{strategy}_e2e_regret_us"] = 1000 * delta
        row[f"{strategy}_e2e_regret_pct"] = 100 * delta / times[oracle]
        row[f"{strategy}_e2e_regret_source"] = source
    iso_us, probe_us = row["isolated_e2e_regret_us"], row["probe_e2e_regret_us"]
    row["net_saved_us"] = iso_us - probe_us
    row["regret_reduction_pct"] = _reduction(iso_us, probe_us)

    gains = []
    direct_gap = None
    for pair in row["confirmation"]:
        left, right = pair["A"], pair["B"]
        deltas = [1000 * (r["ms_per_step"][left] - r["ms_per_step"][right]) for r in pair["rounds"]]
        pair["A_minus_B_round_us"] = deltas
        pair["sign_consistent_4_of_4"] = len(deltas) == 4 and (min(deltas) > 0 or max(deltas) < 0)
        if {left, right} == {a, probe}:
            gains = deltas if left == a else [-x for x in deltas]
            direct_gap = pair["clock_gap_pct"]
    row["iso_minus_probe_confirmed_round_us"] = gains
    row["iso_minus_probe_confirmed_us"] = fmean(gains) if gains else None
    row["significant_improvement"] = (len(gains) == 4 and min(gains) > 0 and direct_gap <= 0.5
                                      and row["net_saved_us"] > 0)

    k = len(row["screen"]["ms_per_step"])
    per_e2e = row["e2e_union_wall_s"] / k
    per_probe = row["probe_wall_s"] / len(CANDIDATES)
    est = len(CANDIDATES) * per_e2e
    row.update(e2e_union_k=k, e2e_exhaustive_12_est_s=est, e2e_per_cand_s=per_e2e,
               probe_per_cand_s=per_probe, speedup_per_candidate=per_e2e / per_probe,
               speedup_vs_e2e_exhaustive_12=est / row["probe_wall_s"],
               speedup_includes_prefill=False)
    return row


def _covered(row):
    a, p, oracle = row["Iso_Best"], row["Probe_Best"], row["Oracle_Best"]
    for name, winner, top in (("isolated", a, "Iso_Top2"), ("probe", p, "Probe_Top2")):
        times = row[name]["ms_per_step"]
        if (times.keys() != CANDIDATES or any(not isfinite(t) or t <= 0 for t in times.values())
                or row[top] != sorted(CANDIDATE_ORDER, key=times.get)[:2] or winner != row[top][0]):
            return False
    union = CARTESIAN | set(row["Iso_Top2"]) | set(row["Probe_Top2"])
    times = row["screen"]["ms_per_step"]
    pairs = row["confirmation"]
    expected = {frozenset(pair) for pair in combinations({a, p, oracle}, 2)}
    return (times.keys() == union and all(isfinite(t) and t > 0 for t in times.values())
            and oracle == min((key for key in CANDIDATE_ORDER if key in times), key=times.get)
            and {frozenset((pair["A"], pair["B"])) for pair in pairs} == expected
            and len(pairs) == len(expected) and all(len(pair["rounds"]) == 4 for pair in pairs)
            and all(isfinite(row[k]) and row[k] > 0 for k in
                    ("prefill_wall_s", "isolated_wall_s", "probe_wall_s", "e2e_union_wall_s"))
            and row["probe_extra_vram_bytes"] >= 0 and all(len(row[k]["rounds"]) == 2 for k in ("probe", "screen")))


def _clocks_ok(row):
    scan = row["screen"]
    return (row["isolated"]["late_drop_pct"] <= 2 and row["probe"]["clock_gap_pct"] <= 2
            and (scan["clock_gap_pct"] <= 0.5 or len(scan["rejected_groups"]) == 2)
            and all(pair["clock_gap_pct"] <= 0.5 for pair in row["confirmation"]))


def _group(rows):
    mean_iso = fmean(r["isolated_e2e_regret_us"] for r in rows)
    mean_probe = fmean(r["probe_e2e_regret_us"] for r in rows)
    iso_pct = fmean(r["isolated_e2e_regret_pct"] for r in rows)
    probe_pct = fmean(r["probe_e2e_regret_pct"] for r in rows)
    rates = [r["regret_reduction_pct"] for r in rows if r["regret_reduction_pct"] is not None]
    return dict(mean_isolated_e2e_regret_us=mean_iso, mean_probe_e2e_regret_us=mean_probe,
                mean_isolated_e2e_regret_pct=iso_pct, mean_probe_e2e_regret_pct=probe_pct,
                reduction_of_mean_regret_pct=_reduction(mean_iso, mean_probe),
                reduction_of_mean_relative_regret_pct=_reduction(iso_pct, probe_pct),
                mean_defined_cell_reduction_pct=fmean(rates) if rates else None,
                defined_cell_reductions=len(rates), max_probe_regret_pct=max(r["probe_e2e_regret_pct"] for r in rows),
                max_probe_regret_us=max(r["probe_e2e_regret_us"] for r in rows))


def finalize(cells, frozen_hashes, test_split_touched=False):
    """Return the joint decision for already summarized cell records."""
    complete = set(cells) == set(CORRECTION + CONTROLS)
    errors = any(r.get("pack_max_abs_err", 0) != 0 or r.get("seal_count", 2) != 2
                 or any(n != 2 for n in r.get("seal_counts", [])) for r in cells.values())
    ready = complete and all("speedup_vs_e2e_exhaustive_12" in r for r in cells.values())
    checks = dict(frozen_hashes=bool(frozen_hashes),
                  correctness=ready and not errors and not test_split_touched and
                  all(r["pack_max_abs_err"] == 0 and r["seal_count"] == 2 and r["seal_counts"]
                      for r in cells.values()),
                  clocks_and_scans=ready and all(_clocks_ok(r) for r in cells.values()),
                  heldout_coverage=ready and all(_covered(r) for r in cells.values()))
    result = dict(checks=checks, summary={}, go_criteria={}, pivot_criteria={}, decision="Incomplete")
    kill = not frozen_hashes or errors or test_split_touched
    if kill or not ready:
        result["decision"] = "Kill" if kill else "Incomplete"
        return result
    four = [cells[k] for k in CORRECTION]
    correction = _group(four)
    large = _group([cells[k] for k in CORRECTION if k.endswith("/16")])
    controls = _group([cells[k] for k in CONTROLS])
    wins = [k for k in CORRECTION if cells[k]["significant_improvement"]]
    speedup = min(r["speedup_vs_e2e_exhaustive_12"] for r in cells.values())
    result["summary"] = dict(correction=correction, correction_B16=large, negative_controls=controls,
                             significant_improvement_cells=wins, min_speedup_vs_e2e_exhaustive_12=speedup,
                             terminal_screen_gap_exceptions_pct={k:r["screen"]["clock_gap_pct"] for k,r in cells.items()
                                                                 if r["screen"]["clock_gap_pct"] > 0.5})
    reduction = correction["reduction_of_mean_regret_pct"]
    result["go_criteria"] = dict(checks_pass=all(checks.values()), significant_improvements=len(wins)>=3,
                                 recovery=reduction is not None and reduction >= 70,
                                 correction_max_regret=correction["max_probe_regret_pct"] <= 0.10,
                                 controls=all(cells[k]["Probe_Best"] == cells[k]["Oracle_Best"] or
                                              cells[k]["probe_e2e_regret_pct"] <= 0.05 for k in CONTROLS),
                                 speedup=speedup >= 5)
    result["pivot_criteria"] = dict(
        checks_pass=all(checks.values()), negative_control_regression=controls["max_probe_regret_pct"] > 0.10,
        low_recovery_cells=[k for k in CORRECTION if cells[k]["regret_reduction_pct"] is not None
                            and cells[k]["regret_reduction_pct"] < 50],
        low_group_recovery=any(x["reduction_of_mean_regret_pct"] is not None and x["reduction_of_mean_regret_pct"] < 50
                               for x in (large, correction)))
    if all(result["go_criteria"].values()):
        result["decision"] = "Go"
    elif all(checks.values()) and any(value for key,value in result["pivot_criteria"].items() if key != "checks_pass"):
        result["decision"] = "Pivot"
    else:
        result["decision"] = "Undetermined"
    return result
