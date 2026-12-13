"""EXP-17 fieldwise merge of the directed measurements with EXP-16."""
from statistics import fmean

from exp_16_measure import D, DUAL, TRIPLE, NAMES

POLICIES = ("hot", "clear_128MiB")
GAP = "clocks_sm_signed_difference_pct"
RATIO = "Unconstrained_over_Shared_PA"
SUMMARY = ("paired_ratios", "summary", "ratio_of_totals", GAP, "clocks_sm_mean_difference_pct")


def winners(tuning):
    return {m: {k: t["best"][k] for k in ("mode", "PPS")} for m, t in tuning.items()}


def scan_clock(tuning):
    sm = [v for t in tuning.values() for r in t["scan"] for v in r["clocks_sm_MHz"]]
    return dict(min=min(sm), max=max(sm))


def record(data, label, old, new, fill):
    if "tuning" in new:
        patch = dict(e2e_rerun="rounds" in new)
        for name, row in (("old", old), ("new", new)):
            t = row["tuning"]
            patch[name] = dict(winners=winners(t), scan_clock_MHz=scan_clock(t), tuning=t)
            if patch["e2e_rerun"]:
                patch[name]["e2e"] = {k: row[k] for k in ("rounds", *SUMMARY)}
        data["rule1_tuning_patch"][label] = patch
    if "attention" in new:
        data["rule2_attention_patch"][label] = dict(
            old=old["attention"], new=new["attention"], state_fill=bool(fill), fill_seal_count=fill)


def _complete(row, methods):
    seq = TRIPLE if D in methods else DUAL
    rounds = row["rounds"]
    return (0 < len(rounds) <= 3 * len(seq) and len(rounds) % len(seq) == 0
            and all(r["order"] == seq[i % len(seq)] and r["group"] == 1 + i // len(seq)
                    and list(r["methods"]) == [NAMES[c] for c in r["order"]]
                    for i, r in enumerate(rounds))
            and abs(row[GAP]) <= 2)


def _stats(blocks):
    gaps = [b[GAP] for b in blocks]
    ratios = [b["ratio_of_totals"][RATIO] for b in blocks]
    return dict(U_gt_S=sum(x > 0 for x in gaps), U_eq_S=gaps.count(0),
                U_lt_S=sum(x < 0 for x in gaps), min_signed_pct=min(gaps),
                max_signed_pct=max(gaps), max_abs_pct=max(map(abs, gaps)),
                mean_signed_pct=fmean(gaps), mean_abs_pct=fmean(map(abs, gaps)),
                above_0_5_pct=sum(abs(x) > 0.5 for x in gaps),
                min_latency_U_over_S=min(ratios), max_latency_U_over_S=max(ratios))


def finalize(data, baseline, rule1, rule2, hash_ok):
    scans, attn = data["rule1_tuning_patch"], data["rule2_attention_patch"]
    changed = {k for k, v in scans.items() if v["old"]["winners"] != v["new"]["winners"]}
    e2e = {k: v["new"]["e2e"] for k, v in scans.items() if v["e2e_rerun"]}
    seals_ok = all(v["seal_count"] == (0 if m == D else 2)
                   for row in e2e.values() for r in row["rounds"] for m, v in r["methods"].items())
    fill_ok = all(n == (0 if m == D else 2)
                  for v in attn.values() for m, n in v["fill_seal_count"].items())
    replay_ok = all(v["new"]["max_abs_err"] == 0.0 and
                    all(x == 0.0 for x in v["new"]["replay_max_abs_err"].values())
                    for v in attn.values())
    checks = dict(
        frozen_hashes=hash_ok,
        warm_scans=(len(scans) == 9 and set(scans) == set(rule1)
                    and all(scan_clock(v["new"]["tuning"])["min"] > 2520 for v in scans.values())),
        e2e=seals_ok and set(e2e) == changed and
            all(_complete(row, baseline[k]["tuning"]) for k, row in e2e.items()),
        attention=fill_ok and replay_ok and set(attn) == (set(rule2) | changed) and
            all(set(v["new"]["replay_max_abs_err"]) == set(baseline[k]["tuning"])
                and set(v["fill_seal_count"]) == (set() if k in e2e else set(baseline[k]["tuning"]))
                and all(_complete(v["new"][p], baseline[k]["tuning"]) for p in POLICIES)
                for k, v in attn.items()))

    cells = {}
    for k, old in baseline.items():
        source = {name: "EXP-17" if k in rows else "EXP-16"
                  for name, rows in (("tuning", scans), ("e2e", e2e), ("attention", attn))}
        t = scans[k]["new"]["tuning"] if k in scans else old["tuning"]
        a = attn[k]["new"] if k in attn else old["attention"]
        row = cells[k] = dict(source=source, ids=old["ids"], resident=old["residency"]["resident"],
                              winners=winners(t), scan_clock_MHz=scan_clock(t),
                              e2e={s: e2e.get(k, old)[s] for s in SUMMARY},
                              attention={p: {s: a[p][s] for s in SUMMARY} for p in POLICIES})
        row["attention"]["replay_max_abs_err"] = a["replay_max_abs_err"]
        if k not in e2e and "US_group_means_observed_range" in old:
            row["e2e"]["US_group_means_observed_range"] = old["US_group_means_observed_range"]
        if "book0" in old:
            source["book0"] = "EXP-16"
            row["book0_passed"] = old["book0_passed"]

    stats = {"e2e": _stats([r["e2e"] for r in cells.values()])}
    stats.update({p: _stats([r["attention"][p] for r in cells.values()]) for p in POLICIES})
    qwen = cells["qwen/16384/1"]["attention"]["hot"]["ratio_of_totals"][RATIO]
    data["merged_21cells_4090"] = dict(cells=cells, clock_stats=stats,
                                        qwen_16384_1_hot_reversal_removed=qwen >= 1.0)
    if not (hash_ok and seals_ok and fill_ok and replay_ok):
        return checks, "Kill"
    go = (all(checks.values()) and len(cells) == 21 and qwen >= 1.0
          and all(v["max_abs_pct"] <= 2 for v in stats.values()))
    return checks, "Go" if go else "Pivot"
