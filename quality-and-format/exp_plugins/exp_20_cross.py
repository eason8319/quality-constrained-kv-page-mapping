"""EXP-20 C1 bilateral retuning and C2 cross-architecture blind validation."""
from contextlib import ExitStack
from functools import partial
from statistics import fmean
from time import perf_counter
from unittest.mock import patch

import torch

import exp_16_measure as meter
from exp_16_measure import U, S, PPS
from exp_18_m0 import _sustain
from exp_18_matrix import build
import exp_19_measure as frozen
from exp_19_results import summarize_cell
from exp_20_short import rho


DUAL_CASES = ("isolated_both", "probe_u_only", "probe_both")
CORRECTION = ("qwen/4096/4", "mistral/4096/4", "qwen3/4096/16", "llama/4096/16")
CLOUD_POINTS = ("llama/4096/1", "llama/4096/4", "llama/16384/4", "llama/16384/16")


def _options(method):
    families = ("Cartesian_Hoisted", "Factored_Hoisted", "Split" if method == U else "2bucket")
    return families, {f"{k}/{p}": (method+"_"+k, p) for k in families for p in PPS}


class _NoCooldown:
    """Dedicated SM80 uses the EXP-18B warm duration and no temperature waits."""
    def __init__(self, monitor):
        self.monitor = monitor

    def cool(self, *args):
        return 0.0

    def __getattr__(self, name):
        return getattr(self.monitor, name)


def _blind(cell, method, row, mon, log, save, attention_warm):
    families, options = _options(method)
    mirrored = frozen._mirror

    def mirror(schedule, warm, measure, monitor, callback, phase, thresholds, gate):
        if phase == "gemm" and cell.b >= 16:
            thresholds = (69, 64)
        return mirrored(schedule, warm, measure, monitor, callback, phase, thresholds, gate)

    # Bind the method and candidate table for the duration of this cell. The
    # frozen scan, 32-replay capture, warmup, union and pair code run verbatim.
    with ExitStack() as scope:
        scope.enter_context(patch.multiple(frozen, U=method, FAMILIES=families, CANDIDATES=options,
                                          _mirror=mirror, _warm_graph=partial(_sustain, seconds=attention_warm)))
        frozen.run(cell, row, mon, log, save)
    summarize_cell(row)
    row.update(method=method, attention_warm_s=attention_warm)
    row["union_rho"] = {name: rho(row[name]["ms_per_step"],row["screen"]["ms_per_step"])
                        for name in ("isolated","probe")}
    row["screen_clock_exception"] = row["screen"]["clock_gap_pct"] > 0.5
    row["clocks_passed"] = (row["isolated"]["late_drop_pct"] <= 2
                            and row["probe"]["passed"]
                            and (row["screen"]["passed"] or len(row["screen"]["rejected_groups"]) == 2)
                            and all(b["passed"] for b in row["confirmation"]))
    save()


def _check_pack(cell, method):
    with patch.object(frozen, "U", method):
        return frozen._check_packed(cell)


def _pair(cell, dispatch, a, b, mon, log, *, dual=False):
    # Shared graph pools can expire after release of the last graph. All
    # dispatches in this pair are captured into one new pool.
    cell.graphs.clear()
    cell.choices.clear()
    cell.pool = torch.cuda.graph_pool_handle()
    variants = {}
    for label in (a,b):
        method, choice = dispatch[label]
        cell.capture(method, *choice)
        variants[label] = cell.graphs[method]

    def select(label):
        method, choice = dispatch[label]
        cell.graphs[method] = variants[label]
        cell.choices[method] = choice
        return method

    def warm(first):
        if dual:
            second = b if first == a else a
            order = (first,second,second,first)
        else:
            order = (first,)
        for label in order:
            cell.warmup(select(label), seconds=0.35)

    def measure(label):
        method = select(label)
        record = {}
        record.update(cell.run(method, measure=meter.window(mon,record)))
        if record["seal_count"] != 2:
            raise ValueError(f"Kill: {label} seal count {record['seal_count']}")
        return record

    order = [a,b]
    thresholds = (69,64) if cell.b >= 16 else (74,69)
    block = frozen._mirror([order,order[::-1],order[::-1],order], warm, measure, mon, log,
                           f"{a} vs {b}", thresholds, 0.5)
    block.update(A=a, B=b, seal_counts=frozen._all_seals(block),
                 pack_max_abs_err={m: _check_pack(cell,m) for m in {method for method,_ in dispatch.values()}},
                 dispatch={k:dict(method=m,mode=choice[0],PPS=choice[1]) for k,(m,choice) in dispatch.items()})
    cell.graphs.clear()
    cell.choices.clear()
    return block


def _tax(block):
    times = block["ms_per_step"]
    return dict(u_ms=times["U"], s_ms=times["S"], ratio=times["U"]/times["S"],
                tax_ms=times["U"]-times["S"], tax_pct=100*(times["U"]/times["S"]-1))


@torch.inference_mode()
def c1_cell(engine, books, length, batch, exp19_cell, exp17_reference, row, mon, log, save):
    start = perf_counter()
    cell = build(engine, books, length,batch,"US",mon)
    torch.cuda.synchronize()
    row.update(length=length,batch=batch,book_ids=[book["id"] for book in books[:batch]],
               dual_residency=cell.residency)
    blind = row.setdefault("shared",{})
    blind.setdefault("prefill_wall_s",perf_counter()-start)
    blind["prefill_scope"] = "U+S residency and prefix preparation"
    if "clocks_passed" not in blind:
        _blind(cell,S,blind,mon,log,save,0.35)
    ui, up = exp19_cell["Iso_Best"], exp19_cell["Probe_Best"]
    si, sp = blind["Iso_Best"], blind["Probe_Best"]
    row.update(U_iso=ui,U_probe=up,U_oracle=exp19_cell["Oracle_Best"],
               S_iso=si,S_probe=sp,S_oracle=blind["Oracle_Best"])
    blocks = row.setdefault("dual",{})
    options_u, options_s = _options(U)[1], _options(S)[1]
    for case,(u,s) in zip(DUAL_CASES,((ui,si),(up,si),(up,sp)),strict=True):
        if case not in blocks:
            log("bilateral_begin",case=case,u=u,s=s)
            block = _pair(cell, {"U":(U,options_u[u]),"S":(S,options_s[s])},"U","S",mon,
                          partial(log,case=case),dual=True)
            block.update(u_winner=u,s_winner=s,**_tax(block))
            blocks[case] = block
            save()
    base,uni,both = (blocks[k] for k in DUAL_CASES)
    old_ratio = exp17_reference["e2e"]["ratio_of_totals"]["Unconstrained_over_Shared_PA"]
    winners = exp17_reference["winners"]
    old = {m: v["mode"].removeprefix(m+"_")+"/"+str(v["PPS"]) for m,v in winners.items() if m in (U,S)}
    row["EXP17_alignment"] = dict(archive_winners=old, same_choices=old=={U:ui,S:si},
                                  archived_residency=exp17_reference["resident"], source=exp17_reference["source"],
                                  archived_ratio=old_ratio,measured_ratio=base["ratio"],
                                  ratio_change_pp=100*(base["ratio"]-old_ratio))
    saved = base["tax_ms"] - uni["tax_ms"]
    row.update(one_sided_saved_ms=saved, one_sided_recovery_pct=100*saved/base["tax_ms"] if base["tax_ms"]>0 else None,
               one_sided_recovery_definition="(isolated U-S minus one-sided U-S) / isolated U-S, only if baseline tax > 0",
               bilateral_tax_ms=both["tax_ms"],bilateral_tax_pct=both["tax_pct"],
               bilateral_minus_isolated_tax_ms=both["tax_ms"]-base["tax_ms"],
               bilateral_minus_isolated_tax_pp=both["tax_pct"]-base["tax_pct"],
               passed=blind["clocks_passed"] and all(b["passed"] for b in blocks.values()),
               completed=True)
    log("bilateral_complete",passed=row["passed"],net_tax_ms=row["bilateral_tax_ms"])
    save()


def _find_or_measure(cell, row, method, a, b, mon, log, save):
    extra = row.setdefault("additional_pairs",[])
    for block in (*row["confirmation"],*extra):
        if {block["A"],block["B"]} == {a,b}:
            return block
    options = _options(method)[1]
    block = _pair(cell,{k:(method,options[k]) for k in (a,b)},a,b,mon,log)
    extra.append(block)
    save()
    return block


@torch.inference_mode()
def c2_cell(engine, books, length, batch, method, synth, row, mon, log, save):
    if synth["real_weights_loaded"] is not False:
        raise ValueError("Kill: real weights present in synthetic probe")
    mon = _NoCooldown(mon)
    start = perf_counter()
    cell = build(engine,books,length,batch,"S" if method==S else "U",mon)
    torch.cuda.synchronize()
    row.setdefault("prefill_wall_s",perf_counter()-start)
    row.update(length=length,batch=batch,book_ids=[book["id"] for book in books[:batch]], residency=cell.residency,
               temperature_cooldown_enabled=False)
    if "clocks_passed" not in row:
        _blind(cell,method,row,mon,log,save,0.20)
    oracle, sw = row["Oracle_Best"], synth["Synth_Best"]
    row.update(Synth_Best=sw, Synth_Top2=synth["Synth_Top2"])
    if oracle == sw:
        sus, spct = 0.0, 0.0
    else:
        block = _find_or_measure(cell,row,method,sw,oracle,mon,log,save)
        times = block["ms_per_step"]
        sus, spct = 1000*(times[sw]-times[oracle]), 100*(times[sw]/times[oracle]-1)
    if (method,length,batch)==(S,4096,1) or (method,length,batch)==(U,16384,16):
        if method == S:
            a,b = "Cartesian_Hoisted/1","Factored_Hoisted/1"
        else:
            a,b = "Split/4","Cartesian_Hoisted/8"
        evidence = _find_or_measure(cell,row,method,a,b,mon,log,save)
        times = evidence["ms_per_step"]
        row["target_comparison"] = dict(A=a,B=b, e2e_A_minus_B_us=1000*(times[a]-times[b]),
            isolated_A_minus_B_us=1000*(row["isolated"]["ms_per_step"][a]-row["isolated"]["ms_per_step"][b]),
            probe_A_minus_B_us=1000*(row["probe"]["ms_per_step"][a]-row["probe"]["ms_per_step"][b]),
            clock_gap_pct=evidence["clock_gap_pct"],passed=evidence["passed"],
            iso_global_winner=row["Iso_Best"],probe_global_winner=row["Probe_Best"],
            shared_cart1_to_fact1_corrected=(row["Iso_Best"]==a and row["Probe_Best"]==b
                and times[a]>times[b] and row["Oracle_Best"]==b) if method==S else None)
    row.update(synth_e2e_regret_us=sus,synth_e2e_regret_pct=spct,
               synth_union_rho=rho(synth["ms_per_step"],row["screen"]["ms_per_step"]),
               synth_e2e_exhaustive_12_est_speedup=row["e2e_exhaustive_12_est_s"]/synth["synth_probe_wall_s"],
               passed=row["clocks_passed"] and synth["passed"]
                      and all(b["passed"] for b in row.get("additional_pairs",[])),
               completed=True)
    log("cloud_cell_complete",method=method,passed=row["passed"])
    save()


def summary_c1(rows):
    complete = set(rows)==set(CORRECTION) and all(r.get("completed") for r in rows.values())
    gates = complete and all(r["passed"] for r in rows.values())
    return dict(coverage=complete, clocks_and_telemetry=gates,
                decision="Go" if gates else "Clock gate failed" if complete else "Incomplete")


def summary_c2(rows):
    extra = "llama/4096/1/"+S
    keys = [k+"/"+U for k in CLOUD_POINTS]
    complete = set(rows)==set([*keys,extra]) and all(r.get("completed") for r in rows.values())
    out = dict(coverage=complete,decision="Incomplete",clocks_and_telemetry=False)
    if not complete:
        return out
    out["clocks_and_telemetry"] = all(r["passed"] for r in rows.values())
    # Equal weight per physical (length,batch) point. 4K/1 averages its two layouts.
    def average(field):
        first = (rows[keys[0]][field]+rows[extra][field])/2
        return fmean([first,*[rows[k][field] for k in keys[1:]]])
    out["mean_regret_by_physical_cell_us"] = {
        mode:average(mode+"_e2e_regret_us") for mode in ("isolated","probe","synth")}
    out["mean_regret_four_unconstrained_us"] = {
        mode:fmean(rows[k][mode+"_e2e_regret_us"] for k in keys) for mode in ("isolated","probe","synth")}
    means = out["mean_regret_by_physical_cell_us"]
    out["target_within_0_10_pct_or_corrected"] = any(
        rows[k]["probe_e2e_regret_pct"]<=0.10 or rows[k]["significant_improvement"] for k in (extra,keys[-1]))
    out["probe_above_0_20_pct"] = [k for k,v in rows.items() if v["probe_e2e_regret_pct"]>0.20]
    if not out["clocks_and_telemetry"]:
        out["decision"] = "Clock gate failed"
    elif out["probe_above_0_20_pct"]:
        out["decision"] = "Pivot"
    elif means["probe"] <= means["isolated"] and out["target_within_0_10_pct_or_corrected"]:
        out["decision"] = "Go"
    else:
        out["decision"] = "Undetermined"
    return out
