"""EXP-15 B. Score and time the same captured decoder."""
import math
import random
from statistics import fmean, median, quantiles

import torch

U, S, D = "Unconstrained", "Shared_PA", "BF16_Dense"
MODES = {U: ("HoistedLUT", "Split", "FusedLUT"),
         S: ("HoistedLUT", "2bucket", "FusedLUT"), D: ("Dense",)}


def tune(cell, method, default):
    cell.prepare_tune(method)
    candidates = [(method+"_"+k if method != D else D, p)
                  for p in (1, 2, 4, 8) for k in MODES[method]]
    random.Random(42).shuffle(candidates)
    rows = []
    for mode, p in candidates:
        samples = cell.tune(method, mode, p)
        rows.append(dict(mode=mode, PPS=p, samples_ms=samples, median_ms=median(samples)))
    best = min(rows, key=lambda x: x["median_ms"])
    old = min((x for x in rows if x["PPS"] == default), key=lambda x: x["median_ms"])
    return dict(scan=rows, best=best, heuristic_PPS=default, best_at_heuristic_PPS=old,
                best_minus_heuristic_ms=best["median_ms"]-old["median_ms"],
                reduction_pct=100*(1-best["median_ms"]/old["median_ms"]))


def setup(cell, method, books, row, default):
    cell.prefill(method, books)
    scans = row.setdefault("tuning", {})
    if method not in scans:
        scans[method] = tune(cell, method, default)
    else:
        cell.prepare_tune(method)
    win = scans[method]["best"]
    cell.capture(method, win["mode"], win["PPS"])


def latency(samples):
    normal = [x for i, x in enumerate(samples) if i % 128 != 127]
    seal = samples[127::128]
    return dict(normal_median_ms=median(normal), normal_p90_ms=quantiles(normal,n=10,method="inclusive")[8],
                boundary_median_ms=median(seal), boundary_ms=seal,
                total_256_ms=fmean(samples)*256, amortized_ms=fmean(samples))


def ratios(row):
    t = {m:x["total_256_ms"] for m,x in row.items()}
    return dict(Unconstrained_over_Shared_PA=t[U]/t[S],
                dense_speedup={m:t[D]/t[m] for m in (U,S)} if D in t else None)


def clocks(vals):
    return dict(n=len(vals),mean=fmean(vals),min=min(vals),max=max(vals))


def interleave(cell, row, monitor, log, save, peak_gbs, pause=False):
    methods = [m for m in (U,S,D) if m in cell.methods]
    runs = row.setdefault("rounds", [])
    for i in range(len(runs),3):
        wait = monitor.cool(74,69) if row.get("clock_rejected_groups") else monitor.cool()
        if not i or wait>0.05 or row.get("resumed_after_round")==i:
            cell.warmup(U,seconds=2)
        group = {}
        for m in methods:
            cell.select(m)
            torch.cuda.synchronize()
            j = len(monitor.sm)
            temp = monitor.temp
            v = cell.run(m)
            sm = monitor.sm[j:]
            group[m] = dict(seal_count=v["seal_count"], samples_ms=v["samples_ms"], clocks_sm_MHz=sm,
                            temperature_start_end_C=[temp,monitor.temp],
                            clock_summary=clocks(sm), **latency(v["samples_ms"]))
        runs.append(dict(methods=group,cooling_before_round_s=wait, **ratios(group)))
        log("round",round=i+1,clocks_sm_MHz={m:group[m]["clock_summary"] for m in methods})
        save()
        if pause and i==0:
            return
    agg = {}
    for m in methods:
        samples = [v for r in runs for v in r["methods"][m]["samples_ms"]]
        sm = [v for r in runs for v in r["methods"][m]["clocks_sm_MHz"]]
        sizes,att = cell.attention(m)
        bw = sum(sizes)/sum(att)/1e6
        a = agg[m] = dict(clock_summary=clocks(sm), **latency(samples),
                          kv_bytes_read_per_step=sizes, kv_bytes_mean_per_step=fmean(sizes),
                          attention_samples_ms=att, attention_ms=fmean(att),
                          effective_GB_s=bw, peak_pct=100*bw/peak_gbs,
                          attention_fraction_of_e2e_pct=100*fmean(att)/fmean(samples))
        a["boundary_delta_ms"] = a["boundary_median_ms"]-a["normal_median_ms"]
    row.update(summary=agg, ratio_of_totals=ratios(agg),
               paired_mean_Unconstrained_over_Shared_PA=fmean(r["Unconstrained_over_Shared_PA"] for r in runs),
               paired_mean_dense_speedup={m:fmean(r["dense_speedup"][m] for r in runs)
                                          for m in (U,S)} if D in methods else None,
               clocks_sm_mean_difference_pct=100*abs(agg[U]["clock_summary"]["mean"]/
                                                       agg[S]["clock_summary"]["mean"]-1))
    save()


def recovery(tuning, old):
    result = {}
    for method in (U,S):
        scan = tuning[method]["scan"]
        h = next(r["median_ms"] for r in scan if r["PPS"]==1 and r["mode"].endswith("HoistedLUT"))
        f = {r["PPS"]:r["median_ms"] for r in scan if r["mode"].endswith("FusedLUT")}
        result[method] = dict(old_ms=old[method],hoisted_ms=h,fused_pps1_ms=f[1],fused_best_ms=min(f.values()),
                              speedup=old[method]/h,latency_reduction_pct=100*(1-h/old[method]),
                              beats_fused_pps1=h<f[1],beats_best_fused=h<min(f.values()))
    return result


@torch.inference_mode()
def quality(cell, row, refs, save):
    result = row.setdefault("book0",{})
    ref = refs["kld"]
    wins = cell.choices.copy()
    def compare(m,dense):
        logits, errors = cell.run(m,quality=True)
        kl = []
        for i in range(0,256,32):
            p = logits[i:i+32].float().log_softmax(-1)
            r = dense[i:i+32].float().log_softmax(-1)
            kl.append((r.exp()*(r-p)).sum(-1))
        kld = torch.cat(kl).mean().item()
        diff = 100*abs(kld/ref[m]-1)
        return dict(id=row["ids"][0], KLD=kld, reference_KLD=ref[m], relative_diff_pct=diff,
                    mode=cell.choices[m][0],PPS=cell.choices[m][1],dense_PPS=cell.choices[D][1],
                    seal_count=len(errors), pack_max_abs_err=max(errors), pack_errors=errors)
    dense, _ = cell.run(D,quality=True)
    for m in (U,S):
        result[m] = compare(m,dense)
        diff = result[m]["relative_diff_pct"]
        save()
        if not math.isfinite(diff) or diff>10:
            raise RuntimeError(f"KILL: {m} book 0 KLD drift {diff:.4f}%")
    affected = [m for m in (U,S) if result[m]["relative_diff_pct"]>2]
    if affected:
        pps = refs["kld_pps"]
        if pps[D]!=wins[D][1]:
            cell.capture(D,D,pps[D])
            dense, _ = cell.run(D,quality=True)
        for m in affected:
            cell.capture(m,wins[m][0],pps[m])
            ctrl = result[m]["same_pps_control"] = compare(m,dense)
            save()
            if not ctrl["relative_diff_pct"]<=2:
                raise RuntimeError(f"KILL: {m} same-PPS book 0 KLD drift {ctrl['relative_diff_pct']:.4f}%")
        for m in [D,*affected]:
            cell.capture(m,*wins[m])
    row["book0_passed"] = True
    save()
