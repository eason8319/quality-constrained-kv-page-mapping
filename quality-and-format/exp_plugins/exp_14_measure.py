"""EXP-14 B. Score and time the same captured decoder."""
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
                  for p in (1, 2, 4) for k in MODES[method]]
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
    win = scans[method]["best"]
    cell.capture(method, win["mode"], win["PPS"])


def latency(samples):
    normal = [x for i, x in enumerate(samples) if i % 128 != 127]
    seal = samples[127::128]
    return dict(normal_median_ms=median(normal), normal_p90_ms=quantiles(normal,n=10,method="inclusive")[8],
                boundary_median_ms=median(seal), boundary_ms=seal,
                total_256_ms=fmean(samples)*256, amortized_ms=fmean(samples))


def score(logits, ref, targets):
    # Row 0 predicts the first held-out token. Row 256 has no labelled next token.
    target = torch.tensor(targets, device=logits.device)
    kl, nll = [], []
    for i in range(0, 257, 32):
        p = logits[i:i+32].float().log_softmax(-1)
        if i < 256:
            nll.append(-p.gather(1, target[i:i+32,None]))
        if ref is not None:
            r = ref[i:i+32].to(logits.device).float().log_softmax(-1)
            kl.append((r.exp() * (r-p)).sum(-1))
    k = torch.cat(kl) if kl else torch.zeros(257, device=logits.device)
    t = torch.stack([k[1:].mean(), k[1:129].mean(), k[129:].mean(), k[1:256].sum()/256,
                     k[0], torch.cat(nll).mean()]).tolist()
    return dict(KLD=t[0], KLD_0_127=t[1], KLD_128_255=t[2],
                KLD_M2b_positions=t[3], prefill_KLD=t[4], PPL=math.exp(t[5]))


def regression(run, ref):
    tok = run["tokens"]
    match = [a == b for a, b in zip(tok, ref, strict=True)]
    period = next((p for p in range(1,33) if tok[-128+p:] == tok[-128:-p]), None)
    return dict(tokens=tok, nonfinite_logits=0, completed_steps=len(tok),
                tail_128_exact_period_le_32=period,
                first_divergence_step=next((i for i, v in enumerate(match) if not v), None),
                token_match_rate={str(n): fmean(match[:n]) for n in (32,128,256)},
                seal_count=run["seal_count"], samples_ms=run["samples_ms"], **latency(run["samples_ms"]))


def quality(cell, books, old, timing, result, keep, save):
    refs = {}
    rows = result.setdefault("B1_per_book", [dict(id=b["id"]) for b in books])
    greedy = result.setdefault("B2_per_book", [dict(id=b["id"]) for b in books[:2]])
    for method in (D,S,U):
        setup(cell, method, books[:1], timing, 1)
        for i in reversed(range(16)):
            book = books[i]
            cell.prefill(method,[book],keep=i<keep[method])
            run = cell.run(method,quality=True,verify=i==15 and method!=D)
            logits = run.pop("logits")
            r = score(logits, None if method == D else refs[i], book["ids"][-256:])
            if method == D:
                refs[i] = logits.cpu()
            else:
                prev = old["per_book"][i]["offline" if method == U else S]
                r.update(EXP13_M2b_KLD=prev, KLD_minus_M2b=r["KLD"]-prev,
                         matched_positions_minus_M2b=r["KLD_M2b_positions"]-prev)
            del logits
            rows[i][method] = dict(r, seal_count=run["seal_count"])
            if method != D and i == 15:
                result.setdefault("pack_max_abs_err", {})[method] = run["pack_max_abs_err"]
            if i < 2:
                v = cell.run(method,greedy=True)
                greedy[i][method] = regression(v, v["tokens"] if method==D else greedy[i][D]["tokens"])
                del v
        print("B1/B2 finished", method, flush=True)
        save()
    means = result["B1_mean"] = {m:{k:fmean(r[m][k] for r in rows) for k in rows[0][m]
                                     if k != "seal_count"} for m in (D,S,U)}
    for r in rows+[means]:
        r["Unconstrained_reduction_vs_Shared_PA_pct"] = 100*(1-r[U]["KLD"]/r[S]["KLD"])
        r["Unconstrained_drift_vs_M2b_pct"] = 100*(r[U]["KLD"]/r[U]["EXP13_M2b_KLD"]-1)
    save()


def ratios(row):
    t = {m:x["total_256_ms"] for m,x in row.items()}
    return dict(Unconstrained_over_Shared_PA=t[U]/t[S],
                dense_speedup={m:t[D]/t[m] for m in (U,S)} if D in t else None)


def clocks(vals):
    return dict(n=len(vals),mean=fmean(vals),min=min(vals),max=max(vals))


def interleave(cell, row, rounds, monitor, log, save):
    methods = [m for m in (U,S,D) if m in cell.methods]
    cell.warmup(U,seconds=2)
    runs = row.setdefault("rounds", [])
    for i in range(len(runs),rounds):
        group = {}
        for m in methods:
            cell.select(m)
            torch.cuda.synchronize()
            j = len(monitor.sm)
            v = cell.run(m)
            sm = monitor.sm[j:]
            group[m] = dict(seal_count=v["seal_count"], samples_ms=v["samples_ms"], clocks_sm_MHz=sm,
                            clock_summary=clocks(sm), **latency(v["samples_ms"]))
        runs.append(dict(methods=group, **ratios(group)))
        log("round",round=i+1,clocks_sm_MHz={m:group[m]["clock_summary"] for m in methods})
        save()
    agg = {}
    for m in methods:
        samples = [v for r in runs for v in r["methods"][m]["samples_ms"]]
        sm = [v for r in runs for v in r["methods"][m]["clocks_sm_MHz"]]
        agg[m] = dict(clock_summary=clocks(sm), **latency(samples))
    row.update(summary=agg, ratio_of_totals=ratios(agg),
               paired_mean_Unconstrained_over_Shared_PA=fmean(r["Unconstrained_over_Shared_PA"] for r in runs),
               paired_mean_dense_speedup={m:fmean(r["dense_speedup"][m] for r in runs)
                                          for m in (U,S)} if D in methods else None,
               clocks_sm_mean_difference_pct=100*abs(agg[U]["clock_summary"]["mean"]/
                                                       agg[S]["clock_summary"]["mean"]-1))
    save()
