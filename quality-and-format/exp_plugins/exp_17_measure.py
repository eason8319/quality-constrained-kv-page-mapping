"""EXP-16 measurements with sustained tuning/replay warmup and gated replay."""
from functools import partial
from random import Random
from statistics import fmean, median
from time import perf_counter

import exp_16_measure as base
from exp_16_measure import D, DUAL, MODES, NAMES, PPS, S, TRIPLE, U, WARM_SECONDS


def _warm_graph(graph):
    import torch
    torch.cuda.synchronize()
    end = perf_counter() + WARM_SECONDS
    while perf_counter() < end:
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()


def _warm_tune(cell, method):
    import torch
    from exp_16_kernels import read
    with torch.inference_mode():
        # Reuse prepare_tune's segment-0 queries, mode and PPS.
        mode = D if method == D else method + "_Cartesian_Hoisted"
        def stack():
            for q, layer in zip(cell.queries[method], cell.layers[method]):
                read(q, layer, cell.ids[method == D, 0], cell.active_len, cell.ws,
                     mode, 1, *cell.engine.options)
        _warm_graph(cell._graph(stack, temporary=True))


def setup(cell, method, books, row, default, monitor):
    """Call after cooling. Existing tuning entries only capture the locked winner."""
    cell.prefill(method, books)
    scans = row.setdefault("tuning", {})
    if method not in scans:
        cell.prepare_tune(method)
        _warm_tune(cell, method)
        jobs = [(D if method == D else method + "_" + k, p) for p in PPS for k in MODES[method]]
        Random(42).shuffle(jobs)
        scan = []
        for mode, p in jobs:
            rec = dict(mode=mode, PPS=p)
            samples = cell.tune(method, mode, p, measure=base.window(monitor, rec))
            rec.update(samples_ms=samples, median_ms=median(samples))
            scan.append(rec)
        def best(rows):
            return min(rows, key=lambda x: x["median_ms"])
        scans[method] = dict(scan=scan, best=best(scan), heuristic_PPS=default,
                             best_at_heuristic_PPS=best(x for x in scan if x["PPS"] == default))
    win = scans[method]["best"]
    cell.capture(method, win["mode"], win["PPS"])


def _gated_groups(row, schedule, monitor, warm, run, phase, log):
    callback = partial(log, phase=phase) if log else None
    for _ in range(3):
        base._group(row, schedule, NAMES, monitor, warm, run, callback, micro=phase != "e2e")
        if row["clocks_sm_mean_difference_pct"] <= 2:
            break


def e2e(cell, row, monitor, log=None):
    schedule = TRIPLE if D in cell.methods else DUAL
    _gated_groups(row, schedule, monitor,
                  lambda m: cell.warmup(m, seconds=WARM_SECONDS),
                  lambda m: base._decode(cell, m, monitor), "e2e", log)


class _Replay(base._Replay):
    def warm(self):
        self.cell.active_len.fill_(128)
        _warm_graph(self.graphs[1])


def attention(cell, monitor, schedule, peak_gbs, log=None):
    """Snapshot KV only after every resident method completed 256 decode steps."""
    import torch
    with torch.inference_mode():
        jobs = {m: _Replay(cell, m) for m in cell.methods}
        checks = {m: job.check() for m, job in jobs.items()}
        result = dict(kind="independent attention + merge, first-step Q and replayed KV, 256 active lengths",
                      max_abs_err=max(checks.values()), replay_max_abs_err=checks,
                      kv_bytes_read_per_step={m: job.sizes for m, job in jobs.items()})
        for job in jobs.values():
            job.graphs = [job.capture(seg) for seg in (0, 1)]
        for policy in ("hot", "clear_128MiB"):
            sweep = None if policy == "hot" else torch.empty(128*2**20, dtype=torch.uint8, device="cuda")
            sub = result[policy] = {}
            _gated_groups(sub, schedule, monitor, lambda m: jobs[m].warm(),
                          lambda m: jobs[m].run(monitor, sweep), policy, log)
            for m, v in sub["summary"].items():
                size = fmean(jobs[m].sizes)
                bw = size / (1e6 * v["attention_ms"])
                v.update(kv_bytes_mean_per_step=size, effective_GB_s=bw, peak_pct=100*bw/peak_gbs)
        return result
