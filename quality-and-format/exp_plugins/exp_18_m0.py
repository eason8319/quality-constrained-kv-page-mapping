"""Weight-free SM80 profiling, attention warmup and matched EXP-16 M0."""
from functools import partial
from itertools import product
import shutil
from statistics import fmean, geometric_mean, median
from time import perf_counter, sleep
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

import exp_16_m0 as base
import exp_16_measure as meter
from exp_16_engine import Cell
from exp_16_kernels import _pack_page, read, workspace


SEGMENTS = {"llama/4096/4": 1, "llama/16384/4": 2, "qwen/16384/4": 1, "qwen/16384/16": 3}
DENSE_GRID = list(product((2, 3, 4), (4, 8)))


def _sustain(graph, seconds):
    torch.cuda.synchronize()
    end = perf_counter() + seconds
    while perf_counter() < end:
        for _ in range(4):
            graph.replay()
        torch.cuda.synchronize()


def replay_warm(self, seconds):
    self.cell.active_len.fill_(128)
    _sustain(self.graphs[1], seconds)


def _gap(values):
    values = list(values)
    return 100 * (max(values) / min(values) - 1)


def _warm_jobs(bundle, cap):
    """Use the real Cell slots, 32 layers and both replay segments with synthetic KV."""
    lut = bundle["allocation"]["llama"]["3.000"]
    bits = {m: [base._layout(lut, method, i, 8)["pairs"] for i in range(32)]
            for m, method in ((meter.U, base.U), (meter.S, base.S))}
    model = SimpleNamespace(model=SimpleNamespace(layers=range(32)),
                            config=SimpleNamespace(vocab_size=1), parameters=lambda: ())
    engine = SimpleNamespace(h=8, g=4, bits=bits, model=model, options=(2, 4), cap=cap, select=None)
    c = Cell(engine, 4096, 4)
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = base._normal((4, 8, 4, 128), rng)
    ids = base._ints([i*32+j for i in range(4) for j in range(1, 29)])
    for m in c.methods:
        c.choices[m] = (m if m == meter.D else m+"_Cartesian_Hoisted", 4)
        c.queries[m], c.recent[m] = [q]*32, []
    for i, dense in enumerate(c.layers[meter.D]):
        dense.normal_(generator=rng)
        src = dense.unflatten(0, (4, 32))
        for m in (meter.U, meter.S):
            layer = c.layers[m][i]
            _pack_page[(8, 16, 4*c.ctrl)](dense, ids, layer.desc, layer.code, layer.meta, 8, num_warps=4)
            layer.dense[:4].copy_(src[:, 0])
            layer.dense[4:8].copy_(src[:, 29])
            layer.dense[8:].copy_(src[:, 30])
            c.recent[m].append(layer.dense[4:8].cpu())
    for m in (meter.U, meter.S):
        c._pack(m, 0)
        for layer, dense in zip(c.layers[m], c.layers[meter.D]):
            layer.dense[4:8].copy_(dense[31::32])
    jobs = {m: meter._Replay(c, m) for m in c.methods}
    for job in jobs.values():
        job.graphs = [job.capture(seg) for seg in (0, 1)]
    return jobs


def _warm_probe(bundle, mon, log):
    jobs = _warm_jobs(bundle, mon.cap)
    report = dict(cell="llama/4096/4", pps=4, idle_before_group_s=1.0)
    between = []
    for policy in ("hot", "clear_128MiB"):
        sweep = None if policy == "hot" else torch.empty(128*2**20, device="cuda", dtype=torch.uint8)
        rows = report[policy] = {}
        for seconds in ((0.20, 0.35) if sweep is None else (0.35, 0.20)):
            rec = rows[str(seconds)] = {}
            for _ in range(3):
                sleep(1)
                meter._group(rec, meter.TRIPLE, meter.NAMES, mon,
                             lambda m: replay_warm(jobs[m], seconds), lambda m: jobs[m].run(mon, sweep),
                             partial(log, phase="warm_probe", policy=policy, seconds=seconds), micro=True)
                rec["max_gap_pct"] = _gap(s["clock_summary"]["mean"] for s in rec["summary"].values())
                if rec["max_gap_pct"] <= 2:
                    break
            rec["max_window_frequency_spread_pct"] = max(
                _gap(v["clocks_sm_MHz"]) for r in rec["rounds"] for v in r["methods"].values())
        for m in jobs:
            between.append(_gap(r["summary"][m]["clock_summary"]["mean"] for r in rows.values()))
    report["between_durations_max_gap_pct"] = max(between)
    short = [report[p]["0.2"] for p in ("hot", "clear_128MiB")]
    ok = max(between) <= 2 and all(
        r["max_gap_pct"] <= 2 and r["max_window_frequency_spread_pct"] <= 2 for r in short)
    seconds = 0.2 if ok else 0.35
    report["passed"] = all(report[p][str(seconds)]["max_gap_pct"] <= 2 for p in ("hot", "clear_128MiB"))
    return seconds, report


def _time(jobs, evict, monitor, *, log, checks):
    """EXP-16 rotations with pre-round mirror warmup and per-sample NVML windows."""
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    read_merge = "method" in jobs[0][0]
    groups = []
    for group in range(1, 4):
        monitor.cool(78 - 2*group, 73 - 2*group)
        _sustain(jobs[0][1], 0.35)
        for row, _ in jobs:
            for p in base.POLICIES:
                row[p] = dict(samples_ms=[])
        for i in range(16):
            offset = min(i, 15-i)*len(jobs)//8
            order = jobs[offset:] + jobs[:offset]
            if i >= 8:
                order.reverse()
            for _, graph in order + order[::-1]:
                graph.replay()
            torch.cuda.synchronize()
            for row, graph in order:
                for p in base.POLICIES if i < 8 else base.POLICIES[::-1]:
                    with meter.window(monitor, row[p]):
                        if p == "hot":
                            graph.replay()
                        else:
                            evict.zero_()
                        events[0].record()
                        graph.replay()
                        events[1].record()
                        events[1].synchronize()
                    row[p]["samples_ms"].append(events[0].elapsed_time(events[1]))
            log("m0_round", group=group, round=i+1, rotation=offset, reverse=i>=8, read_merge=read_merge)
        gaps = {p: _gap(row[p]["clock_summary"]["mean"] for row, _ in jobs) for p in base.POLICIES}
        groups.append(gaps)
        if max(gaps.values()) <= 2 or group == 3:
            break
        for row, _ in jobs:
            row.setdefault("rejected_groups", []).append({p: row[p] for p in base.POLICIES})
    checks.append(dict(read_merge=read_merge, gaps_pct=groups, passed=max(gaps.values()) <= 2))


def _dense_slice(spec, p, b, n, rng, q, monitor, time_jobs):
    h, g = spec["shape"][2], spec["GQA"]
    ws, active = workspace(b, h, g, p), base._ints([128])
    stack = [base._normal((b, p, 2, h, 128, 128), rng) for _ in range(n)]
    ids = base._ints(list(range(b*p))).view(b, p)
    stream, jobs = torch.cuda.Stream(), []
    for opts, pps in product(DENSE_GRID, base.PPS):
        def call():
            for src in stack:
                read(q, src, ids, active, ws, base.DENSE, pps, *opts)
        row = dict(method=base.DENSE, kernel=base.DENSE, paired=None, pps=pps,
                   options=list(opts), kv_bytes_read_per_step=n*b*p*h*65536)
        jobs.append((row, base._capture(call, stream)))
    time_jobs(jobs, torch.empty(128*2**20, device="cuda", dtype=torch.uint8), monitor)
    return [row for row, _ in jobs], []


def _roof(bundle, key, count, options, mon, peak_gbs, log):
    model, length, batch = key.split("/")
    length, batch = int(length), int(batch)
    spec = bundle["models"][model]
    n, _, h = spec["shape"]
    ranges = [[i*n//count, (i+1)*n//count] for i in range(count)]
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = base._normal((batch, h, spec["GQA"], 128), rng)
    stacks, checks, merge = [], [], []
    for start, stop in ranges:
        time_jobs = partial(_time, checks=checks, log=partial(log, cell=key, layers=[start, stop]))
        if options is None:
            rows, aux = _dense_slice(spec, length//128, batch, stop-start, rng, q, mon, time_jobs)
        else:
            opts = dict(num_stages=options[0], num_warps=options[1])
            # Only Dense consumes OPTIONS. Reuse the original logical data, layouts and graph builder.
            with patch.multiple(base, OPTIONS=opts, _time=time_jobs,
                                sdpa_kernel=lambda _: sdpa_kernel(SDPBackend.FLASH_ATTENTION)):
                rows, aux = base._slice(spec, bundle["allocation"][model]["3.000"], length//128, batch,
                                        start, stop, rng, q, mon, key != "llama/16384/4")
        stacks.append(rows)
        merge.extend(aux)
        torch.cuda.empty_cache()
    scan = []
    for parts in zip(*stacks, strict=True):
        row = dict(parts[0])
        payload = row["kv_bytes_read_per_step"] = sum(r["kv_bytes_read_per_step"] for r in parts)
        row.pop("rejected_groups", None)
        for p in base.POLICIES:
            samples = [sum(v) for v in zip(*(r[p]["samples_ms"] for r in parts), strict=True)]
            ms = median(samples)
            bw = payload/(1e6*ms)
            row[p] = dict(samples_ms=samples, median_ms=ms, effective_GB_s=bw, peak_pct=100*bw/peak_gbs,
                          slices=[r[p] for r in parts])
        if any("rejected_groups" in r for r in parts):
            row["rejected_groups_by_slice"] = [r.get("rejected_groups", []) for r in parts]
        scan.append(row)
    best, ranks = {}, {}
    for p in base.POLICIES:
        chosen = best[p] = {}
        for j in sorted(range(len(scan)), key=lambda i: scan[i][p]["median_ms"]):
            row = scan[j]
            if row["method"] != base.S or row["paired"]:
                chosen.setdefault(row["method"], j)
        ranks[p] = list(chosen)
    return dict(context=length, batch=batch, active_len=128, layer_ranges_half_open=ranges, scan=scan,
                selected_scan_indices=best, latency_ascending=ranks, independent_single_layer_merge=merge,
                dense_options=options, clock_checks=checks, passed=all(c["passed"] for c in checks))


def _dense_ratio(row):
    win = row["selected_scan_indices"]["clear_l2"]
    def ms(method):
        return row["scan"][win[method]]["clear_l2"]["median_ms"]
    return ms(base.DENSE)/ms(base.SDPA)


@torch.inference_mode()
def run(bundle, bundle_path, result, mon, peak_gbs, log, save):
    if "compile_profile" not in result:
        base._profile(bundle, result, result)
        torch.cuda.empty_cache()
        log("sm80_profile")
        save()
    if "ncu" not in result:
        result["ncu"] = (base._ncu(bundle_path, result["compile_profile"]) if shutil.which("ncu")
                         else dict(available=False, reason="ncu executable unavailable"))
        result["ncu_available"] = result["ncu"]["available"]
        log("ncu", available=result["ncu_available"])
        save()
    if "warm_probe" not in result:
        result["warm_seconds"], result["warm_probe"] = _warm_probe(bundle, mon, log)
        torch.cuda.empty_cache()
        log("attention_warm_lock", seconds=result["warm_seconds"])
        save()

    def table(name, options, cells=SEGMENTS):
        rows = result.setdefault(name, {})
        for key, count in cells.items():
            if key not in rows:
                rows[key] = _roof(bundle, key, count, options, mon, peak_gbs, partial(log, table=name))
                log("m0_cell", table=name, cell=key, passed=rows[key]["passed"])
                save()
        return rows

    initial = table("m0_initial" if "m0_initial" in result else "m0", [2, 4])
    options = [2, 4]
    if any(_dense_ratio(row) > 1.05 for row in initial.values()):
        grid = table("dense_tuning", None)
        scores = []
        for opt in DENSE_GRID:
            times = [min(r["clear_l2"]["median_ms"] for r in row["scan"] if r["options"] == list(opt))
                     for row in grid.values()]
            scores.append(dict(options=list(opt), geometric_mean_ms=geometric_mean(times)))
        result["dense_tuning_scores"] = scores
        options = min(scores, key=lambda r: r["geometric_mean_ms"])["options"]
        if options != [2, 4]:
            if "m0_initial" not in result:
                result["m0_initial"] = result.pop("m0")
            table("m0", options)
    result["dense_options"] = options
    key = "qwen/16384/16"
    full = table("whole_stack", options, {key: 1})[key]
    split = result["m0"][key]
    result["segmented_minus_whole_ms_by_scan_index"] = {
        p: [a[p]["median_ms"]-b[p]["median_ms"] for a, b in zip(split["scan"], full["scan"], strict=True)]
        for p in base.POLICIES}
    ratios = {k: _dense_ratio(v) for k, v in result["m0"].items()}
    result.update(dense_over_sdpa_clear_l2=ratios, dense_pivot=max(ratios.values()) > 1.1)
    result["passed"] = result["warm_probe"]["passed"] and all(
        row["passed"] for name in ("m0_initial", "dense_tuning", "m0", "whole_stack")
        for row in result.get(name, {}).values())
    log("sm80_m0_done", dense_options=options, dense_pivot=result["dense_pivot"], passed=result["passed"])
    save()
