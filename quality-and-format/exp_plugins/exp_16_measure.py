"""First-step tuning, mirrored decode groups and independent KV replay."""
from contextlib import contextmanager
from random import Random
from statistics import fmean, median, quantiles

U, S, D = "Unconstrained", "Shared_PA", "BF16_Dense"
NAMES = dict(U=U, S=S, D=D)
PPS = (1, 2, 4, 8)
MODES = {U: ("Cartesian_Hoisted", "Factored_Hoisted", "Split", "FusedLUT"),
         S: ("Cartesian_Hoisted", "Factored_Hoisted", "2bucket", "FusedLUT"),
         D: ("Dense",)}
TRIPLE = ("USD", "SDU", "DUS", "SUD", "UDS", "DSU")
DUAL = ("US", "SU", "SU", "US")
WARM_SECONDS = 0.35


def _warm(order, visit):
    for name in order + order[::-1]:
        visit(name)


def protocol_gate():
    for schedule in (TRIPLE, DUAL):
        labels = schedule[0]
        for order in schedule:
            trace = []
            _warm(order, trace.append)
            if trace != trace[::-1] or any(trace.count(a) != 2 for a in labels):
                raise RuntimeError("Asymmetric warmup")
        for slot in zip(*schedule):
            if any(slot.count(a) != 2 for a in labels):
                raise RuntimeError("Unbalanced positions")
    if len(set(TRIPLE)) != 6 or "".join(TRIPLE) != "".join(TRIPLE)[::-1] or DUAL != DUAL[::-1]:
        raise RuntimeError("Invalid mirrored order")
    return dict(passed=True, triple=list(TRIPLE), dual=list(DUAL),
                warmup_order="round + reverse(round)", seconds_per_visit=WARM_SECONDS)


def clocks(values):
    return dict(n=len(values), mean=fmean(values), min=min(values), max=max(values))


@contextmanager
def window(monitor, row):
    """Collect SM readings between event boundaries, including both endpoints."""
    first, temp = monitor.sample()
    start = len(monitor.sm)
    yield
    sm = monitor.sm[start:]
    last, end_temp = monitor.sample()
    values = row.setdefault("clocks_sm_MHz", [])
    values.extend((first, *sm, last))
    row.setdefault("temperature_start_end_C", [temp, temp])[1] = end_temp
    row["clock_summary"] = clocks(values)


def setup(cell, method, books, row, default, monitor):
    cell.prefill(method, books)
    cell.prepare_tune(method)
    scans = row.setdefault("tuning", {})
    if method not in scans:
        jobs = [(D if method == D else method+"_"+k, p) for p in PPS for k in MODES[method]]
        Random(42).shuffle(jobs)
        scan = []
        for mode, p in jobs:
            rec = dict(mode=mode, PPS=p)
            samples = cell.tune(method, mode, p, measure=window(monitor, rec))
            rec.update(samples_ms=samples, median_ms=median(samples))
            scan.append(rec)
        def best(rows):
            return min(rows, key=lambda x: x["median_ms"])
        scans[method] = dict(scan=scan, best=best(scan), heuristic_PPS=default,
                             best_at_heuristic_PPS=best(x for x in scan if x["PPS"] == default))
    win = scans[method]["best"]
    cell.capture(method, win["mode"], win["PPS"])


def latency(samples):
    normal = [v for i,v in enumerate(samples) if i % 128 != 127]
    boundary = samples[127::128]
    mid = median(normal)
    return dict(normal_median_ms=mid, normal_p90_ms=quantiles(normal,n=10,method="inclusive")[8],
                boundary_median_ms=median(boundary), boundary_ms=boundary,
                boundary_delta_ms=median(boundary)-mid, total_256_ms=256*fmean(samples),
                amortized_ms=fmean(samples))


def _ratios(methods):
    total = {k:r["total_256_ms"] for k,r in methods.items()}
    if "A" in total:
        return {"A_over_B": total["A"]/total["B"]}
    pairs = {"Unconstrained_over_Shared_PA": total[U]/total[S]}
    if D in total:
        pairs.update(Dense_over_Unconstrained=total[D]/total[U], Dense_over_Shared_PA=total[D]/total[S])
    return pairs


def _group(target, schedule, names, monitor, warm, run, log=None, micro=False):
    runs = target.setdefault("rounds", [])
    group = len(runs)//len(schedule) + 1
    for order in schedule:
        wait = monitor.cool() if group == 1 else monitor.cool(74, 69)
        _warm(order, lambda letter: warm(names[letter]))
        data = {names[x]:run(names[x]) for x in order}
        runs.append(dict(group=group, order=order, methods=data, cooling_before_round_s=wait,
                         ratios=_ratios(data)))
        if log:
            log("round", group=group, round=len(runs), order=order,
                clocks_sm_MHz={m:r["clock_summary"] for m,r in data.items()},
                temperature_start_end_C={m:r["temperature_start_end_C"] for m,r in data.items()})

    paired = {}
    for key in runs[-1]["ratios"]:
        xs = [r["ratios"][key] for r in runs[-len(schedule):]]
        paired[key] = dict(mean=fmean(xs), observed_round_range=[min(xs), max(xs)])
    target.setdefault("paired_ratios", []).append(paired)
    agg = {}
    for m in data:
        rows = [r["methods"][m] for r in runs]
        sm = [v for r in rows for v in r["clocks_sm_MHz"]]
        times = [v for r in rows for v in r["samples_ms"]]
        stats = dict(total_256_ms=256*fmean(times), attention_ms=fmean(times)) if micro else latency(times)
        agg[m] = dict(clock_summary=clocks(sm), **stats)
    first, second = (names[x] for x in schedule[0][:2])
    gap = 100*(agg[first]["clock_summary"]["mean"]/agg[second]["clock_summary"]["mean"]-1)
    target.update(summary=agg, ratio_of_totals=_ratios(agg), clocks_sm_signed_difference_pct=gap,
                  clocks_sm_mean_difference_pct=abs(gap))


def _decode(cell, method, monitor):
    rec = {}
    rec.update(cell.run(method, measure=window(monitor, rec)))
    rec.update(latency(rec["samples_ms"]))
    return rec


def paired_e2e(cell, method, choices, monitor):
    """Two dispatches using one physical table and one set of prefix buffers."""
    saved = cell.choices[method], cell.graphs[method]
    variants = {}
    result = {"table":method, "choices":{}}
    for key, (label, (mode,pps)) in zip("AB", choices.items(), strict=True):
        cell.capture(method, mode, pps)
        variants[key] = cell.choices[method], cell.graphs[method]
        result["choices"][key] = dict(label=label, mode=mode, PPS=pps)
    def load(key):
        cell.choices[method], cell.graphs[method] = variants[key]
        return method
    _group(result, ("AB","BA","BA","AB"), {"A":"A","B":"B"}, monitor,
           lambda k:cell.warmup(load(k),seconds=WARM_SECONDS), lambda k:_decode(cell,load(k),monitor))
    cell.choices[method], cell.graphs[method] = saved
    return result


def interleave(cell, row, monitor, log, save, peak_gbs):
    schedule = TRIPLE if D in cell.methods else DUAL
    for _ in range(3):
        _group(row, schedule, NAMES, monitor, lambda m:cell.warmup(m,seconds=WARM_SECONDS),
               lambda m:_decode(cell,m,monitor), log)
        if row["clocks_sm_mean_difference_pct"] <= 2:
            break
    row["attention"] = attention(cell, monitor, schedule, peak_gbs)
    save()


class _Replay:
    def __init__(self, cell, method):
        self.cell = cell
        self.method = method
        self.layers = cell.layers[method]
        self.snapshots = None
        if method != D:
            # This physical slot is recent in seg0 and active in seg1.
            # seg0's active KV (seg1's recent KV) remains untouched.
            self.slots = [x.dense[cell.b:2*cell.b] for x in self.layers]
            self.snapshots = (cell.recent[method], [slot.cpu() for slot in self.slots])
        per_token = cell.b * len(self.layers) * cell.h * 2 * 128 * 2
        packed = 0 if method == D else cell.b*sum(sum(x.strides.values())+2*cell.h*512 for x in self.layers)
        self.sizes = []
        for seg in (0, 1):
            base = ((cell.length-256+128*seg)*per_token if method == D else
                    256*per_token+(cell.ctrl+seg)*packed)
            self.sizes.extend(base+i*per_token for i in range(1,129))

    def restore(self, seg):
        if self.snapshots:
            for dest, src in zip(self.slots, self.snapshots[seg]):
                dest.copy_(src, non_blocking=True)

    def capture(self, seg, outputs=None):
        from exp_16_kernels import read
        c, m = self.cell, self.method
        ids = c.ids[m == D, seg]
        def stack():
            for i,(q,x) in enumerate(zip(c.queries[m],self.layers)):
                ws = c.ws if outputs is None else (*c.ws[:2], outputs[i])
                read(q,x,ids,c.active_len,ws,*c.choices[m],*c.engine.options)
        stack()
        return c._graph(stack,temporary=True)

    def check(self):
        """Collect every layer, then replay across the aliasing segment boundary."""
        import torch
        c = self.cell
        out = c.ws[2].new_empty((len(self.layers), *c.ws[2].shape))
        tmp = torch.empty_like(out)
        saved = torch.empty((256,*out.shape),dtype=out.dtype,device="cpu")
        err = torch.zeros((),device="cuda")
        graphs = [self.capture(s,out) for s in (0,1)]
        for repeat in (False, True):
            for seg in (1,0):
                self.restore(seg)
                for i in range(128):
                    c.active_len.fill_(i+1)
                    graphs[seg].replay()
                    expected = saved[seg*128+i]
                    if not repeat:
                        expected.copy_(out, non_blocking=True)
                    else:
                        tmp.copy_(expected, non_blocking=True)
                        err = torch.maximum(err,(out.float()-tmp.float()).abs().max())
            torch.cuda.synchronize()
        value = err.item()
        if value != 0.0:
            raise RuntimeError(f"KILL: {self.method} repeated attention max_abs_err={value}")
        self.restore(1)
        return value

    def warm(self):
        import torch
        self.cell.active_len.fill_(128)
        self.graphs[1].replay()
        torch.cuda.synchronize()

    def run(self, monitor, sweep):
        import torch
        times, rec = [], {}
        c = self.cell
        for seg,graph in enumerate(self.graphs):
            self.restore(seg)
            c.active_len.fill_(128)
            graph.replay()
            torch.cuda.synchronize()
            with window(monitor, rec):
                for i in range(128):
                    c.active_len.fill_(i+1)
                    if sweep is not None:
                        sweep.zero_()
                    c.events[2*i].record()
                    graph.replay()
                    c.events[2*i+1].record()
                c.events[255].synchronize()
            times.extend(c.events[2*i].elapsed_time(c.events[2*i+1]) for i in range(128))
        rec.update(samples_ms=times, total_256_ms=sum(times), attention_ms=fmean(times))
        return rec


def attention(cell, monitor, schedule, peak_gbs):
    import torch
    with torch.inference_mode():
        jobs = {m:_Replay(cell,m) for m in cell.methods}
        checks = {m:job.check() for m,job in jobs.items()}
        result = dict(kind="independent attention + merge, first-step Q and replayed KV, 256 active lengths",
                      max_abs_err=max(checks.values()), replay_max_abs_err=checks,
                      kv_bytes_read_per_step={m:job.sizes for m,job in jobs.items()})
        for job in jobs.values():
            job.graphs = [job.capture(seg) for seg in (0,1)]
        for policy in ("hot","clear_128MiB"):
            sweep = None if policy == "hot" else torch.empty(128*2**20,dtype=torch.uint8,device="cuda")
            sub = result[policy] = {}
            _group(sub,schedule,NAMES,monitor,lambda m:jobs[m].warm(),
                   lambda m:jobs[m].run(monitor,sweep),micro=True)
            for m,v in sub["summary"].items():
                size = fmean(jobs[m].sizes)
                bw = size/(1e6*v["attention_ms"])
                v.update(kv_bytes_mean_per_step=size, effective_GB_s=bw, peak_pct=100*bw/peak_gbs)
        return result


def replay_gate(bundle):
    """One synthetic layer sharing the exact aliased tail layout and replay code."""
    from types import SimpleNamespace
    import torch
    from exp_16_engine import Cell
    from exp_16_kernels import workspace
    from exp_16_m0 import _ints, _normal, _packed
    rng = torch.Generator(device="cuda").manual_seed(42)
    h, g = 8, bundle["models"]["llama"]["GQA"]
    pairs = sorted([(2,2),(2,4),(4,2),(4,4)]*2)
    src = _normal((1,32,2,h,128,128),rng)
    layer, _ = _packed(src,pairs)
    layer.dense[1].copy_(src[0,31])
    layer.dense[2].copy_(src[0,30])
    c = SimpleNamespace(b=1,h=h,ctrl=28,length=4096,layers={U:[layer]},
        recent={U:[src[0,29:30].cpu()]},choices={U:(U+"_Cartesian_Hoisted",4)},
        active_len=_ints([128]),stream=torch.cuda.Stream(),engine=SimpleNamespace(options=(2,4)),
        ws=workspace(1,h,g,32),queries={U:[_normal((1,h,g,128),rng)]},
        ids={(False,0):_ints([[-1,*range(28),-2,-3]]),
             (False,1):_ints([[-1,*range(29),-3,-2]])})
    c._graph = Cell._graph.__get__(c)
    return _Replay(c,U).check()
