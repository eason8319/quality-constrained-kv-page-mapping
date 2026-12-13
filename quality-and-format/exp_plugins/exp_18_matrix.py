"""EXP-18 explicit residency, capacity probes and mirrored matrix cells."""
from random import Random
from statistics import fmean, median

import torch

import exp_16_measure as meter
from exp_16_engine import Cell, _ints
from exp_16_kernels import Layer, workspace
from exp_16_measure import D, U, S, NAMES, MODES, PPS
from exp_17_measure import _Replay, _warm_tune

def payload(engine, pages, batch):
    # Three BF16 pages and ctrl+2 packed pages include both real seals.
    h = engine.h
    size = {m: batch * sum(6*h*32768 + (pages-2)*sum(2048*w+512 for pair in layer for w in pair)
                           for layer in engine.bits[m]) for m in (U, S)}
    size[D] = len(engine.model.model.layers)*batch*pages*2*h*32768
    return size


def capacity(engine, length, batch, methods):
    pages = length//128
    kv = payload(engine, pages, batch)
    weights = sum(t.numel()*t.element_size() for t in engine.model.parameters())
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    ws = batch*engine.h*engine.g*((pages+1)*129*4+256)
    # Match the capture reserve in EXP-16, counting workspace and logits separately.
    reserve = 256*2**20
    base = total-free + ws + batch*engine.model.config.vocab_size*2 + reserve
    need = sum(kv[m] for m in methods)
    lower, projected = weights+need, base+need
    status = ("exceeds_physical_vram" if lower > total else
              "exceeds_experiment_cap" if projected > engine.cap or lower > engine.cap else "within_cap")
    return dict(status=status, resident=list(methods), cache_bytes=kv, weight_bytes=weights,
                physical_bytes=total, cap_bytes=engine.cap, device_used_before_caches_bytes=total-free,
                capture_reserve_bytes=reserve, lower_bound_bytes=lower, projected_bytes=projected,
                solo_dense_projected_bytes=base+kv[D], dual_projected_bytes=base+kv[U]+kv[S],
                triple_shortfall_bytes=max(0, base+sum(kv.values())-engine.cap))


class ResidentCell(Cell):
    """Same paged layout and inherited decode. Allocate just the requested tables."""
    def __init__(self, engine, length, batch, methods):
        self.engine, self.length, self.b = engine, length, batch
        self.select, self.methods = engine.select, methods
        self.h, self.g = engine.h, engine.g
        self.pages = pages = length//128
        self.ctrl = ctrl = pages-4
        self.residency = capacity(engine, length, batch, methods)
        if self.residency["status"] != "within_cap":
            raise MemoryError(self.residency)
        self.ws = workspace(batch, self.h, self.g, pages+1)
        self.token = torch.empty((batch, 1), dtype=torch.long, device="cuda")
        self.pos = torch.empty_like(self.token)
        self.active_len = _ints([1])
        self.out = torch.empty((batch, engine.model.config.vocab_size), dtype=torch.bfloat16, device="cuda")
        self.prefix_ids = _ints(list(range(1, ctrl+1)))
        self.layers = {}
        for method in methods:
            if method == D:
                self.layers[D] = [torch.zeros((batch*pages, 2, self.h, 128, 128),
                                               dtype=torch.bfloat16, device="cuda")
                                  for _ in engine.model.model.layers]
            else:
                self.layers[method] = [Layer(pairs, batch, ctrl) for pairs in engine.bits[method]]
        self.ids, self.last, self.old = {}, {}, {}
        for seg in (0, 1):
            active, recent = (2-seg)*batch, (1+seg)*batch
            self.old[seg] = _ints([recent+b for b in range(batch)])
            self.last[False, seg] = _ints([active+b for b in range(batch)])
            self.last[True, seg] = _ints([b*pages+pages-2+seg for b in range(batch)])
            self.ids[False, seg] = _ints([
                [-1-b, *range(b*ctrl, (b+1)*ctrl), *([ctrl*batch+b] if seg else []),
                 -1-recent-b, -1-active-b] for b in range(batch)])
            self.ids[True, seg] = _ints([list(range(b*pages, b*pages+pages-1+seg)) for b in range(batch)])
        self.tail, self.first, self.recent = {}, {}, {}
        self.graphs, self.queries, self.choices = {}, {}, {}
        self.stream = torch.cuda.Stream()
        self.pool = torch.cuda.graph_pool_handle()
        self.events = [torch.cuda.Event(enable_timing=True) for _ in range(257)]


def inputs(books, batch):
    if batch == 32:
        if len(books) != 16 or len({x["id"] for x in books}) != 16:
            raise ValueError("Expected 16 distinct frozen books")
        return books * 2
    return books[:batch]


def _stream_prefix(cell, books, method, mon):
    """Bound live CPU snapshots to one book, copying into both slots before release."""
    small = ResidentCell(cell.engine, cell.length, 1, (method,))
    scores = []
    for i, book in enumerate(books[:16]):
        mon.cool(83, 77)
        small.prefill(method, [book], keep=False)
        saved = small._snapshot(method)
        for slot in range(i, cell.b, 16):
            cell._load(method, slot, saved)
        scores.append(small.first[method])
        torch.cuda.synchronize()
        del saved
    cell.first[method] = torch.cat(scores * (2 if cell.b == 32 else 1))
    cell.tail[method] = torch.tensor([b["ids"][-256:] for b in books], device="cuda").T.contiguous()
    if method != D:
        cell.recent[method] = [x.dense[cell.b:2*cell.b].cpu() for x in cell.layers[method]]


@torch.inference_mode()
def build(engine, books, length, batch, order, mon):
    methods = tuple(NAMES[c] for c in order)
    prompts = inputs(books, batch)
    ids = {b["id"] for b in prompts}
    if length != engine.length:
        engine.length = length
        engine.prefixes.clear()
    # In particular release qwen3 Dense before entering the B=32 US cell.
    for key in list(engine.prefixes):
        if key[0] not in methods or key[1] not in ids:
            del engine.prefixes[key]
    kv = payload(engine, length//128, len(ids))
    stream = batch > 1 and sum(kv[m] for m in methods) > mon.ram_bytes * 0.65
    if stream:
        engine.prefixes.clear()
    elif batch > 1:
        for m in methods:
            missing = [b for b in prompts[:16] if (m, b["id"]) not in engine.prefixes]
            if missing:
                small = ResidentCell(engine, length, 1, (m,))
                for book in missing:
                    mon.cool(83, 77)
                    small.prefill(m, [book])
                del small
    cell = ResidentCell(engine, length, batch, methods)
    cell.residency["prefix_snapshots"] = "one_book" if stream else "current_batch_only"
    for m in methods:
        if stream:
            _stream_prefix(cell, prompts, m, mon)
        else:
            cell.prefill(m, prompts)
    return cell


@torch.inference_mode()
def pack_check(job):
    for seg in (0, 1):
        job.restore(seg)
        err = job.cell._verify(job.method, seg)
        if err != 0.0:
            raise ValueError(f"Kill: {job.method} seal {seg} pack_max_abs_err={err}")
    return 0.0


def scan(cell, method, jobs, mon, log):
    jobs = list(jobs)
    Random(42).shuffle(jobs)
    rejected = []
    for threshold, target in ((78, 73), (74, 69), (69, 64)):
        mon.cool(threshold, target)
        cell.prepare_tune(method)
        _warm_tune(cell, method)
        records = []
        for mode, pps in jobs:
            rec = dict(mode=mode, PPS=pps)
            samples = cell.tune(method, mode, pps, measure=meter.window(mon, rec))
            rec.update(samples_ms=samples, median_ms=median(samples))
            records.append(rec)
        half = len(records)//2
        early = max(r["clock_summary"]["max"] for r in records[:half])
        late = min(r["clock_summary"]["min"] for r in records[half:])
        drop = 100*(1-late/early)
        log("scan", method=method, threshold_C=threshold, late_drop_pct=drop)
        result = dict(scan=records, late_drop_pct=drop, passed=drop <= 2,
                      best=min(records, key=lambda r: r["median_ms"]))
        if result["passed"]:
            break
        rejected.append(result)
    return dict(result, failed_scans=rejected if result["passed"] else rejected[:-1])


def check_slots(cell):
    """Check actual GPU page maps, storage ranges and both destinations."""
    b, ctrl, p = cell.b, cell.ctrl, cell.pages
    ranges = []

    def require(ok):
        if not ok:
            raise ValueError("Kill: invalid or aliased physical KV slots")

    def storage(t, rows):
        require(t.is_contiguous() and len(t) == rows)
        ranges.append((t.data_ptr(), t.data_ptr()+t.numel()*t.element_size()))

    for seg in (0, 1):
        old = cell.old[seg].tolist()
        for dense in {m == D for m in cell.methods}:
            pages = cell.ids[dense, seg].tolist()
            last = cell.last[dense, seg].tolist()
            for i, ids in enumerate(pages):
                if dense:
                    require(ids == list(range(i*p, i*p+p-1+seg)) and last[i] == ids[-1])
                else:
                    require(old[i] == (1+seg)*b+i and last[i] == (2-seg)*b+i)
                    expected = [-1-i, *range(i*ctrl, (i+1)*ctrl)]
                    if seg:
                        expected.append(ctrl*b+i)
                    require(ids == expected+[-1-old[i], -1-last[i]])
            require(len(pages) == b)
    for method in cell.methods:
        for layer in cell.layers[method]:
            if method == D:
                storage(layer, b*p)
                continue
            packed = b*(ctrl+2)
            storage(layer.code, packed*sum(layer.strides.values()))
            storage(layer.meta, packed)
            storage(layer.dense, 3*b)
            require(layer.bases == {2: 0, 4: packed*layer.strides[2]})
            desc = layer.desc.tolist()
            offsets = layer.bases.copy()
            for axis in range(2):
                for i, row in enumerate(desc):
                    width = row[1+axis]
                    require(row[0] == i and row[3+2*axis:5+2*axis] == [offsets[width], layer.strides[width]])
                    offsets[width] += width*2048
            require(all(offsets[w] == layer.bases[w]+layer.strides[w] for w in offsets))
            for seg, (dest, meta) in enumerate(layer.dest):
                start = b*(ctrl+seg)
                require(meta.data_ptr() == layer.meta[start].data_ptr() and len(meta) == b)
                require(dest.tolist() == [[i, k, v, ko+start*ks, ks, vo+start*vs, vs]
                                          for i, k, v, ko, ks, vo, vs in desc])
    ranges.sort()
    require(all(x[1] <= y[0] for x, y in zip(ranges, ranges[1:])))
    return dict(passed=True, physical_slots=b, layers=len(cell.engine.model.model.layers),
                methods=list(cell.methods), disjoint_storages=len(ranges))


@torch.inference_mode()
def _untimed(cell, method):
    if method not in cell.choices:
        mode = D if method == D else method+"_Cartesian_Hoisted"
        cell.capture(method, mode, 1)
    cell._reset(method)
    steps, packs = cell.graphs[method]
    seals = 0
    for seg in (0, 1):
        for i in range(128):
            s = 128*seg+i
            cell.pos.fill_(cell.length-256+s)
            cell.active_len.fill_(i+1)
            cell.token.copy_(cell.tail[method][s, :, None])
            steps[seg].replay()
        if packs:
            packs[seg].replay()
            seals += 1
            err = cell._verify(method, seg)
            if err != 0.0:
                raise ValueError(f"Kill: {method} seal {seg} pack_max_abs_err={err}")
    torch.cuda.synchronize()
    if seals != (0 if method == D else 2):
        raise ValueError(f"Kill: {method} seal_count={seals}")
    return dict(seal_count=seals, pack_max_abs_err=0.0 if seals else None)


def dry(engine, books, mon, log):
    mon.reset_peak()
    cell = build(engine, books, 4096, 32, "S", mon)
    slots = check_slots(cell)
    result = dict(ids=[b["id"] for b in inputs(books, 32)], slots=slots,
                  **_untimed(cell, S), book0_rerun=False, passed=True, peak_bytes=mon.peak)
    log("dry", **result)
    return result


def solo(engine, books, length, batch, method, mon, log):
    """Called in a fresh model process, before loading any other KV table."""
    mon.reset_peak()
    result = capacity(engine, length, batch, (method,))
    result.update(allocation_attempted=False, peak_bytes=None)
    if result["status"] == "within_cap":
        result["allocation_attempted"] = True
        try:
            cell = build(engine, books, length, batch, "U" if method == U else "D", mon)
            if batch == 32:
                result["slots"] = check_slots(cell)
            result.update(_untimed(cell, method))
            result.update(status="fits", peak_bytes=mon.peak, residency=cell.residency)
        except torch.cuda.OutOfMemoryError as exc:
            result.update(status="allocation_failed", peak_bytes=mon.peak, error=str(exc))
        except MemoryError as exc:
            if not isinstance(exc.args[0], dict):
                raise
            result.update(exc.args[0], allocation_attempted=False)
    log("solo", method=method, result=result)
    return result


def _groups(target, schedule, mon, phase, warm, measure, log):
    def record(event, **fields):
        methods = target["rounds"][-1]["methods"]
        log(event, phase=phase, **fields,
            mean_power_W={m: fmean(r["power_W"]) for m, r in methods.items()},
            throttle_masks={m: sorted(set(r["clocks_throttle_reasons"])) for m, r in methods.items()})

    for _ in range(3):
        meter._group(target, schedule, NAMES, mon, warm, measure, record, micro=phase != "e2e")
        freqs = [rec["clock_summary"]["mean"] for rec in target["summary"].values()]
        gap = 100*(max(freqs)/min(freqs)-1)
        target["max_pairwise_clock_gap_pct"] = gap
        if gap <= 2:
            break


@torch.inference_mode()
def run(engine, books, length, batch, order, row, mon, peak_gbs, log, save):
    mon.reset_peak()
    cell = build(engine, books, length, batch, order, mon)
    schedule = {"US": meter.DUAL, "USD": meter.TRIPLE}[order]
    row.update(residency=cell.residency, ids=[b["id"] for b in inputs(books, batch)])
    if batch == 32:
        row["slots"] = check_slots(cell)
    scans = row.setdefault("tuning", {})
    for m in cell.methods:
        if m not in scans:
            jobs = [(D if m == D else m+"_"+k, p) for p in PPS for k in MODES[m]]
            scans[m] = scan(cell, m, jobs, mon, log)
        best = scans[m]["best"]
        cell.capture(m, best["mode"], best["PPS"])
    if "max_pairwise_clock_gap_pct" not in row:
        _groups(row, schedule, mon, "e2e",
                lambda m: cell.warmup(m, seconds=meter.WARM_SECONDS),
                lambda m: meter._decode(cell, m, mon), log)
        row["peak_bytes"] = mon.peak
        save()
    else:
        # Reconstitute the final KV after resuming from the E2E checkpoint.
        for m in cell.methods:
            _untimed(cell, m)
    jobs = {m: _Replay(cell, m) for m in cell.methods}
    row["pack_max_abs_err"] = {m: pack_check(jobs[m]) for m in (U, S)}
    replay = {m: job.check() for m, job in jobs.items()}
    attention = row["attention"] = dict(replay_max_abs_err=replay, max_abs_err=max(replay.values()),
                                         kv_bytes_read_per_step={m: job.sizes for m, job in jobs.items()})
    for job in jobs.values():
        job.graphs = [job.capture(seg) for seg in (0, 1)]
    for policy in ("hot", "clear_128MiB"):
        sweep = None if policy == "hot" else torch.empty(128*2**20, dtype=torch.uint8, device="cuda")
        block = attention[policy] = {}
        _groups(block, schedule, mon, policy, lambda m: jobs[m].warm(),
                lambda m: jobs[m].run(mon, sweep), log)
        for m, agg in block["summary"].items():
            size = fmean(jobs[m].sizes)
            bw = size / (1e6*agg["attention_ms"])
            agg.update(kv_bytes_mean_per_step=size, effective_GB_s=bw, peak_pct=100*bw/peak_gbs)
    row["peak_bytes"] = max(row["peak_bytes"], mon.peak)
    if order == "US":
        dense, quant = row["solo"][D], row["solo"][U]
        row["capacity"] = dict(solo_dense_status=dense["status"], solo_u_status=quant["status"],
                               solo_dense_projected_bytes=dense["solo_dense_projected_bytes"],
                               solo_u_peak_bytes=quant["peak_bytes"], dual_us_peak_bytes=row["peak_bytes"],
                               triple_shortfall_bytes=cell.residency["triple_shortfall_bytes"],
                               compression_bpe=3.0, same_quality_untying_savings="historical_estimate")
    blocks = (row, attention["hot"], attention["clear_128MiB"])
    row["passed"] = (all(s["passed"] for s in scans.values())
                     and all(b["max_pairwise_clock_gap_pct"] <= 2 for b in blocks)
                     and (order == "USD" or row["solo"][U]["status"] == "fits"))
    log("matrix_completed", passed=row["passed"], peak_bytes=row["peak_bytes"])
    save()
