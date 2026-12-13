"""EXP-11 RTX 4090 split-KV decode benchmark on paged EXP-10 wire buffers."""
import itertools
import json
import math
import os
import random
import statistics
import subprocess
from pathlib import Path

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError as error:
    raise RuntimeError("EXP-11 module 3B requires Triton on the CUDA host") from error


PEAK_GB_S = 1008.0  # NVIDIA Ada architecture whitepaper, RTX 4090 Appendix A.
W = 1
PAGE = 128
REPEATS = 15


def require_4090():
    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("EXP-11 module 3B requires NVIDIA CUDA")
    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    if props.name != "NVIDIA GeForce RTX 4090" or (props.major, props.minor) != (8, 9):
        raise RuntimeError(f"Expected a desktop RTX 4090, got {props.name}")
    uuid = getattr(props, "uuid", None)
    if not uuid:
        physical = torch.cuda._get_nvml_device_index(idx)
        uuid = subprocess.check_output(
            ["nvidia-smi", "-i", str(physical), "--query-gpu=uuid", "--format=csv,noheader"],
            text=True,
        ).strip()
    if not uuid:
        raise RuntimeError("Cannot establish physical GPU identity for module 3B")
    return dict(device=props.name, gpu_uuid=str(uuid), peak_bandwidth_GB_s=PEAK_GB_S,
                triton_version=triton.__version__, torch_version=str(torch.__version__),
                cuda_version=torch.version.cuda, total_device_bytes=props.total_memory)


@triton.jit
def _codes(ptr, t, BITS: tl.constexpr, T: tl.constexpr):
    D_BYTES: tl.constexpr = 16 * BITS
    word = tl.load(ptr + t[:, None] * D_BYTES + tl.arange(0, D_BYTES)[None, :])
    if BITS == 4:
        result = tl.reshape(tl.join(word & 15, word >> 4), (T, 128))
    else:
        even = tl.reshape(tl.join(word & 3, (word >> 4) & 3), (T, 64))
        odd = tl.reshape(tl.join((word >> 2) & 3, word >> 6), (T, 64))
        result = tl.reshape(tl.join(even, odd), (T, 128))
    return result.to(tl.float32)


@triton.jit
def _dequant(ptr, meta, t, d, bits, FIXED: tl.constexpr, KEY: tl.constexpr, T: tl.constexpr):
    if FIXED:
        code = _codes(ptr, t, FIXED, T)
    else:
        # bits is a scalar, common to every lane and query head in this CTA.
        if bits == 4:
            code = _codes(ptr, t, 4, T)
        else:
            code = _codes(ptr, t, 2, T)
    if KEY:
        scale = tl.load(meta + 2 * d).to(tl.float32)[None, :]
        lower = tl.load(meta + 2 * d + 1).to(tl.float32)[None, :]
    else:
        scale = tl.load(meta + 2 * t).to(tl.float32)[:, None]
        lower = tl.load(meta + 2 * t + 1).to(tl.float32)[:, None]
    return (scale * code + lower).to(tl.bfloat16)


@triton.jit
def _split(Q, CODE, META, DENSE, PAGE_IDS, DESC, PART, LSE, start,
           H: tl.constexpr, G: tl.constexpr, PAGES: tl.constexpr, PPS: tl.constexpr,
           KB: tl.constexpr, VB: tl.constexpr, PAIRED: tl.constexpr, T: tl.constexpr):
    split = tl.program_id(0)
    ph = start + tl.program_id(1)
    batch = tl.program_id(2)
    logical = tl.load(DESC + ph * 7)
    kbits = tl.load(DESC + ph * 7 + 1)
    if PAIRED:
        vbits = kbits
    else:
        vbits = tl.load(DESC + ph * 7 + 2)
    ko = tl.load(DESC + ph * 7 + 3)
    ks = tl.load(DESC + ph * 7 + 4)
    vo = tl.load(DESC + ph * 7 + 5)
    vs = tl.load(DESC + ph * 7 + 6)
    d = tl.arange(0, 128)
    g = tl.arange(0, 16)
    q = tl.load(Q + (((batch * H + logical) * G + g[:, None]) * 128 + d[None, :]),
                mask=g[:, None] < G, other=0.0)
    m = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    for j in range(PPS):
        p = tl.load(PAGE_IDS + batch * PAGES + split * PPS + j)
        for tile in tl.static_range(128 // T):
            t = tile * T + tl.arange(0, T)
            if p < 0:
                index = (((-1 - p) * 2 * H + ph) * 128 + t[:, None]) * 128 + d[None, :]
                k = tl.load(DENSE + index)
                v = tl.load(DENSE + index + H * 128 * 128)
            else:
                meta = META + ((p * 2 * H + ph) * 128 * 2)
                k = _dequant(CODE + ko + p * ks, meta, t, d, kbits, KB, True, T)
                v = _dequant(CODE + vo + p * vs, meta + H * 128 * 2,
                             t, d, vbits, VB, False, T)
            score = tl.dot(q, tl.trans(k)) * 0.12751743082459868  # log2(e) / sqrt(128)
            m2 = tl.maximum(m, tl.max(score, 1))
            keep = tl.exp2(m - m2)
            prob = tl.exp2(score - m2[:, None])
            z = z * keep + tl.sum(prob, 1)
            acc = acc * keep[:, None] + tl.dot(prob.to(tl.bfloat16), v)
            m = m2
    row = (((batch * H + logical) * (PAGES // PPS) + split) * G + g)
    tl.store(PART + row[:, None] * 128 + d[None, :], acc / z[:, None], mask=g[:, None] < G)
    tl.store(LSE + row, m + tl.log2(z), mask=g < G)


@triton.jit
def _merge(PART, LSE, OUT, G: tl.constexpr, N: tl.constexpr):
    bh = tl.program_id(0)
    g = tl.program_id(1)
    row = (bh * N + tl.arange(0, N)) * G + g
    d = tl.arange(0, 128)
    lse = tl.load(LSE + row)
    weights = tl.exp2(lse - tl.max(lse, 0))
    values = tl.load(PART + row[:, None] * 128 + d[None, :])
    output = tl.sum(values * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(OUT + (bh * G + g) * 128 + d, output)


class _Layer:
    def __init__(self, bits, n_pages, batch, seed):
        self.bits = bits
        self.h = h = len(bits[0])
        self.perm = sorted(range(h), key=lambda i: (bits[0][i], bits[1][i], i))
        self.pairs = [(bits[0][i], bits[1][i]) for i in self.perm]
        slots = [axis[i] for axis in bits for i in self.perm]
        count = {b: slots.count(b) for b in (2, 4)}
        rank = {2: 0, 4: 0}
        ctrl = batch * (n_pages - 1 - W)
        offsets = []
        for b in slots:
            base = 0 if b == 2 else ctrl * count[2] * 4096
            offsets.append((base + rank[b] * 2048 * b, count[b] * 2048 * b))
            rank[b] += 1
        rows = [(logical, *self.pairs[p], *offsets[p], *offsets[h + p])
                for p, logical in enumerate(self.perm)]
        self.desc = torch.tensor(rows, device="cuda", dtype=torch.int32)
        self.host_desc = rows
        gen = torch.Generator(device="cuda").manual_seed(seed)
        code_bytes = ctrl * sum(2048 * b for b in slots)
        self.code = torch.empty(code_bytes, dtype=torch.uint8, device="cuda").random_(0, 256, generator=gen)
        self.meta = torch.empty((ctrl, 2, h, 128, 2), dtype=torch.bfloat16, device="cuda")
        self.meta[..., 0].uniform_(0.15, 0.30, generator=gen)
        self.meta[..., 1].uniform_(-1.5, -0.5, generator=gen)
        self.dense = torch.empty((batch * (1 + W), 2, h, 128, 128),
                                 dtype=torch.bfloat16, device="cuda").normal_(generator=gen)
        self.payload = code_bytes + 2 * (self.meta.numel() + self.dense.numel())


def _workspace(h, g, length, batch):
    pages = length // PAGE
    pps = 1 if length == 4096 or batch * h < 16 else 4
    gen = torch.Generator(device="cuda").manual_seed(42)
    ids = torch.empty((batch, pages), dtype=torch.int32, device="cuda")
    ids[:, 1:-W] = torch.randperm(batch * (pages - 1 - W), device="cuda",
                                  generator=gen, dtype=torch.int32).reshape(batch, -1)
    dense_idx = -torch.arange(1, batch * (1 + W) + 1, device="cuda").reshape(batch, 1 + W)
    ids[:, 0] = dense_idx[:, 0]
    ids[:, -W:] = dense_idx[:, 1:]
    q = torch.randn((batch, h, g, 128), device="cuda", dtype=torch.bfloat16, generator=gen)
    shape = (batch, h, pages // pps, g)
    return (q, ids, torch.empty((*shape, 128), device="cuda", dtype=torch.float32),
            torch.empty(shape, device="cuda", dtype=torch.float32), torch.empty_like(q), pps)


def _schedule(layer, mode):
    if mode.startswith("Uniform"):
        return [(0, layer.h, *layer.pairs[0])]
    if mode.endswith("LUT"):
        return [(0, layer.h, 0, 0)]
    groups = []
    start = 0
    for pair, values in itertools.groupby(layer.pairs):
        size = sum(1 for _ in values)
        groups.append((start, size, *pair))
        start += size
    return groups


def _launch(layer, workspace, mode, groups):
    q, ids, part, lse, output, pps = workspace
    b, h, g, _ = q.shape
    pages = ids.shape[-1]
    for start, count, kb, vb in groups:
        _split[(pages // pps, count, b)](
            q, layer.code, layer.meta, layer.dense, ids, layer.desc, part, lse, start,
            h, g, pages, pps, kb, vb, mode == "Shared_PA_FusedLUT", 64, num_warps=4,
        )
    _merge[(b * h, g)](part, lse, output, g, pages // pps, num_warps=4)


def _reference(layer, workspace):
    q, ids, *_ = workspace
    b, h, g, _ = q.shape
    output = torch.empty_like(q)
    for physical, desc in enumerate(layer.host_desc):
        logical, kb, vb, ko, ks, vo, vs = desc
        kv = []
        for axis, (bits, offset, stride) in enumerate(((kb, ko, ks), (vb, vo, vs))):
            idx = ids[:, 1:-W].long()
            nbytes = 2048 * bits
            stream = layer.code[offset + idx[:, :, None] * stride + torch.arange(nbytes, device="cuda")]
            mask = (1 << bits) - 1
            code = torch.stack([(stream >> s) & mask for s in range(0, 8, bits)], dim=-1)
            code = code.reshape(b, -1, 128, 128).float()
            m = layer.meta[idx, axis, physical].float()
            scale, lower = (m[..., i].unsqueeze(-2 if axis == 0 else -1) for i in range(2))
            restored = (code * scale + lower).to(q.dtype)
            first = layer.dense[-1 - ids[:, :1].long(), axis, physical]
            recent = layer.dense[-1 - ids[:, -W:].long(), axis, physical]
            kv.append(torch.cat((first, restored, recent), dim=1).reshape(b, 1, -1, 128))
        query = q[:, logical].reshape(b, g, 1, 128)
        ref = F.scaled_dot_product_attention(query, kv[0].expand(-1, g, -1, -1),
                                              kv[1].expand(-1, g, -1, -1))
        output[:, logical] = ref.squeeze(2)
    return output


MODES = ("Uniform_2g128", "Uniform_4g128", "Shared_PA_FusedLUT", "Shared_PA_2bucket",
         "Unconstrained_Split", "Unconstrained_FusedLUT")


def _alignment(h, g):
    ws = _workspace(h, g, 4096, 2)
    errors = {}
    for mode in MODES:
        pairs = [(2, 2), (4, 2), (2, 4), (4, 4)]
        if mode.startswith("Shared"):
            pairs = [(4, 4), (2, 2)]
        elif mode.startswith("Uniform"):
            pairs = [(int(mode[8]),) * 2]
        bits = list(zip(*itertools.islice(itertools.cycle(pairs), h)))
        layer = _Layer(bits, 32, 2, 42)
        ref = _reference(layer, ws)
        _launch(layer, ws, mode, _schedule(layer, mode))
        err = (ws[4].float() - ref.float()).abs().max().item()
        errors[mode] = err
        if not math.isfinite(err) or err > 5e-3:
            raise RuntimeError(f"EXP-11 Triton {mode} max_abs_err={err} exceeds 5e-3")
    return errors


def _measure(call, evict):
    call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        call()
    graph.replay()
    pairs = []
    for _ in range(REPEATS):
        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        evict.zero_()
        begin.record()
        graph.replay()
        end.record()
        pairs.append((begin, end))
    torch.cuda.synchronize()
    return [begin.elapsed_time(end) * 1000 for begin, end in pairs]


def _summary(samples, nbytes):
    ordered = sorted(samples)
    m = statistics.median(ordered)
    i = (len(ordered) - 1) * 0.9
    f = i - int(i)
    p90 = ordered[int(i)] * (1 - f) + ordered[math.ceil(i)] * f
    bandwidth = nbytes / (m * 1000)
    return dict(median_us=m, p90_us=p90, kv_bytes=nbytes, effective_GB_s=bandwidth,
                fraction_peak=bandwidth / PEAK_GB_S, samples_us=samples)


def _bench_layout(table, length, batch, mode, ws, evict):
    pages = length // 128
    rng = random.Random(42)
    seeds = [rng.randrange(2 ** 32) for _ in table]
    h = len(table[0][0])
    physical = [batch * ((pages - 1 - W) * sum(2048 * b + 512 for axis in bits for b in axis)
                         + (1 + W) * 2 * h * 32768) for bits in table]
    free, total = torch.cuda.mem_get_info()
    # Reserve both allocator/capture overhead and the requested 23.5 GiB ceiling.
    available = min(free, int(23.5 * 2 ** 30) - (total - free)) - 512 * 2 ** 20
    resident = sum(physical) < available
    if not resident and (length, batch) != (65536, 16):
        raise RuntimeError(f"{length=} {batch=} requires full layer residency; available={available}")
    calls = []
    by_layer = []
    for idx, bits in enumerate(table):
        layer = _Layer(bits, pages, batch, seeds[idx])
        groups = _schedule(layer, mode)
        def call(layer=layer, groups=groups):
            _launch(layer, ws, mode, groups)
        samples = _measure(call, evict)
        by_layer.append(dict(layer=idx, physical_to_logical=layer.perm, pairs=layer.pairs,
                             **_summary(samples, layer.payload)))
        if resident:
            calls.append(call)
        del call, layer
    if resident:
        def run_all():
            for run in calls:
                run()
        totals = _measure(run_all, evict)
    else:
        totals = list(map(sum, zip(*(row["samples_us"] for row in by_layer))))
    return dict(mode="resident_cuda_graph" if resident else "sum_same_repeat_across_measured_layers",
                per_layer=by_layer, full_model=_summary(totals, sum(physical)))


def _bits(table):
    tensor = torch.as_tensor(table, device="cpu")
    if tensor.ndim != 3 or tensor.shape[1] != 2:
        raise ValueError("3B expects an actual [layers,2,kv_heads] calibration table")
    values = set(tensor.flatten().tolist())
    if values <= {0, 3}:
        tensor = torch.where(tensor == 3, 4, 2)
    elif not values <= {2, 4}:
        raise ValueError(f"Unknown slot encodings: {values}")
    return tensor.int().tolist()


def run_triton_model(model_key, grouped_luts, gqa, log=print, on_cell=None, checkpoint_dir=None):
    """Call on a model-free 4090, after all LUTs for this model have been frozen."""
    device = require_4090()
    budgets = ("2.625", "3.000")
    tables = {budget: {name: _bits(grouped_luts[budget][name])
                       for name in ("Budget_Verify", "Shared_PA")} for budget in budgets}
    first = tables[budgets[0]]["Budget_Verify"]
    h = len(first[0][0])
    for group in tables.values():
        if any(k != v for k, v in group["Shared_PA"]):
            raise ValueError("Shared_PA contains heterogeneous physical heads")
        if sum(b for l in group["Budget_Verify"] for a in l for b in a) != sum(
                b for l in group["Shared_PA"] for a in l for b in a):
            raise ValueError("Shared_PA and Unconstrained have different payload budgets")
    errors = _alignment(h, gqa)
    log(f"3B Triton {model_key} GPU={device['gpu_uuid']} max_abs_err={errors}")
    result = dict(device=device, numerical_alignment=errors, cells={}, roofline={},
                  protocol=dict(sink_pages=1, W=W, page_tokens=128, gqa=gqa,
                                repetitions=REPEATS, seed=42, timing="CUDA graph GPU events",
                                cache="128 MiB L2 eviction before each timed graph",
                                payload="actual per-layer randomized codewords and BF16 scale/min pairs",
                                effective_GB_s="unique KV code, BF16 metadata and protected page bytes / time",
                                peak_source="NVIDIA Ada Architecture Whitepaper, Appendix A"))
    evict = torch.empty(128 * 2 ** 20, dtype=torch.uint8, device="cuda")
    uniform = {b: [[[b] * h, [b] * h] for _ in first] for b in (2, 4)}
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir) / model_key / device["gpu_uuid"]
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    inputs = dict(model=model_key, device=device, protocol=result["protocol"], actual_luts=tables,
                  modes=list(MODES), timing_implementation=1)
    for length, batch in itertools.product((4096, 16384, 65536), (1, 4, 16)):
        paths = {b: checkpoint_dir / f"{length}-{batch}-{b}.json" for b in budgets} if checkpoint_dir else {}
        restored = {}
        for b, path in paths.items():
            if path.is_file():
                with path.open(encoding="utf-8") as stream:
                    previous = json.load(stream)
                cell = previous["cell"]
                if previous["inputs"] == inputs and (cell["context"], cell["batch"], cell["budget"]) == (length, batch, b):
                    restored[b] = cell
        complete = len(restored) == len(budgets)
        ws = None if complete else _workspace(h, gqa, length, batch)
        endpoints = {}
        for budget in budgets:
            key = f"{budget}/{length}/{batch}"
            if complete:
                result["cells"][key] = restored[budget]
                continue
            rows = {}
            for mode in MODES:
                if mode in endpoints:
                    rows[mode] = endpoints[mode]
                    continue
                if mode.startswith("Uniform"):
                    table = uniform[int(mode[8])]
                else:
                    table = tables[budget]["Shared_PA" if mode.startswith("Shared") else "Budget_Verify"]
                torch.cuda.empty_cache()
                rows[mode] = _bench_layout(table, length, batch, mode, ws, evict)
                if mode.startswith("Uniform"):
                    endpoints[mode] = rows[mode]
            best = min(("Shared_PA_FusedLUT", "Shared_PA_2bucket"),
                       key=lambda name: rows[name]["full_model"]["median_us"])
            ref = {name: rows[name]["full_model"]["median_us"]
                   for name in (best, "Uniform_2g128", "Uniform_4g128")}
            comparison = {mode: {name: r["full_model"]["median_us"] / t for name, t in ref.items()}
                          for mode, r in rows.items()}
            cell = dict(context=length, batch=batch, budget=budget, layouts=rows,
                        faster_Shared_PA=best, median_latency_ratios=comparison)
            result["cells"][key] = cell
            if paths:
                path = paths[budget]
                tmp = path.with_suffix(f".{os.getpid()}.tmp")
                with tmp.open("w", encoding="utf-8") as stream:
                    json.dump(dict(inputs=inputs, cell=cell), stream, separators=(",", ":"), allow_nan=False)
                tmp.replace(path)
            if on_cell:
                on_cell(model_key, cell)
        if (length, batch) == (16384, 16):
            roofline_cell = result["cells"][f"{budgets[0]}/{length}/{batch}"]
            bw = roofline_cell["layouts"]["Uniform_4g128"]["full_model"]["effective_GB_s"]
            result["roofline"] = dict(uniform4_GB_s=bw, fraction_peak=bw / PEAK_GB_S,
                                      go=bw >= 450 and bw / PEAK_GB_S >= 0.45, inconclusive=bw < 300)
            log(f"3B Triton {model_key} Uniform_4g128 16K batch=16 {bw:.2f} GB/s")
        del ws
    return result
