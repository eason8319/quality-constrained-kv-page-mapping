"""EXP-12 paged attention on one locked RTX 4090. Uses EXP-11's wire format and timer."""
import ctypes
import itertools
import json
import math
import random

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import exp_11_triton as base
from exp_11_triton import _split


BASE_UUID = "cb129fa3-b9f9-f464-65ed-2a494f4e6d77"
HOISTED = ("Shared_PA_HoistedLUT", "Unconstrained_HoistedLUT")
DENSE = "BF16_Dense"
BUDGETS = ("2.625", "3.000")


def uuid_string(value):
    return str(value).lower().removeprefix("gpu-")


def locked_device(expected_uuid):
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Part A requires one visible, Slurm-allocated RTX 4090")
    device = base.require_4090()
    if expected_uuid == "allocated":
        import os
        if not os.environ.get("SLURM_JOB_ID"):
            raise RuntimeError("Selecting the allocated GPU requires an active Slurm allocation")
    elif uuid_string(device["gpu_uuid"]) != uuid_string(expected_uuid):
        raise RuntimeError(f"Allocated GPU {device['gpu_uuid']} differs from the Part A lock {expected_uuid}")
    return device


@triton.jit
def _hoisted(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start,
             H: tl.constexpr, G: tl.constexpr, PAGES: tl.constexpr, PPS: tl.constexpr,
             PAIRED: tl.constexpr, T: tl.constexpr):
    # Inline complete specialized EXP-11 page loops. No runtime bit-width
    # remains in any of their dequantizers, including the PPS=4 path.
    ph = start + tl.program_id(1)
    kb = tl.load(DESC + ph * 7 + 1)
    if PAIRED:
        if kb == 2:
            _split(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start, H, G, PAGES, PPS, 2, 2, True, T)
        else:
            _split(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start, H, G, PAGES, PPS, 4, 4, True, T)
    else:
        vb = tl.load(DESC + ph * 7 + 2)
        if kb == 2:
            if vb == 2:
                _split(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start, H, G, PAGES, PPS, 2, 2, False, T)
            else:
                _split(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start, H, G, PAGES, PPS, 2, 4, False, T)
        else:
            if vb == 2:
                _split(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start, H, G, PAGES, PPS, 4, 2, False, T)
            else:
                _split(Q, CODE, META, DENSE_KV, IDS, DESC, PART, LSE, start, H, G, PAGES, PPS, 4, 4, False, T)


@triton.jit
def _dense_split(Q, KV, IDS, PART, LSE, H: tl.constexpr, G: tl.constexpr,
                 PAGES: tl.constexpr, PPS: tl.constexpr, T: tl.constexpr):
    split, h, b = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    d, g = tl.arange(0, 128), tl.arange(0, 16)
    q = tl.load(Q + (((b * H + h) * G + g[:, None]) * 128 + d[None, :]),
                mask=g[:, None] < G, other=0.0)
    m = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    for j in range(PPS):
        page = tl.load(IDS + b * PAGES + split * PPS + j)
        for tile in tl.static_range(128 // T):
            t = tile * T + tl.arange(0, T)
            index = (((page.to(tl.int64) * 2 * H + h) * 128 + t[:, None]) * 128 + d[None, :])
            k = tl.load(KV + index)
            v = tl.load(KV + index + H * 128 * 128)
            score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
            m2 = tl.maximum(m, tl.max(score, 1))
            keep = tl.exp2(m - m2)
            prob = tl.exp2(score - m2[:, None])
            z = z * keep + tl.sum(prob, 1)
            acc = acc * keep[:, None] + tl.dot(prob.to(tl.bfloat16), v)
            m = m2
    row = ((b * H + h) * (PAGES // PPS) + split) * G + g
    tl.store(PART + row[:, None] * 128 + d[None, :], acc / z[:, None], mask=g[:, None] < G)
    tl.store(LSE + row, m + tl.log2(z), mask=g < G)


def _dense_ids(ws):
    ids = ws[1]
    count = ids.shape[0] * (ids.shape[1] - 2)
    return torch.where(ids < 0, count - 1 - ids, ids)


def _dense_layer(batch, pages, heads, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return torch.empty((batch * pages, 2, heads, 128, 128), device="cuda",
                       dtype=torch.bfloat16).normal_(generator=gen)


def _launchers(mode, ws, layer, groups, dense_ids):
    q, ids, part, lse, output, pps = ws
    b, h, g, _ = q.shape
    pages = ids.shape[1]
    result = []
    if mode == DENSE:
        grid = (pages // pps, h, b)
        result.append((_dense_split, grid, (q, layer, dense_ids, part, lse, h, g, pages, pps, 64),
                       layer.numel() * 2, (0, h, 16, 16)))
    else:
        for start, count, kb, vb in groups:
            args = (q, layer.code, layer.meta, layer.dense, ids, layer.desc, part, lse,
                    start, h, g, pages, pps)
            grid = (pages // pps, count, b)
            if mode in HOISTED:
                fn, args = _hoisted, args + (mode.startswith("Shared"), 64)
            else:
                fn, args = _split, args + (kb, vb, mode == "Shared_PA_FusedLUT", 64)
            pairs = layer.pairs[start:start+count]
            payload = b * ((pages-2) * sum(2048*(k+v)+1024 for k,v in pairs)
                           + 2 * 2 * count * 32768)
            result.append((fn, grid, args, payload, (start, count, kb, vb)))
    # Merge reads FP32 partials + log-sum-exp. Keep this traffic distinct from KV bandwidth.
    result.append((base._merge, (b*h,g), (part,lse,output,g,pages//pps),
                   4 * (part.numel()+lse.numel()) + output.numel()*2, None))
    return result


def _call(item):
    kernel, grid, args, _, _ = item
    if kernel is _dense_split:
        # With no format branch, Triton pipelines dense K/V tile loads. The
        # default three stages need 137216 shared bytes at PPS=4 on SM89.
        return kernel[grid](*args, num_warps=4, num_stages=1)
    return kernel[grid](*args, num_warps=4)


def _launch(items):
    for item in items:
        _call(item)


def _properties(kernel):
    active = ctypes.c_int()
    cuda = ctypes.CDLL("libcuda.so.1")
    block = kernel.metadata.num_warps * 32
    shared = kernel.metadata.shared
    status = cuda.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(active), ctypes.c_void_p(kernel.function), ctypes.c_int(block), ctypes.c_size_t(shared))
    if status:
        raise RuntimeError(f"CUDA occupancy query returned {status}")
    maximum = torch.cuda.get_device_properties(0).max_threads_per_multi_processor
    return dict(n_regs=kernel.n_regs, n_spills=kernel.n_spills, shared_bytes=shared,
                num_warps=kernel.metadata.num_warps,num_stages=kernel.metadata.num_stages,
                threads_per_CTA=block, active_CTAs_per_SM=active.value,
                theoretical_SM_occupancy=active.value*block/maximum)


def _profile(items, layer_index, profiles, evict):
    for item in items:
        kernel = _call(item)
        grid, payload, group = item[1], item[3], item[4]
        # Separate load/geometry and launch count even for identical cubins.
        key = f"{kernel.hash}/{grid}/{group}/{payload}"
        if key not in profiles:
            stats = base._summary(base._measure(lambda: _call(item), evict), payload)
            stats["bytes_basis"] = "partial and output traffic" if group is None else "unique KV bytes"
            profiles[key] = dict(layer=layer_index, kernel=kernel.name, grid=list(grid),
                                 group=group, **_properties(kernel), timing=stats)


def _alignment(h, g):
    errors = {}
    pairs = [(2,2),(4,2),(2,4),(4,4)]
    for pps in (1,4):
        ws = list(base._workspace(h, g, 4096, 2))
        if pps == 4:
            shape = (2, h, 32//pps, g)
            ws[2] = torch.empty((*shape,128), device="cuda", dtype=torch.float32)
            ws[3] = torch.empty(shape, device="cuda", dtype=torch.float32)
            ws[5] = pps
        ids = _dense_ids(ws)
        for mode in (*HOISTED,DENSE):
            if mode == DENSE:
                layer = _dense_layer(2, 32, h, 42)
                ref = torch.empty_like(ws[0])
                for head in range(h):
                    kv = [layer[ids.long(),axis,head].reshape(2,1,4096,128).expand(-1,g,-1,-1)
                          for axis in range(2)]
                    ref[:,head] = F.scaled_dot_product_attention(ws[0][:,head].unsqueeze(2), *kv).squeeze(2)
                groups = ()
            else:
                bits = pairs if mode.startswith("Unconstrained") else [(2,2),(4,4)]
                bits = list(zip(*itertools.islice(itertools.cycle(bits), h)))
                layer = base._Layer(bits, 32, 2, 42)
                groups = base._schedule(layer,mode)
                ref = base._reference(layer,ws)
            _launch(_launchers(mode,ws,layer,groups,ids))
            err = (ref.float()-ws[4].float()).abs().max().item()
            errors[f"{mode}/PPS{pps}"] = err
    return errors


def _bench(table, length, batch, mode, ws, ids, evict, archived=None):
    pages, h = length//128, ws[0].shape[1]
    rng = random.Random(42)
    payload = [batch*pages*2*h*32768 if mode == DENSE else
               batch*((pages-2)*sum(2048*b+512 for axis in bits for b in axis) + 4*h*32768)
               for bits in table]
    free, total = torch.cuda.mem_get_info()
    available = min(free, int(23.5*2**30) - (total-free)) - 512*2**20
    resident = sum(payload) < available
    if archived is None and mode != DENSE and not resident and (length,batch) != (65536,16):
        raise RuntimeError(f"EXP-11 residency required for {mode} {length=} {batch=}")
    by_layer, calls, profiles, seen = [], [], {}, set()
    for idx,bits in enumerate(table):
        seed = rng.randrange(2**32)
        pairs = sorted(zip(*bits))
        if mode == DENSE:
            groups = ()
        elif mode.startswith("Uniform"):
            groups = [(0,h,*pairs[0])]
        elif mode.endswith("LUT"):
            groups = [(0,h,0,0)]
        else:
            groups = []
            start = 0
            for pair, rows in itertools.groupby(pairs):
                size = sum(1 for _ in rows)
                groups.append((start,size,*pair))
                start += size
        # Previous latency rows have already measured every layer. Only materialize
        # representatives for previously unseen launch configurations on the locked card.
        # Distinct LUT contents share the same compiler binary, but affect its branch mix.
        signature = (tuple(groups),tuple(pairs))
        if archived is not None and signature in seen:
            continue
        layer = (_dense_layer(batch,pages,h,seed) if mode == DENSE else base._Layer(bits,pages,batch,seed))
        items = _launchers(mode,ws,layer,groups,ids)
        if signature not in seen:
            _profile(items,idx,profiles,evict)
            seen.add(signature)
        if archived is None:
            samples = base._measure(lambda: _launch(items),evict)
            by_layer.append(dict(layer=idx, **base._summary(samples,payload[idx])))
            if resident:
                calls.append(items)
        del items,layer
    if archived is not None:
        return dict(mode=archived["mode"], timing_source="EXP-11 same physical GPU",
                    full_model=archived["full_model"], per_layer=archived["per_layer"], kernels=profiles)
    if resident:
        def run_all():
            for items in calls:
                _launch(items)
        totals = base._measure(run_all,evict)
    else:
        totals = list(map(sum,zip(*(r["samples_us"] for r in by_layer))))
    return dict(mode="resident_cuda_graph" if resident else "sum_same_repeat_across_measured_layers",
                timing_source="EXP-12", full_model=base._summary(totals,sum(payload)),
                per_layer=by_layer,kernels=profiles)


def run_attention(arch, details, tables, previous, device, log, checkpoint=None):
    from exp_11_equal_byte_tradeoff_selective_calib_and_shared_order_triton import table_shape
    layers, _, heads = details["shape"]
    g = details["GQA"]
    reuse = (uuid_string(device["gpu_uuid"]) == BASE_UUID
             and uuid_string(previous["device"]["gpu_uuid"]) == BASE_UUID
             and all(device[k] == previous["device"][k] for k in ("torch_version","triton_version","cuda_version")))
    errors = dict(previous["numerical_alignment"]) if reuse else base._alignment(heads,g)
    errors.update(_alignment(heads,g))
    log("triton_alignment", model=arch, max_abs_err=errors)
    if any(not math.isfinite(v) or v > 5e-3 for v in errors.values()):
        raise RuntimeError(f"Triton alignment failed on {arch}: {errors}")
    actual = {b:{name:base._bits(table_shape(tables[b][name],layers,heads))
                 for name in ("Shared_PA","Budget_Verify")} for b in BUDGETS}
    uniform = {width:[[[width]*heads for _ in range(2)] for _ in range(layers)] for width in (2,4)}
    protocol = dict(previous["protocol"],tile_tokens=64,num_warps=4,
                    BF16_Dense_num_stages=1,HoistedLUT_num_stages="Triton 3.1 CUDA default (3)")
    result = dict(device=device, numerical_alignment=errors, cells={}, protocol=protocol,
                  n_spills_definition="Triton 3.1 cubin local bytes per thread divided by four",
                  occupancy_source="CUDA cuOccupancyMaxActiveBlocksPerMultiprocessor")
    if checkpoint is not None:
        checkpoint.mkdir(parents=True,exist_ok=True)
    evict = torch.empty(128*2**20, dtype=torch.uint8,device="cuda")
    for n,batch in itertools.product((4096,16384,65536),(1,4,16)):
        ws = base._workspace(heads,g,n,batch)
        ids = _dense_ids(ws)
        endpoints = {}
        for budget in BUDGETS:
            key = f"{budget}/{n}/{batch}"
            path = checkpoint/f"{n}-{batch}-{budget}.json" if checkpoint is not None else None
            if path is not None and path.is_file():
                cell = json.loads(path.read_text(encoding="utf-8"))
                result["cells"][key] = cell
                endpoints.update({k:v for k,v in cell["layouts"].items() if k.startswith("Uniform") or k == DENSE})
                continue
            rows = {}
            for mode in (*base.MODES,*HOISTED,DENSE):
                if mode in endpoints:
                    rows[mode] = endpoints[mode]
                    continue
                if mode.startswith("Uniform") or mode == DENSE:
                    table = uniform[4 if mode == DENSE else int(mode[8])]
                else:
                    table = actual[budget]["Shared_PA" if mode.startswith("Shared") else "Budget_Verify"]
                old = previous["cells"][key]["layouts"].get(mode) if reuse else None
                if (mode,n,batch) == ("Uniform_4g128",16384,16):
                    old = None
                torch.cuda.empty_cache()
                row = rows[mode] = _bench(table,n,batch,mode,ws,ids,evict,old)
                if (mode,n,batch) == ("Uniform_4g128",16384,16):
                    if row["full_model"]["effective_GB_s"] < 450:
                        if checkpoint is not None:
                            (checkpoint/"bandwidth-gate.json").write_text(json.dumps(row,allow_nan=False),
                                                                         encoding="utf-8")
                        raise RuntimeError(f"Uniform_4g128 bandwidth gate: {row['full_model']['effective_GB_s']} GB/s")
                if mode.startswith("Uniform") or mode == DENSE:
                    endpoints[mode] = row
            med = {name:r["full_model"]["median_us"] for name,r in rows.items()}
            best_shared = min((name for name in med if name.startswith("Shared")),key=med.get)
            best_uncon = min((name for name in med if name.startswith("Unconstrained")),key=med.get)
            result["cells"][key] = dict(context=n,batch=batch,budget=budget,PPS=ws[5],layouts=rows,
                fastest_Shared_PA=best_shared,fastest_Unconstrained=best_uncon,
                best_unconstrained_to_best_shared_latency_ratio=med[best_uncon]/med[best_shared],
                median_latency_ratios={k:{ref:t/med[ref] for ref in (DENSE,"Uniform_4g128",best_shared,
                                                                     "Unconstrained_FusedLUT")}
                                       for k,t in med.items()})
            if path is not None:
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(result["cells"][key],separators=(",",":"),allow_nan=False),
                               encoding="utf-8")
                tmp.replace(path)
        del ws,ids
    return result
