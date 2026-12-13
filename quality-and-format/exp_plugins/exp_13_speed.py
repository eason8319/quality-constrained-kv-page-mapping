"""EXP-13 attention. Keep EXP-11/12 kernels, wire buffers and event protocol."""
import functools
import itertools
import math
import random
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import torch
import exp_11_triton as base
import exp_12_part_a_triton as attn


UNC = ("Unconstrained_Split", "Unconstrained_FusedLUT", "Unconstrained_HoistedLUT")
SPA = ("Shared_PA_2bucket", "Shared_PA_FusedLUT", "Shared_PA_HoistedLUT")
SHAPES = ((4096, 16), (16384, 4), (16384, 16))


def _workspace(h, g, n, b, pps=None):
    ws = list(base._workspace(h, g, n, b))
    if pps and pps != ws[5]:
        shape = (b, h, n // 128 // pps, g)
        ws[2] = torch.empty((*shape, 128), device="cuda", dtype=torch.float32)
        ws[3] = torch.empty(shape, device="cuda", dtype=torch.float32)
        ws[5] = pps
    return ws


def _items(name, layer, ws):
    return attn._launchers(name, ws, layer, base._schedule(layer, name), None)


def _alignment(h, g, extended):
    errors = {}
    for modes, pairs in ((UNC, [(2, 2), (4, 2), (2, 4), (4, 4)]),
                         (SPA, [(4, 4), (2, 2)]), (("Uniform_4g128",), [(4, 4)])):
        bits = list(zip(*itertools.islice(itertools.cycle(pairs), h)))
        layer = base._Layer(bits, 32, 2, 42)
        ref = base._reference(layer, _workspace(h, g, 4096, 2))
        for pps in ((1, 2, 4) if extended else (1, 4)):
            ws = _workspace(h, g, 4096, 2, pps)
            for mode in modes:
                attn._launch(_items(mode, layer, ws))
                err = (ref.float() - ws[4].float()).abs().max().item()
                errors[f"{mode}/PPS{pps}"] = err
                if not math.isfinite(err) or err > 5e-3:
                    raise RuntimeError(f"Triton alignment failed {mode}/{pps}: {err}")
    return errors


def _measure(items, evict):
    # These kernels use preallocated tensors only. Direct capture avoids a
    # global Python GC + allocator flush on every nonresident layer.
    attn._launch(items)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(torch.cuda.Stream()):
        graph.capture_begin()
        attn._launch(items)
        graph.capture_end()
    graph.replay()
    pairs = []
    for _ in range(base.REPEATS):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        evict.zero_()
        start.record()
        graph.replay()
        end.record()
        pairs.append((start, end))
    torch.cuda.synchronize()
    return [start.elapsed_time(end) * 1000 for start, end in pairs]


def _bench(table, modes, ws, evict, rep=None):
    b, h = ws[0].shape[:2]
    pages = ws[1].size(1)
    dense = modes == (attn.DENSE,)
    ids = attn._dense_ids(ws) if dense else None
    payload = (len(table)*pages*b*h*65536 if dense else
               sum(b * ((pages - 2) * sum(2048*w + 512 for a in bits for w in a)
                        + 4*h*32768) for bits in table))
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    resident = payload < min(free, int(23.5*2**30) - (total - free)) - 512*2**20
    rows = {m: dict(mode="resident_cuda_graph" if resident else "sum_per_layer",
                    timing_source="EXP-13") for m in modes}
    rng = random.Random(42)
    calls = {m: [] for m in modes}
    for i, bits in enumerate(table):
        seed = rng.randrange(2**32)
        layer = attn._dense_layer(b, pages, h, seed) if dense else base._Layer(bits, pages, b, seed)
        for m in modes:
            items = attn._launchers(m, ws, layer, (), ids) if dense else _items(m, layer, ws)
            row = rows[m]
            if resident:
                calls[m].extend(items)
            if not resident or i == rep:
                nbytes = layer.numel()*2 if dense else layer.payload
                timing = base._summary(_measure(items, evict), nbytes)
                if not resident:
                    row.setdefault("per_layer", []).append(dict(layer=i, **timing))
                if i == rep:
                    row["representative_layer"] = dict(layer=i, pairs=layer.pairs,
                        physical_to_logical=layer.perm, timing=timing, kernels=_profile(items))
            del items
        del layer
    for m, row in rows.items():
        samples = (_measure(calls[m], evict) if resident else
                   list(map(sum, zip(*(p["samples_us"] for p in row["per_layer"])))))
        row["full_model"] = base._summary(samples, payload)
    return rows


def _evict():
    return torch.empty(128*2**20, device="cuda", dtype=torch.uint8)


def gate(arch, spec, tables, result, save):
    layers, _, h = spec["shape"]
    g = spec["GQA"]
    if "gate" not in result:
        uniform = [[[4]*h, [4]*h] for _ in range(layers)]
        mode = "Uniform_4g128"
        ws = _workspace(h, g, 16384, 16)
        result["gate"] = _bench(uniform, (mode,), ws, _evict())[mode]
        save()
        del ws
        torch.cuda.empty_cache()
    speed = result["gate"]["full_model"]["effective_GB_s"]
    if not math.isfinite(speed) or speed < 450:
        raise RuntimeError(f"KILL: Uniform_4g128 16384/B16 {arch} = {speed} GB/s")
    if "numerical_alignment" not in result:
        result["numerical_alignment"] = _alignment(h, g, arch in ("qwen", "llama"))
        save()


def _tables(spec, tables, budget):
    return [base._bits(torch.as_tensor(tables[budget][k], device="cpu").reshape(spec["shape"]))
            for k in ("NLGN_Unverified", "Shared_PA")]


def _endpoints(spec, result, ws, evict):
    layers, _, h = spec["shape"]
    n, b = ws[1].size(1)*128, ws[0].size(0)
    rows = {}
    for name, w in (("Uniform_2g128", 2), ("Uniform_4g128", 4), (attn.DENSE, 4)):
        if (n, b, name) == (16384, 16, "Uniform_4g128"):
            rows[name] = result["gate"]
        else:
            table = [[[w]*h, [w]*h] for _ in range(layers)]
            rows.update(_bench(table, (name,), ws, evict))
    return rows


def m1(arch, spec, tables, result, save):
    cells = result.setdefault("cells", {})
    evict = _evict()
    for n, b in itertools.product((4096, 16384, 65536), (1, 4, 16)):
        ws = _workspace(spec["shape"][2], spec["GQA"], n, b)
        endpoints = {}
        for budget in attn.BUDGETS:
            key = f"{budget}/{n}/{b}"
            if key in cells:
                endpoints = {m:r for m,r in cells[key]["layouts"].items() if m not in UNC + SPA}
                continue
            unc, spa = _tables(spec, tables, budget)
            rows = _bench(unc, UNC, ws, evict)
            rows.update(_bench(spa, SPA, ws, evict))
            med = {name: row["full_model"]["median_us"] for name, row in rows.items()}
            u, s = (min(names, key=med.get) for names in (UNC, SPA))
            dual = min((UNC[0], UNC[2]), key=med.get)
            cell = dict(budget=budget, context=n, batch=b, PPS=ws[5], layouts=rows,
                fastest_Shared_PA=s, fastest_Unconstrained=u, fastest_dual_Unconstrained=dual,
                best_unconstrained_to_best_shared_latency_ratio=med[u]/med[s],
                best_dual_to_best_shared_latency_ratio=med[dual]/med[s])
            if spec.get("remeasure_endpoints"):
                if not endpoints:
                    endpoints = _endpoints(spec, result, ws, evict)
                rows.update(endpoints)
                old = {}
                for label, modes, current in (("Budget_Verify", UNC, unc),
                                              ("Budget_Verify_Shared_PA", SPA, spa)):
                    if label not in tables[budget]:
                        continue
                    bits = base._bits(torch.as_tensor(tables[budget][label]).reshape(spec["shape"]))
                    old.update({m:rows[m] for m in modes} if bits == current else
                               _bench(bits, modes, ws, evict))
                cell["remeasured_Budget_Verify"] = old
            cells[key] = cell
            save()
        del ws


def _sass_counts(disasm):
    # SM89 cuobjdump: /*address*/ @predicate OPCODE.modifiers args; /*binary*/
    pattern = r"/\*([0-9a-fA-F]+)\*/\s*(@\S+\s+)?([A-Z][\w.]*)([^;\r\n]*);"
    code = [(int(pc, 16), bool(pred), op.split(".")[0], args)
            for pc, pred, op, args in re.findall(pattern, disasm)]
    if not code:
        raise RuntimeError("cuobjdump returned no SM89 SASS instructions")
    # Only reachable instructions on CFG cycles count as loop-body code.
    # Backward jumps from cold branches to a common epilogue are not loops.
    succ = {pc: [] for pc, _, _, _ in code}
    rev = {pc: [] for pc in succ}
    for i, (pc, pred, op, args) in enumerate(code):
        if op in ("BRA", "JMP"):
            addr = re.search(r"0x([0-9a-fA-F]+)", args)
            if addr and int(addr[1], 16) in succ:
                succ[pc].append(int(addr[1], 16))
        if (pred or op not in ("BRA", "JMP", "EXIT", "RET")) and i+1 < len(code):
            succ[pc].append(code[i+1][0])
        for dst in succ[pc]:
            rev[dst].append(pc)
    order, seen = [], set()
    stack = [(code[0][0], False)]
    while stack:
        pc, visited = stack.pop()
        if visited:
            order.append(pc)
        elif pc not in seen:
            seen.add(pc)
            stack.append((pc, True))
            stack.extend((dst, False) for dst in succ[pc])
    loop = set()
    for pc in reversed(order):
        if pc not in seen:
            continue
        stack, component = [pc], []
        while stack:
            src = stack.pop()
            if src in seen:
                seen.remove(src)
                component.append(src)
                stack.extend(rev[src])
        if len(component) > 1:
            loop.update(component)
    counts = dict(total_instructions=len(code), loop_instructions=len(loop))
    for op in ("LDL", "STL"):
        pcs = {pc for pc, _, name, _ in code if name == op}
        counts[op] = len(pcs)
        counts["loop_"+op] = len(loop & pcs)
    return counts


@functools.lru_cache(None)
def _static(kernel):
    dump = shutil.which("cuobjdump")
    if not dump:
        candidates = (Path("/cluster/apps/cuda/12.3/bin/cuobjdump"),
                      Path(base.triton.__file__).parent / "backends/nvidia/bin/cuobjdump")
        dump = str(next(p for p in candidates if p.is_file()))
    with tempfile.NamedTemporaryFile(suffix=".cubin") as f:
        f.write(kernel.asm["cubin"])
        f.flush()
        sass = subprocess.check_output([dump, "--dump-sass", f.name], text=True)
    return dict(kernel=kernel.name, **attn._properties(kernel), sass=_sass_counts(sass))


def _profile(items):
    return [dict(grid=item[1], group=item[4], **_static(attn._call(item))) for item in items]


def _representative(unc, spa):
    # Choose the same layer index for both layouts and all shapes/PPS.
    return max(range(len(unc)), key=lambda i: (len(set(zip(*unc[i]))), len(set(zip(*spa[i])))))


def m4(arch, spec, tables, result, save):
    unc, spa = _tables(spec, tables, "3.000")
    i = _representative(unc, spa)
    result.update(representative_layer=i, unc_buckets=len(set(zip(*unc[i]))),
        static_scope="cuobjdump SASS. Total includes NOP. Loop counts include reachable direct-branch "
                     "cycles only. Static counts cannot establish dynamic stalls.")
    cells = result.setdefault("cells", {})
    evict = _evict()
    for n, b in SHAPES:
        for pps in (1, 2, 4):
            key = f"{n}/{b}/{pps}"
            if key in cells:
                continue
            ws = _workspace(spec["shape"][2], spec["GQA"], n, b, pps)
            rows = _bench(unc, UNC, ws, evict, i)
            rows.update(_bench(spa, (SPA[0], SPA[2]), ws, evict, i))
            ratio = rows[UNC[2]]["full_model"]["median_us"]/rows[UNC[0]]["full_model"]["median_us"]
            cells[key] = dict(budget="3.000", context=n, batch=b, PPS=pps, layouts=rows,
                              hoisted_to_split_ratio=ratio)
            save()
            del ws


def ncu(arch, spec, tables, result, save):
    """One profiled launch per subkernel. Launch order indexes NCU's raw CSV IDs."""
    unc, spa = _tables(spec, tables, "3.000")
    i = _representative(unc, spa)
    if len(set(zip(*unc[i]))) != 4:
        raise ValueError(f"{arch} lacks a full four-bucket layer")
    rng = random.Random(42)
    for _ in range(i+1):
        seed = rng.randrange(2**32)
    layers = (base._Layer(unc[i], 128, 16, seed), base._Layer(spa[i], 128, 16, seed))
    calls, launches = [], []
    for pps in (1, 2, 4):
        ws = _workspace(spec["shape"][2], spec["GQA"], 16384, 16, pps)
        for layer, names in zip(layers, (UNC, (SPA[0], SPA[2]))):
            for name in names:
                for item in _items(name, layer, ws):
                    kernel = attn._call(item)
                    calls.append(item)
                    launches.append(dict(PPS=pps, mode=name, kernel=kernel.name,
                                         grid=item[1], group=item[4]))
    result.update(model=arch, layer=i, context=16384, batch=16, budget="3.000", launches=launches)
    save()
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    attn._launch(calls)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
