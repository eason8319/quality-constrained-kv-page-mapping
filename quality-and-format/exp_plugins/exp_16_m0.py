"""EXP-16A FP64 and seal gates, matched KV replay and dispatch profiling."""
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

import torch
import triton
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from exp_16_kernels import Layer, _pack_page, fake_page, unpack_page, read, workspace, _merge

DENSE = "BF16_Dense"
SDPA = "PyTorch_SDPA"
PPS = (1, 2, 4, 8)
UNC = ("Unconstrained_Cartesian_Hoisted", "Unconstrained_Factored_Hoisted",
       "Unconstrained_Split", "Unconstrained_FusedLUT")
SPA = ("Shared_PA_Cartesian_Hoisted", "Shared_PA_Factored_Hoisted",
       "Shared_PA_2bucket", "Shared_PA_FusedLUT")
UNIFORM = {"Uniform_4g128": 4, "Uniform_2g128": 2}
U, S = "U@3.000", "S@3.000"
OPTIONS = dict(num_stages=2, num_warps=4)
POLICIES = ("hot", "clear_l2")


def _paths(modes):
    for mode in modes:
        yield mode, (mode in SPA) if mode in (*UNC, *SPA) else None
        if mode in SPA[:2]:
            yield mode, False


def _name(mode, paired):
    return mode + ("_generic" if mode in SPA and not paired else "")


def _method(mode):
    return U if mode in UNC else S if mode in SPA else mode


def _ints(x):
    return torch.tensor(x, dtype=torch.int32, device="cuda")


def _normal(shape, rng):
    return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=rng)


def _packed(src, pairs):
    b, p, _, h = src.shape[:4]
    ctrl = p - 3  # sink, W=1 recent, and active are BF16 until sealing
    layer = Layer(pairs, b, ctrl)
    layer.dense[:b].copy_(src[:, 0])
    layer.dense[b:2*b].copy_(src[:, -2])
    layer.dense[2*b:].copy_(src[:, -1])
    slots = _ints([i*p+j for i in range(b) for j in range(1, p-2)])
    _pack_page[(8, 2*h, b*ctrl)](src, slots, layer.desc, layer.code, layer.meta, h, num_warps=4)
    ids = _ints([[-1-i, *range(i*ctrl, (i+1)*ctrl), -1-b-i, -1-2*b-i] for i in range(b)])
    return layer, ids


def _alignment(g, errors):
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = _normal((1, 8, g, 128), rng)
    src = _normal((1, 33, 2, 8, 128, 128), rng)
    ws, active = workspace(1, 8, g, 33), _ints([128])
    cases = [(UNC, sorted([(2, 2), (2, 4), (4, 2), (4, 4)]*2)),
             (SPA, sorted([(2, 2), (4, 4)]*4)), ((DENSE,), None)]
    cases.extend(((mode,), [(w, w)]*8) for mode, w in UNIFORM.items())
    for modes, pairs in cases:
        for pages in (31, 32, 33):
            ref = src[0, :pages].clone()
            if pairs:
                layer, ids = _packed(src[:, :pages], pairs)
                for h, pair in enumerate(pairs):
                    for axis, w in enumerate(pair):
                        x = ref[1:-2, axis, h]
                        x.copy_(fake_page(x, w, axis))
            else:
                layer, ids = ref, _ints([list(range(pages))])
            for length in (64, 128):
                active.fill_(length)
                tokens = 128*(pages-1) + length
                k, v = ref.permute(1, 2, 0, 3, 4).flatten(2, 3)[:, :, :tokens].double()
                score = q[0].double() @ k.transpose(1, 2) / math.sqrt(128)
                exact = score.softmax(-1) @ v
                for mode, paired in _paths(modes):
                    for pps in PPS:
                        out = read(q, layer, ids, active, ws, mode, pps, paired=paired, **OPTIONS)
                        err = (out[0].double() - exact).abs().max().item()
                        key = f"{pages}/{length}/{_name(mode, paired)}/{pps}"
                        errors[key] = err if math.isfinite(err) else str(err)
                        if not math.isfinite(err) or err > 5e-3:
                            raise RuntimeError(f"KILL: M0 g={g} {key} max_abs_err={err}")


def _seals(result):
    rng = torch.Generator(device="cuda").manual_seed(42)
    h, b, ctrl = 8, 2, 1
    layer = Layer(sorted([(2, 2), (2, 4), (4, 2), (4, 4)]*2), b, ctrl)
    layer.dense.copy_(_normal(layer.dense.shape, rng))
    result.update(pack_max_abs_err=0., seal_count=0)
    for seg, (desc, meta) in enumerate(layer.dest):
        src = (1+seg)*b
        _pack_page[(8, 2*h, b)](layer.dense, _ints(list(range(src, src+b))),
                                  desc, layer.code, meta, h, num_warps=4)
        result["seal_count"] += 1
        for ph, row in enumerate(layer.host_desc):
            for axis in (0, 1):
                w = row[1+axis]
                offset, stride = row[3+2*axis:5+2*axis]
                code = layer.code.as_strided((b, 2048*w), (stride, 1), offset+(ctrl+seg)*b*stride)
                ref = fake_page(layer.dense[src:src+b, axis, ph], w, axis)
                decoded = unpack_page(code, meta[:, axis, ph], w, axis)
                err = (decoded.float()-ref.float()).abs().max().item()
                if err != 0.:
                    result["pack_max_abs_err"] = err if math.isfinite(err) else str(err)
                    raise RuntimeError(f"KILL: seal={seg} ph={ph} axis={axis} err={err}")
    if result["seal_count"] != 2:
        raise RuntimeError("KILL: expected two real seals")


@torch.inference_mode()
def gates(result, save):
    errors = result["alignment"] = {}
    try:
        for g in (4, 5):
            _alignment(g, errors.setdefault(str(g), {}))
        result["max_abs_err"] = max(max(e.values()) for e in errors.values())
        _seals(result)
    finally:
        save()
    torch.cuda.empty_cache()


def _capture(call, stream):
    call()
    stream.wait_stream(torch.cuda.current_stream())
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        graph.capture_begin()
        call()
        graph.capture_end()
    torch.cuda.current_stream().wait_stream(stream)
    return graph


def _sass_counts(disasm):
    # cuobjdump: /*address*/ @predicate OPCODE.modifiers args; /*binary*/
    pattern = r"/\*([0-9a-fA-F]+)\*/\s*(@\S+\s+)?([A-Z][\w.]*)([^;\r\n]*);"
    code = [(int(pc, 16), bool(pred), op.split(".")[0], args)
            for pc, pred, op, args in re.findall(pattern, disasm)]
    if not code:
        raise RuntimeError("cuobjdump returned no SASS instructions")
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
    counts["LDG"] = dict(Counter(op for _, _, op, _ in re.findall(pattern, disasm)
                                  if op.split(".")[0] == "LDG"))
    for op in ("LDL", "STL"):
        pcs = {pc for pc, _, name, _ in code if name == op}
        counts[op] = len(pcs)
        counts["loop_"+op] = len(loop & pcs)
    return counts


def _tool(name):
    return shutil.which(name) or str(Path(triton.__file__).parent / "backends/nvidia/bin" / name)


def _sass(kernel):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"kernel.cubin"
        path.write_bytes(kernel.asm["cubin"])
        counts = _sass_counts(subprocess.check_output([_tool("cuobjdump"), "--dump-sass", path], text=True))
        if kernel.name not in ("_merge", "_dense_split"):
            # A whole-kernel LDG.E.128 count alone includes BF16 reads. Attribute
            # sealed code loads separately through the cubin's source-line table.
            src = Path(__file__).with_name("exp_16_kernels.py").read_text().splitlines()
            line = next(i for i, s in enumerate(src, 1) if "word = tl.load(" in s)
            labeled = subprocess.check_output([_tool("nvdisasm"), "-g", path], text=True)
            loads, at_code = Counter(), False
            for s in labeled.splitlines():
                if re.search(r"\bFile\b.*\bline\b", s):
                    at_code = bool(re.search(rf"exp_16_kernels\.py.*\bline\s+{line}\b", s))
                op = re.search(r"\bLDG(?:\.[\w]+)*\b", s)
                if at_code and op:
                    loads[op[0]] += 1
            counts.update(sealed_code_line=line, sealed_code_LDG=dict(loads))
    return counts


def _layout(lut, method, i, h):
    table = "NLGN_Unverified" if method == U else "Shared_PA"
    order = lut[table+"_physical_to_logical"][i]
    pairs = [tuple(4 if lut[table][(2*i+a)*h+j] == 3 else 2 for a in (0, 1)) for j in order]
    return dict(physical_to_logical=order, pairs=pairs)


def _layers(src, q, lut, i):
    b, p, _, h = src.shape[:4]
    layers = {DENSE: (q, src, _ints(list(range(b*p))).view(b, p))}
    for method, w in UNIFORM.items():
        layers[method] = q, *_packed(src, [(w, w)]*h)
    for method in (U, S):
        layout = _layout(lut, method, i, h)
        order = _ints(layout["physical_to_logical"])
        layers[method] = q.index_select(1, order), *_packed(src.index_select(3, order), layout["pairs"])
    return layers


def _representative(bundle):
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = _normal((4, 8, 4, 128), rng)
    src = _normal((4, 32, 2, 8, 128, 128), rng)
    lut = bundle["allocation"]["llama"]["3.000"]
    return _layers(src, q, lut, 17), _ints([128]), workspace(4, 8, 4, 32)


def _profile(bundle, result, ablation):
    layers, active, ws = _representative(bundle)
    lut = bundle["allocation"]["llama"]["3.000"]
    ablation["profile_layer"] = dict(model="llama", layer_index=17, context=4096, batch=4,
                                      layouts={m: _layout(lut, m, 17, 8) for m in (U, S)})
    profile, sass, compiled = {}, {}, {}
    for mode, paired in _paths((*UNC, *SPA, *UNIFORM, DENSE)):
        path = _name(mode, paired)
        profile[path] = {}
        for pps in PPS:
            rows, binaries = [], []
            read(*layers[_method(mode)], active, ws, mode, pps, metadata=rows, binaries=binaries,
                 paired=paired, **OPTIONS)
            for j, (row, binary) in enumerate(zip(rows, binaries, strict=True)):
                if binary not in compiled:
                    key = compiled[binary] = f"{path}/{pps}/{j}"
                    sass[key] = _sass(binary)
                row["sass_key"] = compiled[binary]
            profile[path][str(pps)] = rows
    result.update(sass=sass, sass_scope="cuobjdump counts, reachable direct-branch cycles for loop counts, "
                  "nvdisasm -g source attribution for sealed code LDG")
    ablation["compile_profile"] = profile


NCU = ("l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
       "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct",
       "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", "dram__bytes_read.sum",
       "dram__bytes_write.sum", "gpu__time_duration.sum")


def _ncu_jobs():
    for mode, paired in _paths((*UNC[:2], *SPA[:2], *UNIFORM, DENSE)):
        for pps in ((1, 4) if mode in UNC[:2] else (4,)):
            yield mode, paired, pps


@torch.inference_mode()
def _ncu_worker(bundle_path):
    with open(bundle_path) as f:
        layers, active, ws = _representative(json.load(f))
    evict = torch.empty(128*2**20, device="cuda", dtype=torch.uint8)

    def launch(mode, paired, pps):
        read(*layers[_method(mode)], active, ws, mode, pps, paired=paired, **OPTIONS)

    for job in _ncu_jobs():
        launch(*job)
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    for job in _ncu_jobs():
        evict.zero_()
        launch(*job)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()


def _ncu(bundle_path, profile):
    # Application replay repeats the explicit 128 MiB flush before the read
    # while retaining its PART/LSE writes for the subsequent merge.
    args = ["ncu", "--profile-from-start", "off", "--clock-control", "none", "--cache-control", "none",
            "--replay-mode", "application", "--kernel-name", "regex:_(cartesian|factored|split|dense_split|merge)",
            "--csv", "--page", "raw", "--print-units", "base", "--metrics", ",".join(NCU),
            sys.executable, "-B", __file__, str(bundle_path)]
    proc = subprocess.run(args, text=True, capture_output=True)
    raw = proc.stdout+"\n"+proc.stderr
    if "ERR_NVGPUCTRPERM" in raw:
        return dict(available=False, reason="ERR_NVGPUCTRPERM")
    if proc.returncode:
        raise RuntimeError("ncu failed: "+raw[-1500:])
    data = list(csv.reader(s for s in raw.splitlines() if s.startswith('"')))
    header = next(r for r in data if "Kernel Name" in r and NCU[0] in r)
    units = dict(zip(header, data[data.index(header)+1]))
    rows = [dict(zip(header, r)) for r in data if r and r[0].isdigit()]
    launches = [dict(mode=mode, paired=paired, pps=pps, kernel=row["kernel"])
                for mode, paired, pps in _ncu_jobs() for row in profile[_name(mode, paired)][str(pps)]]
    for item, row in zip(launches, rows, strict=True):
        if item["kernel"] not in row["Kernel Name"]:
            raise ValueError("ncu kernel order disagrees with measured launch order")
        values = {k: float(row[k].replace(",", "")) for k in NCU}
        item.update(metrics=values, local_load_bytes=32*values[NCU[0]],
                    local_store_bytes=32*values[NCU[1]], global_load_sector_bytes=32*values[NCU[3]])
    return dict(available=True, cache_control="none", clock_control="none", replay_mode="application",
                evict_before_read_bytes=128*2**20, units={k: units[k] for k in NCU}, launches=launches)


def _time(jobs, evict, monitor):
    # Warm every graph in forward and reverse order. The second half of
    # each scan mirrors the entire first half, including the cache order.
    for _, graph in jobs+jobs[::-1]:
        graph.replay()
    torch.cuda.synchronize()
    a, z = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(16):
        offset = (min(i, 15-i)*len(jobs))//8
        order = jobs[offset:]+jobs[:offset]
        for row, graph in order if i < 8 else order[::-1]:
            for policy in POLICIES if i < 8 else POLICIES[::-1]:
                if policy == "clear_l2":
                    evict.zero_()
                else:
                    graph.replay()
                a.record()
                graph.replay()
                z.record()
                z.synchronize()
                data = row.setdefault(policy, dict(samples_ms=[], end_sm_MHz=[]))
                data["samples_ms"].append(a.elapsed_time(z))
                if monitor:
                    data["end_sm_MHz"].append(monitor.sample()[0])


def _slice(spec, lut, p, b, start, stop, rng, q, monitor, include_generic):
    h, g = spec["shape"][2], spec["GQA"]
    ws, active = workspace(b, h, g, p), _ints([128])
    stack, native = [], []
    payload = Counter()
    for i in range(start, stop):
        src = _normal((b, p, 2, h, 128, 128), rng)
        layers = _layers(src, q, lut, i)
        stack.append(layers)
        native.append(src.permute(2, 0, 3, 1, 4, 5).contiguous().view(2, b, h, p*128, 128).unbind())
        payload[DENSE] += b*p*h*65536
        payload[SDPA] += b*p*h*65536
        for method, (_, layer, _) in layers.items():
            if method != DENSE:
                payload[method] += b*(3*h*65536 + (p-3)*(sum(layer.strides.values()) + 2*h*512))
    stream, jobs = torch.cuda.Stream(), []

    def add(row, call):
        jobs.append((row, _capture(call, stream)))

    def paged(mode, paired, pps):
        for layer in stack:
            read(*layer[_method(mode)], active, ws, mode, pps, paired=paired, **OPTIONS)

    for mode, paired in _paths((*UNIFORM, *UNC, *SPA, DENSE)):
        if mode in SPA and not paired and not include_generic:
            continue
        method = _method(mode)
        for pps in PPS:
            add(dict(method=method, kernel=mode, paired=paired, pps=pps,
                     kv_bytes_read_per_step=payload[method]), lambda: paged(mode, paired, pps))
    query = q.view(b, h*g, 1, 128)

    def sdpa(kv):
        return scaled_dot_product_attention(query, *kv, enable_gqa=True)

    def native_stack():
        for kv in native:
            sdpa(kv)

    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.CUDNN_ATTENTION]):
        sdpa(native[0])
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            sdpa(native[0])
        backend = next(e.key for e in prof.key_averages() if e.key.startswith("aten::_scaled_dot_product_")
                       and ("flash_attention" in e.key or "cudnn_attention" in e.key))
        add(dict(method=SDPA, kernel=SDPA, pps=None, paired=None, backend=backend,
                 kv_bytes_read_per_step=payload[SDPA]), native_stack)
    evict = torch.empty(128*2**20, device="cuda", dtype=torch.uint8)
    _time(jobs, evict, monitor)
    scan = [row for row, _ in jobs]
    jobs.clear()

    # Independent shape-only measurement. This cannot be subtracted from
    # the paired read+merge graph because its PART/LSE cache state differs.
    if start == 0:
        for pps in PPS:
            n = p//pps
            add(dict(pps=pps), lambda: _merge[(b*h, g)](*ws, g, n, triton.next_power_of_2(n), num_warps=4))
        _time(jobs, evict, monitor)
    return scan, [row for row, _ in jobs]


def _contrasts(scan, policy):
    paths = {}
    for j, row in enumerate(scan):
        if row["method"] in (U, S):
            name = _name(row["kernel"], row["paired"])
            paths.setdefault(name, {})[str(row["pps"])] = j

    def ms(i):
        return scan[i][policy]["median_ms"]

    for choices in paths.values():
        choices["tuned"] = min(choices.values(), key=ms)

    def difference(left, right):
        return {k: dict(left_index=i, right_index=paths[right][k],
                        left_minus_right_ms=ms(i)-ms(paths[right][k]),
                        left_over_right=ms(i)/ms(paths[right][k])) for k, i in paths[left].items()}

    return dict(scan_indices=paths,
                a_cartesian_vs_factored=difference(UNC[0], UNC[1]),
                b_generic_vs_paired={name: difference(_name(name, False), name) for name in SPA[:2]})


def _roof(bundle, model, length, batch, peak_gbs, monitor, include_generic):
    spec = bundle["models"][model]
    nlayer, _, h = spec["shape"]
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = _normal((batch, h, spec["GQA"], 128), rng)
    lut = bundle["allocation"][model]["3.000"]
    # Retain identical logical KV for all graphs. Paged and contiguous BF16
    # and four packed layouts together require about 3x the BF16 cache.
    budget = torch.cuda.get_device_properties(0).total_memory * 0.70
    count = math.ceil(3.25*nlayer*batch*h*length*512 / budget)
    ranges = [(i*nlayer//count, (i+1)*nlayer//count) for i in range(count)]
    stacks, merge = [], None
    for start, stop in ranges:
        rows, auxiliary = _slice(spec, lut, length//128, batch, start, stop, rng, q,
                                 monitor, include_generic)
        stacks.append(rows)
        if auxiliary:
            merge = auxiliary
        torch.cuda.empty_cache()
    scan = []
    for slices in zip(*stacks, strict=True):
        row = dict(slices[0])
        payload = row["kv_bytes_read_per_step"] = sum(r["kv_bytes_read_per_step"] for r in slices)
        for policy in POLICIES:
            times = [sum(t) for t in zip(*(r[policy]["samples_ms"] for r in slices), strict=True)]
            ms = statistics.median(times)
            bw = payload/(1e6*ms)
            data = row[policy] = dict(samples_ms=times, median_ms=ms, effective_GB_s=bw, peak_pct=100*bw/peak_gbs)
            if len(slices) > 1:
                data["slices"] = [r[policy] for r in slices]
            else:
                data["end_sm_MHz"] = slices[0][policy]["end_sm_MHz"]
        scan.append(row)
    best, rankings = {}, {}
    for policy in POLICIES:
        chosen = best[policy] = {}
        for j, r in enumerate(scan):
            method = r["method"]
            if method == S and not r["paired"]:
                continue
            if method not in chosen or r[policy]["median_ms"] < scan[chosen[method]][policy]["median_ms"]:
                chosen[method] = j
        rankings[policy] = sorted(chosen, key=lambda k: scan[chosen[k]][policy]["median_ms"])
    return dict(context=length, batch=batch, active_len=128, layer_ranges_half_open=ranges,
                scan=scan, selected_scan_indices=best, latency_ascending=rankings,
                independent_single_layer_merge=merge)


@torch.inference_mode()
def run(bundle, result, ablation, save, peak_gbs, bundle_path, monitor=None):
    result.update(dense_num_stages=OPTIONS["num_stages"], dense_num_warps=OPTIONS["num_warps"],
                  timing_scope="Same seed-42 logical KV across methods. One Q per physical head group. "
                  "Paged read+merge, native SDPA on equivalent contiguous BF16 KV with built-in reduction "
                  "(PPS inapplicable). Multi-slice totals sum matched sample indices. "
                  "16 mirrored rotations. Hot primes with identical graph; clear_l2 writes 128 MiB before each slice. "
                  "Bytes count logical KV including protected pages and metadata, excluding workspace and unused capacity.")
    if "compile_profile" not in ablation:
        _profile(bundle, result, ablation)
        torch.cuda.empty_cache()
        save()
    roof = result.setdefault("roofline", {})
    comparisons = ablation.setdefault("cells", {})
    for i, (model, length, batch) in enumerate((("llama", 4096, 4), ("qwen", 16384, 4),
                                                ("qwen", 16384, 16), ("llama", 16384, 4))):
        key = f"{model}/{length}/{batch}"
        if key not in roof:
            row = _roof(bundle, model, length, batch, peak_gbs, monitor, i < 3)
            roof[key] = row
            if i < 3:
                comparisons[key] = dict(roofline_scan=key, **{p: _contrasts(row["scan"], p) for p in POLICIES})
            torch.cuda.empty_cache()
            save()
    if "ncu" not in ablation:
        ablation["ncu"] = _ncu(bundle_path, ablation["compile_profile"])
        save()


if __name__ == "__main__":
    _ncu_worker(sys.argv[1])

