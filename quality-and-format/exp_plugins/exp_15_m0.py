"""Full-stack roofline, FP64 alignment and read-kernel metadata."""
import math
import statistics

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention

from exp_15_kernels import Layer, _pack_page, fake_page, read, workspace

DENSE = "BF16_Dense"
SDPA = "PyTorch_SDPA"
PPS = (1, 2, 4, 8)
UNC = ("Unconstrained_HoistedLUT", "Unconstrained_Split", "Unconstrained_FusedLUT")
SPA = ("Shared_PA_HoistedLUT", "Shared_PA_2bucket", "Shared_PA_FusedLUT")
UNIFORM = {"Uniform_4g128": 4, "Uniform_2g128": 2}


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


def _alignment(g, options):
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = _normal((1, 8, g, 128), rng)
    src = _normal((1, 33, 2, 8, 128, 128), rng)
    ws, active = workspace(1, 8, g, 33), _ints([128])
    cases = [(UNC, sorted([(2, 2), (2, 4), (4, 2), (4, 4)]*2)),
             (SPA, sorted([(2, 2), (4, 4)]*4)), ((DENSE,), None)]
    cases.extend(((mode,), [(w, w)]*8) for mode, w in UNIFORM.items())
    errors = {}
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
                for mode in modes:
                    for pps in PPS:
                        out = read(q, layer, ids, active, ws, mode, pps, **options)
                        err = (out[0].double() - exact).abs().max().item()
                        key = f"{pages}/{length}/{mode}/{pps}"
                        if not math.isfinite(err) or err > 5e-3:
                            raise RuntimeError(f"KILL: M0 g={g} {key} max_abs_err={err}")
                        errors[key] = err
    return errors


def _profile(bundle, result, options):
    lut = bundle["allocation"]["llama"]["3.000"]
    rng = torch.Generator(device="cuda").manual_seed(42)
    q, src = _normal((4, 8, 4, 128), rng), _normal((4, 32, 2, 8, 128, 128), rng)
    ws, active = workspace(4, 8, 4, 32), _ints([128])
    profile, orders = {}, {}
    for modes, name in ((UNC, "NLGN_Unverified"), (SPA, "Shared_PA"), ((DENSE,), None)):
        if name:
            order = lut[name+"_physical_to_logical"][17]
            pairs = [tuple(4 if lut[name][(34+a)*8+i] == 3 else 2 for a in range(2)) for i in order]
            orders[name] = dict(physical_to_logical=order, pairs=pairs)
            layer, ids = _packed(src, pairs)
        else:
            layer, ids = src, _ints(list(range(128))).view(4, 32)
        for mode in modes:
            profile[mode] = {}
            for pps in PPS:
                rows = []
                read(q, layer, ids, active, ws, mode, pps, metadata=rows, **options)
                profile[mode][str(pps)] = rows
    result.update(compile_profile=profile, profile_layer=dict(model="llama", layer_index=17,
                  context=4096, batch=4, layouts=orders))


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


def _roof(spec, length, warps, peak):
    nlayer, _, h = spec["shape"]
    g, b, p = spec["GQA"], 4, length // 128
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = _normal((b, h, g, 128), rng)
    ws, active = workspace(b, h, g, p), _ints([128])
    did = _ints(list(range(b*p))).view(b, p)
    dense = [_normal((b, p, 2, h, 128, 128), rng) for _ in range(nlayer)]
    nbytes = nlayer*b*p*65536*h
    stream = torch.cuda.Stream()
    jobs, layers = [], {}

    def add(row, call):
        jobs.append((row, _capture(call, stream), []))

    def stack(mode, pps, stages=1, nw=4):
        for layer, ids in layers[mode]:
            read(q, layer, ids, active, ws, mode, pps, num_stages=stages, num_warps=nw)

    layers[DENSE] = [(kv, did) for kv in dense]
    for nw in warps:
        for stages in (1, 2):
            for pps in PPS:
                add(dict(kernel=DENSE, pps=pps, num_stages=stages, num_warps=nw,
                         kv_bytes_read_per_step=nbytes), lambda: stack(DENSE, pps, stages, nw))

    if warps == (4,):
        for mode, w in UNIFORM.items():
            layers[mode] = [_packed(kv, [(w, w)]*h) for kv in dense]
            payload = nlayer*b*h*(3*65536 + (p-3)*2*(2048*w + 512))
            for pps in PPS:
                add(dict(kernel=mode, pps=pps, kv_bytes_read_per_step=payload),
                    lambda: stack(mode, pps))
        # Layout conversion is outside the timed SDPA graph. No KV head expansion.
        native = [kv.permute(2, 0, 3, 1, 4, 5).contiguous().view(2, b, h, length, 128).unbind()
                  for kv in dense]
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
            add(dict(kernel=SDPA, backend=backend, enable_gqa=True, kv_bytes_read_per_step=nbytes),
                native_stack)

    evict = torch.empty(128*2**20, device="cuda", dtype=torch.uint8)
    for _, graph, _ in jobs:
        graph.replay()
    for i in range(15):
        for row, graph, samples in jobs[i:] + jobs[:i]:
            start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            evict.zero_()
            start.record()
            graph.replay()
            end.record()
            samples.append((start, end))
    torch.cuda.synchronize()
    for row, _, samples in jobs:
        times = [a.elapsed_time(z) for a, z in samples]
        ms = statistics.median(times)
        bw = row["kv_bytes_read_per_step"] / (1e6*ms)
        row.update(samples_ms=times, median_ms=ms, effective_GB_s=bw, peak_pct=100*bw/peak)
    return [row for row, _, _ in jobs]


def _select(result):
    roof = result["roofline"]
    candidates = {}
    for cell in roof.values():
        rows = cell["scan"]
        best = {}
        for i, row in enumerate(rows):
            key = (row["num_stages"], row["num_warps"]) if row["kernel"] == DENSE else row["kernel"]
            if key not in best or row["median_ms"] < rows[best[key]]["median_ms"]:
                best[key] = i
        cell["selected_scan_indices"] = {k: best[k] for k in (SDPA, *UNIFORM)}
        for key, idx in best.items():
            if isinstance(key, tuple):
                ratio = rows[idx]["median_ms"]/rows[best[SDPA]]["median_ms"]
                candidates.setdefault(key, []).append((cell, idx, ratio))

    def score(key):
        ratios = [r for _, _, r in candidates[key]]
        return max(ratios) > 1.15, statistics.geometric_mean(ratios)

    key = min((k for k, entries in candidates.items() if len(entries) == len(roof)), key=score)
    for cell, idx, ratio in candidates[key]:
        cell["selected_scan_indices"][DENSE] = idx
        cell["dense_to_sdpa_latency_ratio"] = ratio
        cell["dense_minus_sdpa_pct"] = 100*(ratio-1)
    result.update(dense_num_stages=key[0], dense_num_warps=key[1], sdpa_pivot_required=score(key)[0])


@torch.inference_mode()
def run(bundle, result, save, peak_gbs=1008):
    roof = result.setdefault("roofline", {})
    for warps in ((4,), (2, 8)):
        for name, length in (("qwen", 16384), ("llama", 4096)):
            cell = roof.setdefault(name, dict(context=length, batch=4, active_len=128, scan=[]))
            if not any(row.get("num_warps") == warps[0] for row in cell["scan"]):
                cell["scan"].extend(_roof(bundle["models"][name], length, warps, peak_gbs))
                torch.cuda.empty_cache()
                save()
        _select(result)
        if not result["sdpa_pivot_required"]:
            break
    options = dict(num_stages=result["dense_num_stages"], num_warps=result["dense_num_warps"])
    errors = result.setdefault("alignment", {})
    result["alignment_key"] = "g -> pages/active_len/kernel/pps"
    for g in (4, 5):
        if str(g) not in errors:
            errors[str(g)] = _alignment(g, options)
            save()
    result["max_abs_err"] = max(max(e.values()) for e in errors.values())
    if "compile_profile" not in result:
        _profile(bundle, result, options)
    torch.cuda.empty_cache()
    save()
    return result
