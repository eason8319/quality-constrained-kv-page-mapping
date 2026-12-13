"""EXP-13 M3, physical-order KV append, page close and resident decode."""
import importlib
import random
import statistics

import torch
import triton
import triton.language as tl

import exp_11_triton as base
import exp_12_part_a as a3
import exp_12_part_a_triton as read


@triton.jit
def _append(K, V, DEST, LAST, H: tl.constexpr):
    bh = tl.program_id(0)
    d = tl.arange(0, 128)
    p = tl.load(LAST + bh // H)
    offset = ((p * 2 * H + bh % H) * 128 + 127) * 128 + d
    tl.store(DEST + offset, tl.load(K + bh * 128 + d))
    tl.store(DEST + offset + H * 16384, tl.load(V + bh * 128 + d))


@triton.jit
def _emit(code, dest, t, d0, T: tl.constexpr, D: tl.constexpr, BITS: tl.constexpr):
    N: tl.constexpr = 8 // BITS
    words = tl.reshape(code, (T, D // N, N))
    packed = tl.sum(words << (tl.arange(0, N)[None, None, :] * BITS), 2)
    byte = d0 // N + tl.arange(0, D // N)
    tl.store(dest + t[:, None] * (128 // N) + byte[None, :], packed.to(tl.uint8))


@triton.jit
def _quant(src, dest, meta, bits, KEY: tl.constexpr):
    # K reduces over 128 tokens, V over 128 channels. Both emit token-major bytes.
    T: tl.constexpr = 128 if KEY else 16
    D: tl.constexpr = 16 if KEY else 128
    AXIS: tl.constexpr = 0 if KEY else 1
    tile = tl.program_id(0) * 16
    t = tl.arange(0, T) + (0 if KEY else tile)
    d0 = tile if KEY else 0
    d = d0 + tl.arange(0, D)
    x = tl.load(src + t[:, None] * 128 + d[None, :]).to(tl.float32)
    lo = tl.min(x, AXIS)
    hi = tl.max(x, AXIS)
    upper = tl.where(bits == 4, 15, 3)
    inv = tl.where(bits == 4, 1.0 / 15.0, 1.0 / 3.0)
    scale = tl.maximum((hi - lo) * inv, 1.0e-8).to(tl.bfloat16)
    idx = tile + tl.arange(0, 16)
    tl.store(meta + idx * 2, scale)
    tl.store(meta + idx * 2 + 1, lo.to(tl.bfloat16))
    if KEY:
        residual = x - lo[None, :]
        denom = scale.to(tl.float32)[None, :]
    else:
        residual = x - lo[:, None]
        denom = scale.to(tl.float32)[:, None]
    # Match PyTorch float32 division followed by ties-to-even code assignment.
    codes = tl.inline_asm_elementwise(
        "{ .reg .f32 x; div.rn.f32 x, $1, $2; cvt.rni.s32.f32 $0, x; }",
        constraints="=r,f,f", dtype=tl.int32, is_pure=True, pack=1,
        args=[residual, tl.broadcast_to(denom, (T, D))])
    codes = tl.minimum(tl.maximum(codes, 0), upper)
    if bits == 4:
        _emit(codes, dest, t, d0, T, D, 4)
    else:
        _emit(codes, dest, t, d0, T, D, 2)


@triton.jit
def _pack_page(DENSE, LAST, DESC, CODE, META, H: tl.constexpr):
    slot = tl.program_id(1)
    b = tl.program_id(2)
    axis = slot // H
    row = DESC + (slot % H) * 7
    bits = tl.load(row + 1 + axis)
    offset = tl.load(row + 3 + 2 * axis)
    stride = tl.load(row + 4 + 2 * axis)
    src = DENSE + (tl.load(LAST + b) * 2 * H + slot) * 16384
    code = CODE + offset + b * stride
    meta = META + (b * 2 * H + slot) * 256
    if axis == 0:
        _quant(src, code, meta, bits, True)
    else:
        _quant(src, code, meta, bits, False)


def _physical(spec, tables):
    row = tables["3.000"]
    perm = row["NLGN_Unverified_physical_to_logical"]
    bits = base._bits(torch.as_tensor(row["NLGN_Unverified"]).reshape(spec["shape"]))
    return perm, [[[axis[i] for i in order] for axis in layer]
                  for layer, order in zip(bits, perm, strict=True)]


def _roundtrip(layers, batch):
    from exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze import (
        _unpack_pages10, _fake_pages10,
    )
    peak = torch.zeros((), device="cuda")
    for layer in layers:
        for head, row in enumerate(layer.host_desc):
            for axis, name in enumerate(("channel", "token")):
                bits = row[1 + axis]
                offset, stride = row[3 + 2*axis:5 + 2*axis]
                packed = layer.code.as_strided((batch, 2048*bits), (stride, 1), offset)
                metadata = layer.meta[:, axis, head].contiguous().view(torch.uint8).flatten(1)
                source = layer.dense[1::2, axis, head]
                restored = _unpack_pages10(packed, metadata, bits, 128, name, "BF16_32b")
                ref = _fake_pages10(source, bits, 128, name, "BF16_32b")
                peak = torch.maximum(peak, (restored.float() - ref.float()).abs().max())
    return peak.item()


@torch.inference_mode()
def m3a(arch, spec, tables, result, save):
    _, bits = _physical(spec, tables)
    h = spec["shape"][-1]
    out = result.setdefault("write", {})
    evict = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    for batch in (1, 4, 16):
        key = str(batch)
        if key in out and out[key]["max_abs_err"] == 0.0:
            continue
        rng = random.Random(42)
        layers = [base._Layer(row, 3, batch, rng.randrange(2**32)) for row in bits]
        last = torch.arange(1, 2 * batch, 2, dtype=torch.int32, device="cuda")
        gen = torch.Generator(device="cuda").manual_seed(42)
        kv = torch.randn((len(layers), 2, batch, h, 128), dtype=torch.bfloat16,
                         device="cuda", generator=gen)
        def append():
            for i, page in enumerate(layers):
                _append[(batch*h,)](kv[i, 0], kv[i, 1], page.dense, last, h, num_warps=1)
        def pack():
            for page in layers:
                _pack_page[(8, 2*h, batch)](page.dense, last, page.desc, page.code,
                                            page.meta, h, num_warps=4)
        append_samples = base._measure(append, evict)
        pack_samples = base._measure(pack, evict)
        append_us, pack_us = map(statistics.median, (append_samples, pack_samples))
        error = _roundtrip(layers, batch)
        out[key] = dict(append_us=append_us, pack_page_us=pack_us,
                        write_amortized_us=append_us + pack_us/128, max_abs_err=error,
                        append_samples_us=append_samples, pack_page_samples_us=pack_samples)
        save()
        if error != 0.0:
            raise RuntimeError(f"KILL: {arch}/{batch} pack_page max_abs_err={error}")
        del layers, kv


def _resident(model, bits, length, batch, mode, evict):
    decoder = model.model
    heads = model.config.num_attention_heads
    h = model.config.num_key_value_heads
    g = heads // h
    pages = length // 128
    dense = mode == read.DENSE
    ws = base._workspace(h, g, length, batch)
    ids = read._dense_ids(ws) if dense else ws[1]
    last = (ids[:, -1] if dense else -1 - ids[:, -1]).contiguous()
    token = torch.zeros((batch, 1), device=model.device, dtype=torch.long)
    initial = decoder.embed_tokens(token)
    pos = torch.full_like(token, length-1)
    rope = importlib.import_module(type(decoder.layers[0].self_attn).__module__).apply_rotary_pos_emb

    # Count uncompressed sink + active pages and both code widths with 512B metadata.
    if dense:
        payload = len(bits) * batch * pages * 2 * h * 32768
    else:
        payload = sum(batch * (4*h*32768 + (pages-2)*sum(2048*b+512 for ax in row for b in ax))
                      for row in bits)
    torch.cuda.empty_cache()
    free, total = torch.cuda.mem_get_info()
    cap = int(23.5 * 2**30)
    # The baseline includes weights, CUDA context, graph inputs, workspace and evict.
    reserve = 128 * 2**20
    needed = total - free + payload + reserve
    accounting = dict(weight_bytes=sum(p.numel()*p.element_size() for p in model.parameters()),
                      cache_bytes=payload, device_total_bytes=total, free_before_cache_bytes=free,
                      capture_reserve_bytes=reserve, cap_bytes=cap, projected_bytes=needed,
                      device_shortfall_bytes=max(needed-total, 0),
                      cap_shortfall_bytes=max(needed-cap+1, 0))
    if needed > total or needed >= cap:
        accounting["status"] = "skipped_memory"
        return dict(residency=accounting, monolithic_e2e_us=None)
    rng = random.Random(42)
    layers = []
    for row in bits:
        seed = rng.randrange(2**32)
        layer = read._dense_layer(batch, pages, h, seed) if dense else base._Layer(row, pages, batch, seed)
        # Rows already follow pi_l; _Layer therefore emits identity query/output indices.
        groups = () if dense else base._schedule(layer, mode)
        layers.append((layer, groups))
    def step():
        x = initial
        cos, sin = decoder.rotary_emb(x, pos)
        for block, (cache, groups) in zip(decoder.layers, layers, strict=True):
            a = block.self_attn
            n = block.input_layernorm(x)
            q = a.q_proj(n).view(batch, 1, heads, 128)
            k = a.k_proj(n).view(batch, 1, h, 128)
            v = a.v_proj(n).view(batch, 1, h, 128)
            if hasattr(a, "q_norm"):
                q, k = a.q_norm(q), a.k_norm(k)
            q, k = rope(q.transpose(1, 2), k.transpose(1, 2), cos, sin)
            dest = cache if dense else cache.dense
            _append[(batch*h,)](k.contiguous(), v, dest, last, h, num_warps=1)
            inputs = (q.contiguous().view(batch, h, g, 128), *ws[1:])
            read._launch(read._launchers(mode, inputs, cache, groups, ids))
            x = x + a.o_proj(ws[4].view(batch, 1, heads*128))
            x = x + block.mlp(block.post_attention_layernorm(x))
        return model.lm_head(decoder.norm(x))
    samples = base._measure(step, evict)
    accounting["status"] = "resident_cuda_graph"
    accounting["device_used_after_timing_bytes"] = total - torch.cuda.mem_get_info()[0]
    return dict(residency=accounting, monolithic_e2e_us=statistics.median(samples),
                samples_us=samples, PPS=ws[-1])


@torch.inference_mode()
def m3b(arch, spec, tables, result, save, m1, model=None):
    perm, bits = _physical(spec, tables)
    if model is None:
        model = a3._load_model(spec)
        a3._offline(model, perm)
    if spec.get("remeasure_endpoints") and "nonattention" not in result:
        result["nonattention"] = a3.nonattention(model)
        save()
    cells = result.setdefault("monolithic", {})
    shapes = [(4096, 16), (16384, 1), (16384, 4)]
    if arch == "qwen":
        shapes.append((16384, 16))
    evict = torch.empty(128 * 2**20, dtype=torch.uint8, device="cuda")
    for length, batch in shapes:
        key = f"3.000/{length}/{batch}"
        rows = cells.setdefault(key, {})
        quant = m1["cells"][key]["fastest_dual_Unconstrained"]
        for mode in (quant, read.DENSE):
            if mode not in rows:
                rows[mode] = _resident(model, bits, length, batch, mode, evict)
                save()
