"""EXP-16 physical-head BF16_32b paged attention and streaming seals."""
import itertools

import torch
import triton
import triton.language as tl

BF = torch.bfloat16


def _ints(x):
    return torch.tensor(x, dtype=torch.int32, device="cuda")


class Layer:
    def __init__(self, pairs, batch, ctrl):
        self.h = h = len(pairs)
        self.pairs = pairs
        widths = [v for axis in zip(*pairs) for v in axis]
        self.strides = {w: widths.count(w)*2048*w for w in (2, 4)}
        self.bases = {2: 0, 4: self.strides[2]*batch*(ctrl+2)}
        offsets = self.bases.copy()
        slots = []
        for w in widths:
            slots.append((offsets[w], self.strides[w]))
            offsets[w] += 2048*w
        self.host_desc = [(i, *pair, *slots[i], *slots[h+i]) for i, pair in enumerate(pairs)]
        self.desc = _ints(self.host_desc)
        self.code = torch.empty(batch*(ctrl+2)*sum(self.strides.values()),
                                device="cuda", dtype=torch.uint8)
        self.meta = torch.empty((batch*(ctrl+2), 2, h, 128, 2), device="cuda", dtype=BF)
        self.dense = torch.zeros((3*batch, 2, h, 128, 128), device="cuda", dtype=BF)
        # Prefix rows are book-major. Each seal writes one contiguous batch of rows.
        self.dest = []
        for seg in range(2):
            start = batch*(ctrl+seg)
            desc = _ints([(i, k, v, ko+start*ks, ks, vo+start*vs, vs)
                          for i, k, v, ko, ks, vo, vs in self.host_desc])
            self.dest.append((desc, self.meta[start:start+batch]))

    def plane(self, width, index, ctrl):
        stride = self.strides[width]
        offset = self.bases[width] + index*ctrl*stride
        return self.code[offset:offset+ctrl*stride]


def fake_page(x, bits, axis):
    dim = -2 if axis == 0 else -1
    x = x.float()
    top = (1 << bits) - 1
    lo = x.amin(dim, keepdim=True)
    scale = ((x.amax(dim, keepdim=True) - lo) / top).clamp_min(1e-8).to(BF).float()
    return (((x - lo) / scale).round().clamp(0, top) * scale + lo).to(BF)


def unpack_page(code, meta, bits, axis):
    shifts = torch.arange(0, 8, bits, device=code.device, dtype=torch.uint8)
    values = (code[..., None] >> shifts) & ((1 << bits) - 1)
    values = values.reshape(-1, 128, 128).float()
    scale, lo = meta.float().unbind(-1)
    dim = -2 if axis == 0 else -1
    return (values * scale.unsqueeze(dim) + lo.unsqueeze(dim)).to(BF)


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
def _bf16_tile(KV, p, ph, t, d, valid, H: tl.constexpr):
    index = ((p * 2 * H + ph) * 128 + t[:, None]) * 128 + d[None, :]
    k = tl.load(KV + index, t[:, None] < valid, other=0.)
    v = tl.load(KV + index + H * 16384, t[:, None] < valid, other=0.)
    return k, v


@triton.jit
def _online(score, m, z):
    m2 = tl.maximum(m, tl.max(score, 1))
    keep = tl.exp2(m - m2)
    prob = tl.exp2(score - m2[:, None])
    return m2, z * keep + tl.sum(prob, 1), keep, prob.to(tl.bfloat16)


@triton.jit
def _dense_page(q, DENSE, p, ph, valid, m, z, acc, H: tl.constexpr):
    for tile in tl.static_range(2):
        t = tile * 64 + tl.arange(0, 64)
        k, v = _bf16_tile(DENSE, p, ph, t, tl.arange(0, 128), valid, H)
        score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
        score = tl.where(t[None, :] < valid, score, -float("inf"))
        m, z, keep, prob = _online(score, m, z)
        acc = acc * keep[:, None] + tl.dot(prob, v)
    return m, z, acc


@triton.jit
def _scale(dot, HISTORICAL: tl.constexpr):
    if HISTORICAL:
        return dot * 0.12751743082459868
    # A full page has no validity select. Preserve the historical FP32
    # rounding before subtracting the row maximum even without that select.
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", constraints="=f,f,f",
        args=[dot, tl.full((16, 64), 0.12751743082459868, tl.float32)],
        dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _scores(q, K, meta, kb, FIXED: tl.constexpr, HISTORICAL: tl.constexpr=False):
    t, d = tl.arange(0, 64), tl.arange(0, 128)
    k = _dequant(K, meta, t, d, kb, FIXED, True, 64)
    a = _scale(tl.dot(q, tl.trans(k)), HISTORICAL)
    k = _dequant(K, meta, t + 64, d, kb, FIXED, True, 64)
    b = _scale(tl.dot(q, tl.trans(k)), HISTORICAL)
    return a, b


@triton.jit
def _values(a, b, keep_a, keep_b, acc, V, meta, vb, FIXED: tl.constexpr):
    t, d = tl.arange(0, 64), tl.arange(0, 128)
    v = _dequant(V, meta, t, d, vb, FIXED, False, 64)
    acc = acc * keep_a[:, None] + tl.dot(a, v)
    v = _dequant(V, meta, t + 64, d, vb, FIXED, False, 64)
    return acc * keep_b[:, None] + tl.dot(b, v)


@triton.jit
def _page(q, CODE, META, DENSE, ids, i, pages, active, ph, ko, ks, vo, vs, kb, vb,
          m, z, acc, H: tl.constexpr, KB: tl.constexpr, VB: tl.constexpr):
    p = tl.load(ids + i)
    if KB == 16:
        valid = tl.where(i == pages - 1, active, 128)
        m, z, acc = _dense_page(q, DENSE, p, ph, valid, m, z, acc, H)
    else:
        if p < 0:
            valid = tl.where(i == pages - 1, active, 128)
            m, z, acc = _dense_page(q, DENSE, -1 - p, ph, valid, m, z, acc, H)
        else:
            # All nonnegative compressed page IDs contain exactly 128 tokens.
            K = CODE + tl.multiple_of(ko + p * ks, 16)
            V = CODE + tl.multiple_of(vo + p * vs, 16)
            km = META + (p * 2 * H + ph) * 256
            vm = km + H * 256
            # -1 dispatches once per plane, 0 at each byte decode, 2/4 are static.
            if KB < 0:
                if kb == 2:
                    a, b = _scores(q, K, km, kb, 2, KB == -2)
                else:
                    a, b = _scores(q, K, km, kb, 4, KB == -2)
            else:
                a, b = _scores(q, K, km, kb, KB)
            m, z, keep_a, prob_a = _online(a, m, z)
            m, z, keep_b, prob_b = _online(b, m, z)
            if VB == -1:
                if vb == 2:
                    acc = _values(prob_a, prob_b, keep_a, keep_b, acc, V, vm, vb, 2)
                else:
                    acc = _values(prob_a, prob_b, keep_a, keep_b, acc, V, vm, vb, 4)
            else:
                acc = _values(prob_a, prob_b, keep_a, keep_b, acc, V, vm, vb, VB)
    return m, z, acc


@triton.jit(do_not_specialize=["start", "pages", "stride"])
def _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, start,
           H: tl.constexpr, G: tl.constexpr, pages, stride, PPS: tl.constexpr,
           KB: tl.constexpr, VB: tl.constexpr, PAIRED: tl.constexpr):
    split, ph, batch = tl.program_id(0), start + tl.program_id(1), tl.program_id(2)
    if KB != 16:
        kbits = tl.load(DESC + ph * 7 + 1)
        if PAIRED:
            vbits = kbits
        else:
            vbits = tl.load(DESC + ph * 7 + 2)
        ko = tl.load(DESC + ph * 7 + 3)
        ks = tl.load(DESC + ph * 7 + 4)
        vo = tl.load(DESC + ph * 7 + 5)
        vs = tl.load(DESC + ph * 7 + 6)
    else:
        ko, ks, vo, vs, kbits, vbits = 0, 0, 0, 0, 16, 16
    d, g = tl.arange(0, 128), tl.arange(0, 16)
    bh = batch * H + ph
    q = tl.load(Q + (bh * G + g[:, None]) * 128 + d[None, :],
                mask=g[:, None] < G, other=0.0)
    active = tl.load(ACTIVE)
    m = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    ids = IDS + batch * stride
    if PPS == 1:
        m, z, acc = _page(q, CODE, META, DENSE, ids, split, pages, active, ph,
                          ko, ks, vo, vs, kbits, vbits, m, z, acc, H, KB, VB)
    else:
        for j in range(PPS):
            i = split * PPS + j
            if i < pages:
                m, z, acc = _page(q, CODE, META, DENSE, ids, i, pages, active, ph,
                                  ko, ks, vo, vs, kbits, vbits, m, z, acc, H, KB, VB)
    row = (bh * tl.num_programs(0) + split) * G + g
    tl.store(PART + row[:, None] * 128 + d[None, :], acc / z[:, None], mask=g[:, None] < G)
    tl.store(LSE + row, m + tl.log2(z), mask=g < G)


@triton.jit(do_not_specialize=["pages", "stride"])
def _cartesian(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE,
             H: tl.constexpr, G: tl.constexpr, pages, stride, PPS: tl.constexpr, PAIRED: tl.constexpr):
    ph = tl.program_id(1)
    kb = tl.load(DESC + ph * 7 + 1)
    if PAIRED:
        if kb == 2:
            _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 2, 2, True)
        else:
            _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 4, 4, True)
    else:
        vb = tl.load(DESC + ph * 7 + 2)
        if kb == 2:
            if vb == 2:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 2, 2, False)
            else:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 2, 4, False)
        else:
            if vb == 2:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 4, 2, False)
            else:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 4, 4, False)


@triton.jit(do_not_specialize=["pages", "stride"])
def _factored(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE,
              H: tl.constexpr, G: tl.constexpr, pages, stride, PPS: tl.constexpr, PAIRED: tl.constexpr):
    _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, -1, -1, PAIRED)


@triton.jit(do_not_specialize=["pages", "stride"])
def _dense_split(Q, KV, IDS, ACTIVE, PART, LSE, H: tl.constexpr, G: tl.constexpr,
                 pages, stride, PPS: tl.constexpr):
    _split(Q, None, None, KV, IDS, None, ACTIVE, PART, LSE, 0, H, G, pages, stride, PPS, 16, 16, True)


@triton.jit(do_not_specialize=["n"])
def _merge(PART, LSE, OUT, G: tl.constexpr, n, PAD: tl.constexpr):
    bh, g = tl.program_id(0), tl.program_id(1)
    s, d = tl.arange(0, PAD), tl.arange(0, 128)
    row = (bh * n + s) * G + g
    lse = tl.load(LSE + row, s < n, other=-float("inf"))
    weights = tl.exp2(lse - tl.max(lse, 0))
    values = tl.load(PART + row[:, None] * 128 + d[None, :], s[:, None] < n, other=0.)
    output = tl.sum(values * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(OUT + (bh * G + g) * 128 + d, output)


def workspace(b, h, g, max_pages):
    shape = (b, h, max_pages, g)
    return (torch.empty((*shape, 128), device="cuda", dtype=torch.float32),
            torch.empty(shape, device="cuda", dtype=torch.float32),
            torch.empty((b, h, g, 128), device="cuda", dtype=torch.bfloat16))


def _schedule(layer, mode):
    if mode.startswith("Uniform"):
        return [(0, layer.h, *layer.pairs[0])]
    if mode.endswith("FusedLUT"):
        return [(0, layer.h, 0, 0)]
    if not mode.endswith(("Split", "2bucket")):
        raise ValueError(mode)
    groups = []
    start = 0
    for pair, values in itertools.groupby(layer.pairs):
        size = sum(1 for _ in values)
        groups.append((start, size, *pair))
        start += size
    return groups


def _record(metadata, binaries, name, compiled, **extra):
    if metadata is not None:
        metadata.append(dict(kernel=name, n_regs=compiled.n_regs, n_spills=compiled.n_spills,
                             shared_bytes=compiled.metadata.shared, **extra))
    if binaries is not None:
        binaries.append(compiled)


def read(q, layer, ids, active_len, ws, mode, pps, num_stages=1, num_warps=4,
         metadata=None, paired=None, binaries=None):
    part, lse, out = ws
    b, h, g, _ = q.shape
    pages = ids.shape[1]
    n = triton.cdiv(pages, pps)
    params = (h, g, pages, ids.stride(0), pps)
    profile = metadata is not None or binaries is not None
    if mode == "BF16_Dense":
        k = _dense_split[(n, h, b)](q, layer, ids, active_len, part, lse, *params,
                                    num_warps=num_warps, num_stages=num_stages)
        if profile:
            _record(metadata, binaries, "_dense_split", k)
    else:
        args = (q, layer.code, layer.meta, layer.dense, ids, layer.desc, active_len, part, lse)
        if paired is None:
            paired = mode.startswith("Shared")
        if mode.endswith("EXP15_PPS1"):
            # Book 0 only, to isolate EXP-15's fused scale/subtract at PPS=1.
            assert pps == 1
            _split[(n,h,b)](*args, 0, *params, -2, -1, paired, num_warps=4)
        elif mode.endswith(("Cartesian_Hoisted", "Factored_Hoisted")):
            kernel = _cartesian if mode.endswith("Cartesian_Hoisted") else _factored
            k = kernel[(n, h, b)](*args, *params, paired, num_warps=4)
            if profile:
                _record(metadata, binaries, kernel.__name__, k, paired=paired)
        else:
            for start, count, kb, vb in _schedule(layer, mode):
                k = _split[(n, count, b)](*args, start, *params, kb, vb,
                                          paired and kb == 0, num_warps=4)
                if profile:
                    _record(metadata, binaries, "_split", k, bucket=[kb, vb], paired=paired and kb == 0)
    k = _merge[(b*h, g)](part, lse, out, g, n, triton.next_power_of_2(n), num_warps=4)
    if profile:
        _record(metadata, binaries, "_merge", k)
    return out
