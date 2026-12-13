"""EXP-14. EXP-11/12 paged attention in physical head order."""
import math

import torch
import triton
import triton.language as tl

from exp_11_triton import _Layer, _dequant, _schedule


@triton.jit(do_not_specialize=["start", "pages", "stride", "pps"])
def _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, start,
           H: tl.constexpr, G: tl.constexpr, pages, stride, pps,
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
    d, g = tl.arange(0, 128), tl.arange(0, 16)
    bh = batch * H + ph
    q = tl.load(Q + (bh * G + g[:, None]) * 128 + d[None, :],
                mask=g[:, None] < G, other=0.0)
    active = tl.load(ACTIVE)
    m = tl.full((16,), -float("inf"), tl.float32)
    z = tl.full((16,), 0, tl.float32)
    acc = tl.full((16, 128), 0, tl.float32)
    for i in range(split * pps, tl.minimum((split + 1) * pps, pages)):
        p = tl.load(IDS + batch * stride + i)
        valid = tl.where(i == pages - 1, active, 128)
        for tile in tl.static_range(2):
            t = tile * 64 + tl.arange(0, 64)
            if KB == 16:
                k, v = _bf16_tile(DENSE, p, ph, t, d, valid, H)
            else:
                if p < 0:
                    k, v = _bf16_tile(DENSE, -1 - p, ph, t, d, valid, H)
                else:
                    meta = META + (p * 2 * H + ph) * 256
                    k = _dequant(CODE + ko + p * ks, meta, t, d, kbits, KB, True, 64)
                    v = _dequant(CODE + vo + p * vs, meta + H * 256, t, d, vbits, VB, False, 64)
            score = tl.dot(q, tl.trans(k)) * 0.12751743082459868
            score = tl.where(t[None, :] < valid, score, -float("inf"))
            m2 = tl.maximum(m, tl.max(score, 1))
            keep = tl.exp2(m - m2)
            prob = tl.exp2(score - m2[:, None])
            z = z * keep + tl.sum(prob, 1)
            acc = acc * keep[:, None] + tl.dot(prob.to(tl.bfloat16), v)
            m = m2
    row = (bh * tl.num_programs(0) + split) * G + g
    tl.store(PART + row[:, None] * 128 + d[None, :], acc / z[:, None], mask=g[:, None] < G)
    tl.store(LSE + row, m + tl.log2(z), mask=g < G)


@triton.jit
def _bf16_tile(KV, p, ph, t, d, valid, H: tl.constexpr):
    index = ((p * 2 * H + ph) * 128 + t[:, None]) * 128 + d[None, :]
    k = tl.load(KV + index, t[:, None] < valid, other=0.)
    v = tl.load(KV + index + H * 16384, t[:, None] < valid, other=0.)
    return k, v


@triton.jit(do_not_specialize=["pages", "stride", "pps"])
def _hoisted(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE,
             H: tl.constexpr, G: tl.constexpr, pages, stride, pps, PAIRED: tl.constexpr):
    ph = tl.program_id(1)
    kb = tl.load(DESC + ph * 7 + 1)
    if PAIRED:
        if kb == 2:
            _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 2, 2, True)
        else:
            _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 4, 4, True)
    else:
        vb = tl.load(DESC + ph * 7 + 2)
        if kb == 2:
            if vb == 2:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 2, 2, False)
            else:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 2, 4, False)
        else:
            if vb == 2:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 4, 2, False)
            else:
                _split(Q, CODE, META, DENSE, IDS, DESC, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 4, 4, False)


@triton.jit(do_not_specialize=["pages", "stride", "pps"])
def _dense_split(Q, KV, IDS, ACTIVE, PART, LSE, H: tl.constexpr, G: tl.constexpr,
                 pages, stride, pps):
    _split(Q, None, None, KV, IDS, None, ACTIVE, PART, LSE, 0, H, G, pages, stride, pps, 16, 16, True)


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


def read(q, layer, ids, active_len, ws, mode, pps):
    part, lse, out = ws
    b, h, g, _ = q.shape
    pages = ids.shape[1]
    n = triton.cdiv(pages, pps)
    params = (h, g, pages, ids.stride(0), pps)
    if mode == "BF16_Dense":
        _dense_split[(n, h, b)](q, layer, ids, active_len, part, lse, *params, num_warps=4, num_stages=1)
    else:
        args = (q, layer.code, layer.meta, layer.dense, ids, layer.desc, active_len, part, lse)
        if mode.endswith("HoistedLUT"):
            _hoisted[(n, h, b)](*args, *params, mode.startswith("Shared"), num_warps=4)
        else:
            for start, count, kb, vb in _schedule(layer, mode):
                _split[(n, count, b)](*args, start, *params, kb, vb,
                                      mode == "Shared_PA_FusedLUT", num_warps=4)
    _merge[(b*h, g)](part, lse, out, g, n, triton.next_power_of_2(n), num_warps=4)
    return out


@torch.inference_mode()
def alignment(h=8, g=4):
    """Check 31/32/33 real page tables, with 64/128 valid tokens in the final page."""
    from exp_13_write import _pack_page
    from exp_13_speed import SPA, UNC
    from exp_10_hw_format_fidelity_hybrid_calibration_and_mistral_dev_freeze import _fake_pages10
    rng = torch.Generator(device="cuda").manual_seed(42)
    q = torch.randn((1, h, g, 128), device="cuda", dtype=torch.bfloat16, generator=rng)
    src = torch.randn((33, 2, h, 128, 128), device="cuda", dtype=q.dtype, generator=rng)
    active = torch.empty(1, device="cuda", dtype=torch.int32)
    ws = workspace(1, h, g, 33)
    errors = {str(i): 0. for i in range(3)}
    for modes, pairs in ((UNC, [(2, 2), (2, 4), (4, 2), (4, 4)]),
                         (SPA, [(2, 2), (4, 4)]), (("BF16_Dense",), None)):
        ref = src.clone()
        if pairs:
            bits = list(zip(*sorted((pairs * h)[:h])))
            layer = _Layer(bits, 32, 1, 42)  # 30 control pages including two seals
            layer.dense = torch.empty_like(src[:3])
            layer.dense[0].copy_(src[0])
        else:
            layer = src
        for phase in range(3):
            pages = 31 + phase
            if pairs:
                begin = 0 if phase == 0 else pages - 4
                end = pages - 3
                desc = layer.desc.clone()
                desc[:, 3] += begin * desc[:, 4]
                desc[:, 5] += begin * desc[:, 6]
                recent = 1 + phase % 2
                if phase == 0:
                    source = src
                    last = torch.arange(1, end+1, device="cuda", dtype=torch.int32)
                else:
                    source = layer.dense
                    last = torch.full((1,), 3-recent, device="cuda", dtype=torch.int32)
                _pack_page[(8, 2*h, end-begin)](source, last, desc, layer.code, layer.meta[begin:], h)
                layer.dense[recent].copy_(src[end+1])
                layer.dense[3-recent].copy_(src[end+2])
                ids = [-1, *range(end), -1-recent, recent-4]
                for head, pair in enumerate(layer.pairs):
                    for axis, name in enumerate(("channel", "token")):
                        x = src[begin+1:end+1, axis, head]
                        ref[begin+1:end+1, axis, head] = _fake_pages10(x, pair[axis], 128, name, "BF16_32b")
            else:
                ids = list(range(pages))
            ids = torch.tensor([ids], device="cuda", dtype=torch.int32)
            for length in (64, 128):
                active.fill_(length)
                tokens = (pages - 1) * 128 + length
                k, v = ref[:pages].permute(1, 2, 0, 3, 4).flatten(2, 3)[:, :, :tokens].double()
                score = (q[0].double() @ k.transpose(1, 2)) / math.sqrt(128)
                exact = (score.softmax(-1) @ v).to(q.dtype)
                for mode in modes:
                    for pps in (1, 2, 4):
                        out = read(q, layer, ids, active, ws, mode, pps)
                        err = (out[0].float() - exact.float()).abs().max().item()
                        if not math.isfinite(err) or err > 5e-3:
                            raise RuntimeError(f"KILL: {mode} PPS={pps} pages={pages} active={length} err={err}")
                        errors[str(phase)] = max(errors[str(phase)], err)
    return errors
