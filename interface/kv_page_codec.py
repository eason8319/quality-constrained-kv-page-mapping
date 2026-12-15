"""Cross-phase reference codec and layout contract for BF16_32b SoA KV pages.

Implements the frozen Phase 1 -> Phase 2 interface contract:
  - Fixed page length L_page = 128, head_dim = 128, window W = 1 (latest 1 BF16 page)
  - Two-state legal configuration space {2g128, 4g128} (encoded 0 -> 2-bit, 3 -> 4-bit)
  - Asymmetric uniform quantization: K per-channel (axis=0), V per-token (axis=1)
  - BF16_32b metadata: 128 groups x little-endian (scale_bf16, min_bf16) = 512 B/head-page
  - Little-endian token-major codeword bytes: 4,096 B (2-bit) / 8,192 B (4-bit) per head-page
  - Dual-plane SoA storage (2-bit plane + 4-bit plane) with 7-int per-head descriptors
  - Offline per-layer physical head permutation pi_l sorted by (k_bits, v_bits, logical_head)

Provides both:
  1. Zero-dependency Python stdlib bit-exact IEEE-754 FP32/BF16 reference functions (*_py)
     for hardware golden models, RTL test vector generation, and CI verification.
  2. PyTorch tensor functions (pack_page, unpack_page, fake_quant_page,
     apply_offline_head_permutation) when PyTorch is installed.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import struct
import sys
from typing import Iterable, Sequence

PAGE_LEN = 128
HEAD_DIM = 128
WINDOW_BF16_PAGES = 1
SINK_BF16_PAGES = 1
VALID_BITS = (2, 4)
STATE_TO_BITS = {0: 2, 3: 4}
BITS_TO_STATE = {2: 0, 4: 3}
CODE_BYTES_PER_BIT = 2048  # 128 * 128 * bits / 8 = 2048 * bits
META_BYTES_PER_HEAD_PAGE = 512  # 128 groups * (2 B scale_bf16 + 2 B min_bf16)
DENSE_BF16_BYTES_PER_HEAD_PAGE = PAGE_LEN * HEAD_DIM * 2  # 32,768 B
SCALE_CLAMP_MIN = 1.0e-8


def normalize_axis(axis: int | str) -> int:
    """Return 0 for K (per-channel) or 1 for V (per-token)."""
    if axis in (0, "channel", "k", "K"):
        return 0
    if axis in (1, "token", "v", "V"):
        return 1
    raise ValueError(f"Unsupported quantization axis: {axis!r}")


def validate_bits(bits: int) -> int:
    if bits not in VALID_BITS:
        raise ValueError(f"Unsupported bit width {bits}; legal set is {VALID_BITS}")
    return bits


# ---------------------------------------------------------------------------
# Pure-Python IEEE-754 FP32 / BF16 bit-exact helpers (zero dependencies)
# ---------------------------------------------------------------------------

def f32_round(value: float) -> float:
    """Round a Python float to IEEE-754 binary32."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def f32_to_bf16_bits(value: float) -> int:
    """Convert a float to its IEEE-754 BF16 uint16 bit pattern (round-to-nearest-even)."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    if (bits & 0x7FFFFFFF) > 0x7F800000:
        # Quiet NaN preservation
        return ((bits >> 16) | 0x0040) & 0xFFFF
    rounding_bias = 0x7FFF + ((bits >> 16) & 1)
    return ((bits + rounding_bias) >> 16) & 0xFFFF


def bf16_bits_to_f32(bf16_u16: int) -> float:
    """Expand a BF16 uint16 bit pattern to an exact IEEE-754 binary32 float."""
    if not (0 <= bf16_u16 <= 0xFFFF):
        raise ValueError(f"BF16 bit pattern out of uint16 range: {bf16_u16}")
    return struct.unpack("<f", struct.pack("<I", bf16_u16 << 16))[0]


def round_to_bf16_f32(value: float) -> float:
    """Quantize a float to BF16 and return its exact float32 value."""
    return bf16_bits_to_f32(f32_to_bf16_bits(value))


def pack_codes_py(codes: Sequence[Sequence[int]], bits: int) -> bytes:
    """Pack a 128x128 token-major grid of integer codes into little-endian bytes."""
    validate_bits(bits)
    if len(codes) != PAGE_LEN or any(len(row) != HEAD_DIM for row in codes):
        raise ValueError(f"Expected ({PAGE_LEN}, {HEAD_DIM}) code grid")
    elems_per_byte = 8 // bits
    mask = (1 << bits) - 1
    out = bytearray(CODE_BYTES_PER_BIT * bits)
    idx = 0
    for row in codes:
        for c in range(0, HEAD_DIM, elems_per_byte):
            byte_val = 0
            for k in range(elems_per_byte):
                val = row[c + k]
                if val < 0 or val > mask:
                    raise ValueError(f"Code {val} out of range [0, {mask}]")
                byte_val |= val << (k * bits)
            out[idx] = byte_val
            idx += 1
    return bytes(out)


def unpack_codes_py(stream: bytes | bytearray, bits: int) -> list[list[int]]:
    """Unpack little-endian codeword bytes into a 128x128 token-major code grid."""
    validate_bits(bits)
    expected = CODE_BYTES_PER_BIT * bits
    if len(stream) != expected:
        raise ValueError(f"Expected {expected} codeword bytes for {bits}-bit page, got {len(stream)}")
    elems_per_byte = 8 // bits
    mask = (1 << bits) - 1
    bytes_per_token = HEAD_DIM // elems_per_byte
    grid: list[list[int]] = []
    for t in range(PAGE_LEN):
        row = [0] * HEAD_DIM
        base = t * bytes_per_token
        col = 0
        for b_off in range(bytes_per_token):
            byte_val = stream[base + b_off]
            for k in range(elems_per_byte):
                row[col] = (byte_val >> (k * bits)) & mask
                col += 1
        grid.append(row)
    return grid


def pack_page_py(
    page_bf16: Sequence[Sequence[float]],
    bits: int,
    axis: int | str,
) -> tuple[bytes, bytes]:
    """Bit-exact BF16_32b quantization and packing for one 128x128 head-page.

    Args:
        page_bf16: 128x128 [token][channel] matrix (values are snapped to BF16).
        bits: 2 or 4.
        axis: 0 / 'channel' for K, 1 / 'token' for V.

    Returns:
        (code_bytes, meta_bytes) with lengths (2048 * bits, 512).
    """
    validate_bits(bits)
    ax = normalize_axis(axis)
    if len(page_bf16) != PAGE_LEN or any(len(row) != HEAD_DIM for row in page_bf16):
        raise ValueError(f"Expected ({PAGE_LEN}, {HEAD_DIM}) head-page")

    # Snap input to native BF16 semantics
    x = [[round_to_bf16_f32(v) for v in row] for row in page_bf16]
    top = float((1 << bits) - 1)
    top_int = (1 << bits) - 1
    clamp_min = f32_round(SCALE_CLAMP_MIN)

    scale_u16 = [0] * 128
    lo_u16 = [0] * 128
    scale_f32 = [0.0] * 128
    lo_f32 = [0.0] * 128

    if ax == 0:  # K: per-channel (reduce across 128 tokens)
        for d in range(HEAD_DIM):
            col_vals = [x[t][d] for t in range(PAGE_LEN)]
            lo = min(col_vals)
            hi = max(col_vals)
            raw_scale = f32_round(f32_round(hi - lo) / top)
            sc = raw_scale if raw_scale >= clamp_min else clamp_min
            scale_u16[d] = f32_to_bf16_bits(sc)
            lo_u16[d] = f32_to_bf16_bits(lo)
            scale_f32[d] = bf16_bits_to_f32(scale_u16[d])
            lo_f32[d] = bf16_bits_to_f32(lo_u16[d])
    else:  # V: per-token (reduce across 128 channels)
        for t in range(PAGE_LEN):
            row_vals = x[t]
            lo = min(row_vals)
            hi = max(row_vals)
            raw_scale = f32_round(f32_round(hi - lo) / top)
            sc = raw_scale if raw_scale >= clamp_min else clamp_min
            scale_u16[t] = f32_to_bf16_bits(sc)
            lo_u16[t] = f32_to_bf16_bits(lo)
            scale_f32[t] = bf16_bits_to_f32(scale_u16[t])
            lo_f32[t] = bf16_bits_to_f32(lo_u16[t])

    codes = [[0] * HEAD_DIM for _ in range(PAGE_LEN)]
    for t in range(PAGE_LEN):
        for d in range(HEAD_DIM):
            g = d if ax == 0 else t
            q = f32_round(f32_round(x[t][d] - lo_f32[g]) / scale_f32[g])
            c = int(round(q))
            if c < 0:
                c = 0
            elif c > top_int:
                c = top_int
            codes[t][d] = c

    meta = bytearray(META_BYTES_PER_HEAD_PAGE)
    for g in range(128):
        struct.pack_into("<HH", meta, g * 4, scale_u16[g], lo_u16[g])

    return pack_codes_py(codes, bits), bytes(meta)


def unpack_page_py(
    stream: bytes | bytearray,
    meta: bytes | bytearray,
    bits: int,
    axis: int | str,
) -> list[list[float]]:
    """Dequantize a BF16_32b packed head-page into a 128x128 matrix of BF16-rounded floats."""
    validate_bits(bits)
    ax = normalize_axis(axis)
    if len(meta) != META_BYTES_PER_HEAD_PAGE:
        raise ValueError(f"Expected {META_BYTES_PER_HEAD_PAGE} metadata bytes, got {len(meta)}")

    scale_f32 = [0.0] * 128
    lo_f32 = [0.0] * 128
    for g in range(128):
        s_u16, m_u16 = struct.unpack_from("<HH", meta, g * 4)
        scale_f32[g] = bf16_bits_to_f32(s_u16)
        lo_f32[g] = bf16_bits_to_f32(m_u16)

    codes = unpack_codes_py(stream, bits)
    out = [[0.0] * HEAD_DIM for _ in range(PAGE_LEN)]
    for t in range(PAGE_LEN):
        for d in range(HEAD_DIM):
            g = d if ax == 0 else t
            val = f32_round(f32_round(float(codes[t][d]) * scale_f32[g]) + lo_f32[g])
            out[t][d] = round_to_bf16_f32(val)
    return out


def fake_quant_page_py(
    page_bf16: Sequence[Sequence[float]],
    bits: int,
    axis: int | str,
) -> list[list[float]]:
    """Floating-point BF16_32b reference without uint8 serialization."""
    validate_bits(bits)
    ax = normalize_axis(axis)
    x = [[round_to_bf16_f32(v) for v in row] for row in page_bf16]
    top = float((1 << bits) - 1)
    top_int = (1 << bits) - 1
    clamp_min = f32_round(SCALE_CLAMP_MIN)

    scale_f32 = [0.0] * 128
    lo_f32 = [0.0] * 128
    for g in range(128):
        vals = [x[t][g] for t in range(PAGE_LEN)] if ax == 0 else x[g]
        lo = min(vals)
        hi = max(vals)
        raw_scale = f32_round(f32_round(hi - lo) / top)
        sc = raw_scale if raw_scale >= clamp_min else clamp_min
        scale_f32[g] = round_to_bf16_f32(sc)
        lo_f32[g] = round_to_bf16_f32(lo)

    out = [[0.0] * HEAD_DIM for _ in range(PAGE_LEN)]
    for t in range(PAGE_LEN):
        for d in range(HEAD_DIM):
            g = d if ax == 0 else t
            q = f32_round(f32_round(x[t][d] - lo_f32[g]) / scale_f32[g])
            c = min(max(int(round(q)), 0), top_int)
            val = f32_round(f32_round(float(c) * scale_f32[g]) + lo_f32[g])
            out[t][d] = round_to_bf16_f32(val)
    return out


# ---------------------------------------------------------------------------
# Offline physical head permutation (pi_l) and BF16_32b SoA layout contract
# ---------------------------------------------------------------------------

def compute_head_permutation(state: Sequence[int], layers: int, heads: int) -> list[list[int]]:
    """Compute per-layer physical_to_logical permutation pi_l.

    Physical heads are sorted ascending by (k_state, v_state, logical_head),
    making bit-width buckets (2,2), (2,4), (4,2), (4,4) contiguous per layer.
    """
    expected = 2 * layers * heads
    if len(state) != expected or set(state) - {0, 3}:
        raise ValueError(f"Expected 0/3-encoded LUT of length {expected}")
    perms = []
    for l in range(layers):
        base = 2 * l * heads
        perms.append(
            sorted(range(heads), key=lambda h: (state[base + h], state[base + heads + h], h))
        )
    return perms


def decode_physical_pairs(
    state: Sequence[int],
    permutations: Sequence[Sequence[int]],
    layers: int,
    heads: int,
) -> list[list[tuple[int, int]]]:
    """Return per-layer physical-order (k_bits, v_bits) tuples."""
    pairs_by_layer: list[list[tuple[int, int]]] = []
    for l, perm in enumerate(permutations):
        base = 2 * l * heads
        layer_pairs = []
        for logical_h in perm:
            kb = STATE_TO_BITS[state[base + logical_h]]
            vb = STATE_TO_BITS[state[base + heads + logical_h]]
            layer_pairs.append((kb, vb))
        pairs_by_layer.append(layer_pairs)
    return pairs_by_layer


def build_soa_descriptors(
    pairs: Sequence[tuple[int, int]],
    total_page_rows: int = 1,
) -> dict:
    """Build dual-plane BF16_32b SoA layout metadata for one layer.

    Matches the exact 7-int descriptor contract per physical head:
        (physical_head, k_bits, v_bits, k_offset, k_stride, v_offset, v_stride)

    In the unified codeword buffer:
      - Plane 2 (all 2-bit K/V head slots) occupies [0, stride_2 * total_page_rows)
      - Plane 4 (all 4-bit K/V head slots) occupies [base_4, base_4 + stride_4 * total_page_rows)
      - Metadata buffer is stored separately as [total_page_rows, 2, H, 128, 2] in BF16 (512 B/slot)
    """
    h = len(pairs)
    for kb, vb in pairs:
        validate_bits(kb)
        validate_bits(vb)
    widths = [kb for kb, _ in pairs] + [vb for _, vb in pairs]
    strides = {w: widths.count(w) * CODE_BYTES_PER_BIT * w for w in VALID_BITS}
    bases = {2: 0, 4: strides[2] * total_page_rows}
    offsets = dict(bases)
    slots: list[tuple[int, int]] = []
    for w in widths:
        slots.append((offsets[w], strides[w]))
        offsets[w] += CODE_BYTES_PER_BIT * w
    descriptors = [
        (ph, kb, vb, slots[ph][0], slots[ph][1], slots[h + ph][0], slots[h + ph][1])
        for ph, (kb, vb) in enumerate(pairs)
    ]
    return {
        "num_kv_heads": h,
        "total_page_rows": total_page_rows,
        "strides_bytes": strides,
        "plane_bases_bytes": bases,
        "code_bytes_per_page": sum(strides.values()),
        "meta_bytes_per_page": 2 * h * META_BYTES_PER_HEAD_PAGE,
        "total_bytes_per_page": sum(strides.values()) + 2 * h * META_BYTES_PER_HEAD_PAGE,
        "total_code_buffer_bytes": total_page_rows * sum(strides.values()),
        "total_meta_buffer_bytes": total_page_rows * 2 * h * META_BYTES_PER_HEAD_PAGE,
        "descriptors": descriptors,
    }


def controlled_page_bytes(pairs: Iterable[tuple[int, int]]) -> int:
    """Return exact compressed byte size for one controlled 128-token page of a layer."""
    total = 0
    for kb, vb in pairs:
        validate_bits(kb)
        validate_bits(vb)
        total += (CODE_BYTES_PER_BIT * kb + META_BYTES_PER_HEAD_PAGE)
        total += (CODE_BYTES_PER_BIT * vb + META_BYTES_PER_HEAD_PAGE)
    return total


# ---------------------------------------------------------------------------
# Optional PyTorch tensor API (bit-exact with Phase 1 kernels and format audit)
# ---------------------------------------------------------------------------

def _require_torch():
    try:
        import torch  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for tensor API; use *_py functions for zero-dependency execution."
        ) from exc
    return torch


def pack_page(x, bits: int, axis: int | str):
    """PyTorch BF16_32b pack for tensor x of shape (..., 128, 128)."""
    torch = _require_torch()
    if sys.byteorder != "little":
        raise RuntimeError("BF16_32b metadata serialization requires a little-endian host")
    validate_bits(bits)
    ax = normalize_axis(axis)
    if x.shape[-2:] != (PAGE_LEN, HEAD_DIM):
        raise ValueError(f"Expected trailing shape ({PAGE_LEN}, {HEAD_DIM}), got {tuple(x.shape)}")

    x_bf = x.to(torch.bfloat16)
    grouped = (x_bf.transpose(-1, -2) if ax == 0 else x_bf).float()
    top = (1 << bits) - 1
    lo = grouped.amin(-1)
    scale = ((grouped.amax(-1) - lo) / top).clamp_min(SCALE_CLAMP_MIN).to(torch.bfloat16)
    lo = lo.to(torch.bfloat16)

    q = ((grouped - lo.float().unsqueeze(-1)) / scale.float().unsqueeze(-1)).round()
    q = q.clamp_(0, top).to(torch.uint8)
    if ax == 0:
        q = q.transpose(-1, -2).contiguous()

    elems = 8 // bits
    v = q.reshape(*q.shape[:-2], -1, elems).unbind(-1)
    if bits == 2:
        stream = v[0] | (v[1] << 2) | (v[2] << 4) | (v[3] << 6)
    else:
        stream = v[0] | (v[1] << 4)

    words = torch.stack(
        (scale.contiguous().view(torch.int16), lo.contiguous().view(torch.int16)), -1
    )
    meta = words.contiguous().view(torch.uint8).flatten(-2)
    return stream, meta


def unpack_page(stream, meta, bits: int, axis: int | str, dtype=None):
    """PyTorch BF16_32b unpack returning BF16 tensor of shape (..., 128, 128)."""
    torch = _require_torch()
    validate_bits(bits)
    ax = normalize_axis(axis)
    if dtype is None:
        dtype = torch.bfloat16
    if stream.dtype != torch.uint8 or meta.dtype != torch.uint8:
        raise TypeError("Wire buffers must have dtype uint8")
    if stream.size(-1) != CODE_BYTES_PER_BIT * bits or meta.size(-1) != META_BYTES_PER_HEAD_PAGE:
        raise ValueError("Incorrect codeword or metadata page byte count")

    mask = (1 << bits) - 1
    values = tuple((stream >> off) & mask for off in range(0, 8, bits))
    codes = torch.stack(values, -1).reshape(*stream.shape[:-1], PAGE_LEN, HEAD_DIM)
    words = meta.contiguous().view(torch.int16).unflatten(-1, (-1, 2))
    s_i16, m_i16 = words.unbind(-1)
    scale = s_i16.contiguous().view(torch.bfloat16).float().unsqueeze(-1)
    lower = m_i16.contiguous().view(torch.bfloat16).float().unsqueeze(-1)
    grouped = codes.transpose(-1, -2) if ax == 0 else codes
    restored = (grouped.float() * scale + lower).to(dtype)
    return restored.transpose(-1, -2).contiguous() if ax == 0 else restored


def fake_quant_page(x, bits: int, axis: int | str, dtype=None):
    """PyTorch BF16_32b floating reference independent of uint8 bit packing."""
    torch = _require_torch()
    validate_bits(bits)
    ax = normalize_axis(axis)
    if dtype is None:
        dtype = torch.bfloat16
    x_bf = x.to(torch.bfloat16)
    grouped = (x_bf.transpose(-1, -2) if ax == 0 else x_bf).float()
    top = (1 << bits) - 1
    lo = grouped.amin(-1, keepdim=True).to(torch.bfloat16).float()
    scale = ((grouped.amax(-1, keepdim=True) - lo) / top).clamp_min(SCALE_CLAMP_MIN).to(torch.bfloat16).float()
    codes = ((grouped - lo) / scale).round().clamp(0, top)
    restored = (codes * scale + lo).to(dtype)
    return restored.transpose(-1, -2).contiguous() if ax == 0 else restored


def apply_offline_head_permutation(model, permutations: Sequence[Sequence[int]]) -> None:
    """Apply offline KV head permutation pi_l to Q/K/V rows and O columns (zero runtime gather)."""
    torch = _require_torch()
    heads = model.config.num_key_value_heads
    group = model.config.num_attention_heads // heads
    dim = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
    offsets = torch.arange(dim, device=model.device)
    q_offsets = torch.arange(group * dim, device=model.device)
    with torch.inference_mode():
        for block, perm in zip(model.model.layers, permutations, strict=True):
            order = torch.tensor(perm, device=model.device)
            kd = (dim * order[:, None] + offsets).flatten()
            qd = (group * dim * order[:, None] + q_offsets).flatten()
            attn = block.self_attn
            for proj, indices in ((attn.q_proj, qd), (attn.k_proj, kd), (attn.v_proj, kd)):
                proj.weight.copy_(proj.weight.index_select(0, indices))
                if proj.bias is not None:
                    proj.bias.copy_(proj.bias.index_select(0, indices))
            attn.o_proj.weight.copy_(attn.o_proj.weight.index_select(1, qd))


# ---------------------------------------------------------------------------
# Self-test and workload bundle verification CLI
# ---------------------------------------------------------------------------

def self_test_codec(seed: int = 42) -> float:
    """Verify bit-exact roundtrip (max_abs_err == 0.0) across all legal (bits, axis) modes."""
    rng = random.Random(seed)
    peak_err = 0.0
    # Test 1: Gaussian with channel outliers (mimics post-RoPE K and V)
    base_page = [
        [rng.gauss(0.0, 2.5 if d in (0, 17, 63) else 0.4) for d in range(HEAD_DIM)]
        for _ in range(PAGE_LEN)
    ]
    # Test 2: Constant / tiny-range edge case (exercises scale clamp 1e-8)
    const_page = [[3.25 for _ in range(HEAD_DIM)] for _ in range(PAGE_LEN)]

    for page in (base_page, const_page):
        for bits in VALID_BITS:
            for axis in (0, 1):
                stream, meta = pack_page_py(page, bits, axis)
                restored = unpack_page_py(stream, meta, bits, axis)
                ref = fake_quant_page_py(page, bits, axis)
                for t in range(PAGE_LEN):
                    for d in range(HEAD_DIM):
                        err = abs(restored[t][d] - ref[t][d])
                        if math.isnan(err) or err > peak_err:
                            peak_err = err
    if peak_err != 0.0:
        raise AssertionError(f"Bit-exact codec check failed: max_abs_err={peak_err}")
    return peak_err


def verify_bundle(bundle_path: Path) -> dict:
    """Verify integrity of kv_workload_bundle.json and SoA layout consistency."""
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))
    budget = bundle["budget"]
    report = {}
    for model_key, spec in bundle["models"].items():
        layers, axes, heads = spec["shape"]
        if axes != 2 or spec["head_dim"] != HEAD_DIM:
            raise ValueError(f"Unexpected model shape for {model_key}: {spec}")
        alloc = bundle["allocation"][model_key][budget]
        for method_key, check_key in (("NLGN_Unverified", "Unconstrained"), ("Shared_PA", "Shared_PA")):
            state = alloc[method_key]
            perm = alloc[f"{method_key}_physical_to_logical"]
            expected_perm = compute_head_permutation(state, layers, heads)
            if perm != expected_perm:
                raise ValueError(f"Permutation mismatch for {model_key}/{method_key}")
            if bundle["slot_check"][model_key][check_key]["slot_diff"] != 0:
                raise ValueError(f"Non-zero slot_diff for {model_key}/{check_key}")
            pairs = decode_physical_pairs(state, perm, layers, heads)
            # Check equal-byte SoA descriptors on layer 0
            desc0 = build_soa_descriptors(pairs[0], total_page_rows=1)
            if desc0["total_bytes_per_page"] != controlled_page_bytes(pairs[0]):
                raise ValueError(f"SoA byte accounting mismatch on {model_key}/{method_key}")
        books = bundle["books"][model_key]
        if len(books) != 16 or any(len(b["ids"]) != 16384 for b in books):
            raise ValueError(f"Book length mismatch for {model_key}")
        report[model_key] = {
            "layers": layers,
            "kv_heads": heads,
            "books": len(books),
            "book_tokens": len(books[0]["ids"]),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify BF16_32b SoA codec and workload bundle.")
    parser.add_argument("--verify-bundle", type=Path, help="Path to kv_workload_bundle.json")
    args = parser.parse_args()

    peak_err = self_test_codec()
    result = {"codec_self_test_max_abs_err": peak_err}
    if args.verify_bundle:
        result["bundle_verified"] = verify_bundle(args.verify_bundle)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
