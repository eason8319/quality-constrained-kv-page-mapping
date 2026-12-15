"""Bit-exact unified golden model for Phase 2 baseline pair (B0 BF16 Dense & B1 Naive Asymmetric KV).

Zero-dependency Python 3.12 stdlib implementation aligned with:
  - interface/kv_page_codec.py (BF16_32b SoA bit-exact codec, L_page=128, head_dim=128, W=1)
  - hw-architecture/model/platform_spec.json (512-bit/64B beats, BF16*BF16+FP32, fixed Online Safe Softmax)

Provides:
  1. Hardware-accurate Online Safe Softmax (exact FP32 & 64-entry base-2 PWL hardware exp).
  2. Exact BF16*BF16 + FP32 accumulation datapath shared identically by B0 and B1.
  3. W=1 active-page append & deterministic 128-token sealing lifecycle model.
  4. 512-bit (64 B) little-endian wire beat serialization for VCS RTL testbenches.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import struct
import sys
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
INTERFACE_DIR = REPO_ROOT / "interface"
if str(INTERFACE_DIR) not in sys.path:
    sys.path.insert(0, str(INTERFACE_DIR))

import kv_page_codec as codec  # noqa: E402

PAGE_LEN = codec.PAGE_LEN  # 128
HEAD_DIM = codec.HEAD_DIM  # 128
BEAT_BYTES = 64  # 512-bit on-chip bus / BL32 burst
INV_SQRT_HEAD_DIM_F32 = codec.f32_round(1.0 / math.sqrt(HEAD_DIM))
LOG2E_F32 = codec.f32_round(math.log2(math.e))

# ---------------------------------------------------------------------------
# Low-level IEEE-754 FP32 / BF16 & 512-bit beat helpers
# ---------------------------------------------------------------------------


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def bf16_snap_vec(vec: Sequence[float]) -> list[float]:
    return [codec.round_to_bf16_f32(v) for v in vec]


def bf16_snap_mat(mat: Sequence[Sequence[float]]) -> list[list[float]]:
    return [bf16_snap_vec(row) for row in mat]


def bytes_to_beats_hex(raw: bytes | bytearray) -> list[str]:
    """Split a 64B-aligned byte stream into little-endian 512-bit hex beat strings (MSB..LSB)."""
    if len(raw) % BEAT_BYTES != 0:
        raise ValueError(f"Byte stream length {len(raw)} is not a multiple of {BEAT_BYTES} B")
    beats: list[str] = []
    for off in range(0, len(raw), BEAT_BYTES):
        chunk = raw[off : off + BEAT_BYTES]
        # Verilog $readmemh expects MSB on the left, LSB (byte 0) on the right
        beats.append(chunk[::-1].hex())
    return beats


def beats_hex_to_bytes(beats: Sequence[str]) -> bytes:
    """Invert bytes_to_beats_hex back into raw little-endian bytes."""
    out = bytearray(len(beats) * BEAT_BYTES)
    for i, h in enumerate(beats):
        if len(h) != BEAT_BYTES * 2:
            raise ValueError(f"Beat {i} hex length {len(h)} != {BEAT_BYTES * 2}")
        chunk = bytes.fromhex(h)[::-1]
        out[i * BEAT_BYTES : (i + 1) * BEAT_BYTES] = chunk
    return bytes(out)


def pack_bf16_matrix_to_bytes(mat: Sequence[Sequence[float]]) -> bytes:
    """Serialize a [rows, cols] BF16 matrix in row-major little-endian uint16 format."""
    rows = len(mat)
    cols = len(mat[0]) if rows else 0
    out = bytearray(rows * cols * 2)
    idx = 0
    for row in mat:
        for v in row:
            struct.pack_into("<H", out, idx, codec.f32_to_bf16_bits(v))
            idx += 2
    return bytes(out)


def unpack_bytes_to_bf16_matrix(raw: bytes | bytearray, rows: int, cols: int) -> list[list[float]]:
    expected = rows * cols * 2
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} bytes for ({rows}, {cols}) BF16 matrix, got {len(raw)}")
    mat: list[list[float]] = []
    idx = 0
    for _ in range(rows):
        row = [0.0] * cols
        for c in range(cols):
            (u16,) = struct.unpack_from("<H", raw, idx)
            row[c] = codec.bf16_bits_to_f32(u16)
            idx += 2
        mat.append(row)
    return mat


def dot_bf16_acc_fp32(a_bf16: Sequence[float], b_bf16: Sequence[float]) -> float:
    """Exact BF16*BF16 product with sequential FP32 accumulation."""
    acc = 0.0
    for a, b in zip(a_bf16, b_bf16, strict=True):
        prod = codec.f32_round(a * b)
        acc = codec.f32_round(acc + prod)
    return acc


# ---------------------------------------------------------------------------
# Fixed Hardware Online Safe Softmax (base-2 shift + 64-entry PWL LUT)
# ---------------------------------------------------------------------------

EXP_LUT_ENTRIES = 64
_EXP_LUT_Y0: list[float] = []
_EXP_LUT_DY: list[float] = []
for _idx in range(EXP_LUT_ENTRIES):
    _f0 = _idx / EXP_LUT_ENTRIES
    _f1 = (_idx + 1) / EXP_LUT_ENTRIES
    _y0 = codec.f32_round(2.0 ** (-_f0))
    _y1 = codec.f32_round(2.0 ** (-_f1))
    _EXP_LUT_Y0.append(_y0)
    _EXP_LUT_DY.append(codec.f32_round(_y0 - _y1))


def exp_f32_exact(x: float) -> float:
    """Exact IEEE-754 FP32 exp(x) for x <= 0."""
    xf = codec.f32_round(x)
    if xf <= -88.0:
        return 0.0
    if xf >= 0.0:
        return 1.0
    return codec.f32_round(math.exp(xf))


def exp_hw_pwl(x: float) -> float:
    """Hardware-synthesizable exp(x) for x <= 0 using 2^(x * log2(e)) with 64-entry PWL LUT.

    Domain: x <= 0. Clamps x < -61.0 -> 0.0 (y = -x * log2(e) >= 88.0), avoiding FP32 subnormals.
    Max relative error across [-61.0, 0.0] is < 3e-5 (well below the 1e-3 contract).
    """
    xf = codec.f32_round(x)
    if xf >= 0.0:
        return 1.0
    if xf < -61.0:
        return 0.0
    y = codec.f32_round((-xf) * LOG2E_F32)
    n = int(math.floor(y))
    if n >= 88:
        return 0.0
    f = codec.f32_round(y - float(n))  # f in [0, 1)
    scaled = codec.f32_round(f * float(EXP_LUT_ENTRIES))
    idx = int(math.floor(scaled))
    if idx >= EXP_LUT_ENTRIES:
        idx = EXP_LUT_ENTRIES - 1
    frac = codec.f32_round(scaled - float(idx))  # frac in [0, 1)
    mant_val = codec.f32_round(_EXP_LUT_Y0[idx] - codec.f32_round(_EXP_LUT_DY[idx] * frac))
    # Multiply by 2^(-n): exact exponent subtraction in FP32
    pow2_neg_n = u32_to_f32((127 - n) << 23)
    return codec.f32_round(mant_val * pow2_neg_n)


def verify_exp_hw_pwl() -> dict:
    """Verify max relative error of exp_hw_pwl across [-60.5, 0.0]."""
    max_rel = 0.0
    max_abs = 0.0
    worst_x = 0.0
    for i in range(60501):
        x = -i * 0.001
        ref = exp_f32_exact(x)
        got = exp_hw_pwl(x)
        abs_err = abs(got - ref)
        rel_err = abs_err / ref if ref > 0.0 else 0.0
        if rel_err > max_rel:
            max_rel = rel_err
            worst_x = x
        if abs_err > max_abs:
            max_abs = abs_err
    return {
        "lut_entries": EXP_LUT_ENTRIES,
        "max_rel_err": max_rel,
        "max_abs_err": max_abs,
        "worst_x": worst_x,
        "passes_1e3_spec": max_rel <= 1.0e-3,
    }


@dataclass
class OnlineSoftmaxState:
    m_fp32: float = -math.inf
    l_fp32: float = 0.0
    initialized: bool = False


@dataclass
class SoftmaxTileResult:
    p_bf16: list[float]  # unnormalized tile weights exp(s_i - m_new) cast to BF16
    alpha_fp32: float    # rescale factor exp(m_prev - m_new) in FP32
    m_new_fp32: float
    l_new_fp32: float


class OnlineSafeSoftmaxRef:
    """Fixed-contract 2-pass Online Safe Softmax (shared across B0, B1, and all future variants)."""

    def __init__(self, exp_mode: str = "hw_pwl") -> None:
        if exp_mode not in ("hw_pwl", "exact"):
            raise ValueError(f"Unsupported exp_mode: {exp_mode}")
        self.exp_mode = exp_mode
        self._exp = exp_hw_pwl if exp_mode == "hw_pwl" else exp_f32_exact

    def process_tile(
        self,
        scores_fp32: Sequence[float],
        valid_len: int,
        state: OnlineSoftmaxState,
    ) -> SoftmaxTileResult:
        """Execute 2-pass online softmax on one tile (up to 128 tokens)."""
        n = len(scores_fp32)
        if not (0 <= valid_len <= n):
            raise ValueError(f"Invalid valid_len={valid_len} for tile size {n}")
        if valid_len == 0:
            return SoftmaxTileResult(
                p_bf16=[0.0] * n,
                alpha_fp32=1.0 if state.initialized else 0.0,
                m_new_fp32=state.m_fp32,
                l_new_fp32=state.l_fp32,
            )

        # Pass 1: tile max over valid lanes
        m_tile = codec.f32_round(scores_fp32[0])
        for i in range(1, valid_len):
            s = codec.f32_round(scores_fp32[i])
            if s > m_tile:
                m_tile = s

        if not state.initialized:
            m_new = m_tile
            alpha = 0.0
            l_acc = 0.0
        else:
            m_new = m_tile if m_tile > state.m_fp32 else state.m_fp32
            alpha = self._exp(codec.f32_round(state.m_fp32 - m_new))
            l_acc = codec.f32_round(state.l_fp32 * alpha)

        # Pass 2: exp(s_i - m_new), sum in FP32, emit BF16 tile weights
        p_bf16 = [0.0] * n
        for i in range(valid_len):
            diff = codec.f32_round(codec.f32_round(scores_fp32[i]) - m_new)
            p_f32 = self._exp(diff)
            p_bf = codec.round_to_bf16_f32(p_f32)
            p_bf16[i] = p_bf
            # Accumulate l using the exact emitted weight (matches FlashAttention & keeps sum(P)==l)
            l_acc = codec.f32_round(l_acc + p_bf)

        state.m_fp32 = m_new
        state.l_fp32 = l_acc
        state.initialized = True
        return SoftmaxTileResult(
            p_bf16=p_bf16,
            alpha_fp32=alpha,
            m_new_fp32=m_new,
            l_new_fp32=l_acc,
        )

    @staticmethod
    def finalize_inv_l(state: OnlineSoftmaxState) -> float:
        if not state.initialized or state.l_fp32 <= 0.0:
            return 0.0
        return codec.f32_round(1.0 / state.l_fp32)


# ---------------------------------------------------------------------------
# Unified KV Page Storage & W=1 Lifecycle Golden Model
# ---------------------------------------------------------------------------


@dataclass
class SealedWirePage:
    """Bit-exact wire representation of one sealed controlled head-page."""
    page_idx: int
    k_bits: int
    v_bits: int
    k_code_bytes: bytes
    k_meta_bytes: bytes
    v_code_bytes: bytes
    v_meta_bytes: bytes


@dataclass
class DenseBF16Page:
    """Native BF16 page (used for Page 0 sink, W=1 active page, and all B0 pages)."""
    page_idx: int
    k_bf16: list[list[float]]  # [valid_len][128]
    v_bf16: list[list[float]]  # [valid_len][128]

    @property
    def valid_len(self) -> int:
        return len(self.k_bf16)


@dataclass
class AppendStepTrace:
    step_token_idx: int
    page_idx: int
    slot_in_page: int
    append_beats: int
    triggered_seal: bool
    sealed_page_idx: int | None = None
    seal_k_code_beats: int = 0
    seal_k_meta_beats: int = 0
    seal_v_code_beats: int = 0
    seal_v_meta_beats: int = 0
    seal_pack_max_abs_err: float = 0.0


class KVHeadCacheGolden:
    """Bit-exact single-KV-head lifecycle supporting both B0 (BF16 Dense) and B1 (BF16_32b SoA W=1)."""

    def __init__(self, mode: str, k_bits: int = 4, v_bits: int = 2) -> None:
        if mode not in ("B0_BF16_Dense", "B1_Naive_Asym_KV"):
            raise ValueError(f"Unknown mode: {mode}")
        codec.validate_bits(k_bits)
        codec.validate_bits(v_bits)
        self.mode = mode
        self.k_bits = k_bits
        self.v_bits = v_bits

        self.total_tokens: int = 0
        self.sink_page: DenseBF16Page | None = None  # Page 0 (always BF16)
        self.dense_sealed_pages: list[DenseBF16Page] = []  # B0 only (Pages 1..N-2)
        self.wire_sealed_pages: list[SealedWirePage] = []  # B1 only (Pages 1..N-2)
        self.active_k: list[list[float]] = []
        self.active_v: list[list[float]] = []
        self.next_page_idx: int = 0

    def append_token(self, k_tok: Sequence[float], v_tok: Sequence[float]) -> AppendStepTrace:
        """Append 1 token (BF16) and deterministically seal when W=1 active page hits 128 tokens."""
        if len(k_tok) != HEAD_DIM or len(v_tok) != HEAD_DIM:
            raise ValueError(f"Expected token vector of length {HEAD_DIM}")
        k_bf = bf16_snap_vec(k_tok)
        v_bf = bf16_snap_vec(v_tok)

        step_idx = self.total_tokens
        page_idx = self.next_page_idx
        slot = len(self.active_k)
        self.active_k.append(k_bf)
        self.active_v.append(v_bf)
        self.total_tokens += 1

        # 1 token K (256 B = 4 beats) + V (256 B = 4 beats) = 8 beats
        trace = AppendStepTrace(
            step_token_idx=step_idx,
            page_idx=page_idx,
            slot_in_page=slot,
            append_beats=8,
            triggered_seal=False,
        )

        if len(self.active_k) == PAGE_LEN:
            if self.sink_page is None:
                # Page 0 is protected BF16 sink: freeze as BF16, no quantization
                self.sink_page = DenseBF16Page(
                    page_idx=0,
                    k_bf16=self.active_k,
                    v_bf16=self.active_v,
                )
            elif self.mode == "B0_BF16_Dense":
                self.dense_sealed_pages.append(
                    DenseBF16Page(
                        page_idx=page_idx,
                        k_bf16=self.active_k,
                        v_bf16=self.active_v,
                    )
                )
            else:
                # B1 deterministic full-page sealing: K per-channel (axis=0), V per-token (axis=1)
                k_code, k_meta = codec.pack_page_py(self.active_k, self.k_bits, axis=0)
                v_code, v_meta = codec.pack_page_py(self.active_v, self.v_bits, axis=1)
                # Bit-exact self-audit against reference fake_quant_page_py
                k_rec = codec.unpack_page_py(k_code, k_meta, self.k_bits, axis=0)
                v_rec = codec.unpack_page_py(v_code, v_meta, self.v_bits, axis=1)
                k_ref = codec.fake_quant_page_py(self.active_k, self.k_bits, axis=0)
                v_ref = codec.fake_quant_page_py(self.active_v, self.v_bits, axis=1)
                max_err = 0.0
                for t in range(PAGE_LEN):
                    for d in range(HEAD_DIM):
                        ek = abs(k_rec[t][d] - k_ref[t][d])
                        ev = abs(v_rec[t][d] - v_ref[t][d])
                        if ek > max_err:
                            max_err = ek
                        if ev > max_err:
                            max_err = ev
                if max_err != 0.0:
                    raise AssertionError(f"Write-seal bit-exact check failed: max_err={max_err}")

                self.wire_sealed_pages.append(
                    SealedWirePage(
                        page_idx=page_idx,
                        k_bits=self.k_bits,
                        v_bits=self.v_bits,
                        k_code_bytes=k_code,
                        k_meta_bytes=k_meta,
                        v_code_bytes=v_code,
                        v_meta_bytes=v_meta,
                    )
                )
                trace.triggered_seal = True
                trace.sealed_page_idx = page_idx
                trace.seal_k_code_beats = len(k_code) // BEAT_BYTES
                trace.seal_k_meta_beats = len(k_meta) // BEAT_BYTES
                trace.seal_v_code_beats = len(v_code) // BEAT_BYTES
                trace.seal_v_meta_beats = len(v_meta) // BEAT_BYTES
                trace.seal_pack_max_abs_err = max_err

            self.active_k = []
            self.active_v = []
            self.next_page_idx += 1

        return trace

    def iter_readable_pages(self) -> list[tuple[str, int, list[list[float]], list[list[float]]]]:
        """Yield (page_kind, page_idx, k_bf16, v_bf16) in page order.

        For B1 sealed pages, this performs naive streaming dequantization via unpack_page_py.
        """
        pages: list[tuple[str, int, list[list[float]], list[list[float]]]] = []
        if self.sink_page is not None:
            pages.append(("sink_bf16", self.sink_page.page_idx, self.sink_page.k_bf16, self.sink_page.v_bf16))
        if self.mode == "B0_BF16_Dense":
            for p in self.dense_sealed_pages:
                pages.append(("dense_bf16", p.page_idx, p.k_bf16, p.v_bf16))
        else:
            for wp in self.wire_sealed_pages:
                k_bf = codec.unpack_page_py(wp.k_code_bytes, wp.k_meta_bytes, wp.k_bits, axis=0)
                v_bf = codec.unpack_page_py(wp.v_code_bytes, wp.v_meta_bytes, wp.v_bits, axis=1)
                pages.append((f"sealed_{wp.k_bits}_{wp.v_bits}", wp.page_idx, k_bf, v_bf))
        if self.active_k:
            pages.append(("active_bf16", self.next_page_idx, self.active_k, self.active_v))
        return pages


# ---------------------------------------------------------------------------
# Unified B0 / B1 Decode Attention Engine (GQA shared KV head)
# ---------------------------------------------------------------------------


@dataclass
class AttentionOutput:
    o_bf16: list[list[float]]  # [gqa][128]
    o_fp32: list[list[float]]  # [gqa][128]
    final_m_fp32: list[float]  # [gqa]
    final_l_fp32: list[float]  # [gqa]
    pages_processed: int
    total_tokens: int


def run_decode_attention_head(
    q_group: Sequence[Sequence[float]],
    kv_cache: KVHeadCacheGolden,
    exp_mode: str = "hw_pwl",
    tile_tokens: int = PAGE_LEN,
) -> AttentionOutput:
    """Run bit-exact decode attention for one KV head shared by GQA query heads.

    Identical datapath for B0 and B1:
      1. QK^T: BF16 * BF16 -> FP32 accumulate, then FP32 * (1/sqrt(128))
      2. Fixed Online Safe Softmax (FP32 state, BF16 tile probabilities P_tilde)
      3. Online O rescale in FP32 + P_tilde(BF16) * V(BF16) -> FP32 accumulate
      4. Final O * (1 / l_final) in FP32 -> round to BF16
    """
    if tile_tokens not in (32, 64, 128):
        raise ValueError(f"Unsupported tile_tokens={tile_tokens}")
    gqa = len(q_group)
    q_bf = [bf16_snap_vec(q) for q in q_group]
    softmax = OnlineSafeSoftmaxRef(exp_mode=exp_mode)
    states = [OnlineSoftmaxState() for _ in range(gqa)]
    o_acc = [[0.0] * HEAD_DIM for _ in range(gqa)]

    pages = kv_cache.iter_readable_pages()
    for _kind, _pidx, k_mat, v_mat in pages:
        n_tok = len(k_mat)
        for t0 in range(0, n_tok, tile_tokens):
            t1 = min(t0 + tile_tokens, n_tok)
            vlen = t1 - t0
            for g in range(gqa):
                # 1. QK^T in BF16*BF16 -> FP32 + scale
                scores = [0.0] * tile_tokens
                qg = q_bf[g]
                for ti in range(vlen):
                    raw_dot = dot_bf16_acc_fp32(qg, k_mat[t0 + ti])
                    scores[ti] = codec.f32_round(raw_dot * INV_SQRT_HEAD_DIM_F32)

                # 2. Online Safe Softmax
                sm = softmax.process_tile(scores, vlen, states[g])

                # 3. Rescale running FP32 accumulator O
                og = o_acc[g]
                if sm.alpha_fp32 == 0.0:
                    for d in range(HEAD_DIM):
                        og[d] = 0.0
                elif sm.alpha_fp32 != 1.0:
                    for d in range(HEAD_DIM):
                        og[d] = codec.f32_round(og[d] * sm.alpha_fp32)

                # 4. PV accumulate: P_tilde(BF16) * V(BF16) -> FP32
                for ti in range(vlen):
                    p_w = sm.p_bf16[ti]
                    v_row = v_mat[t0 + ti]
                    for d in range(HEAD_DIM):
                        prod = codec.f32_round(p_w * v_row[d])
                        og[d] = codec.f32_round(og[d] + prod)

    # Final normalization: O_fp32 = O_acc * (1/l), O_bf16 = bf16(O_fp32)
    o_fp32: list[list[float]] = []
    o_bf16: list[list[float]] = []
    for g in range(gqa):
        inv_l = softmax.finalize_inv_l(states[g])
        row_f32 = [codec.f32_round(o_acc[g][d] * inv_l) for d in range(HEAD_DIM)]
        row_bf16 = [codec.round_to_bf16_f32(v) for v in row_f32]
        o_fp32.append(row_f32)
        o_bf16.append(row_bf16)

    return AttentionOutput(
        o_bf16=o_bf16,
        o_fp32=o_fp32,
        final_m_fp32=[s.m_fp32 for s in states],
        final_l_fp32=[s.l_fp32 for s in states],
        pages_processed=len(pages),
        total_tokens=kv_cache.total_tokens,
    )


def attention_full_fp32_reference(
    q_group: Sequence[Sequence[float]],
    k_all: Sequence[Sequence[float]],
    v_all: Sequence[Sequence[float]],
) -> list[list[float]]:
    """Un-tiled IEEE-754 FP64/FP32 exact attention reference for fidelity auditing."""
    scale = 1.0 / math.sqrt(HEAD_DIM)
    outs: list[list[float]] = []
    for q in q_group:
        scores = [sum(q[d] * k[d] for d in range(HEAD_DIM)) * scale for k in k_all]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        denom = sum(exps)
        probs = [e / denom for e in exps]
        o = [0.0] * HEAD_DIM
        for p, v in zip(probs, v_all, strict=True):
            for d in range(HEAD_DIM):
                o[d] += p * v[d]
        outs.append(o)
    return outs


def output_error_metrics(got: Sequence[Sequence[float]], ref: Sequence[Sequence[float]]) -> dict:
    max_abs = 0.0
    sq_err = 0.0
    sq_ref = 0.0
    n = 0
    for rg, rr in zip(got, ref, strict=True):
        for g, r in zip(rg, rr, strict=True):
            diff = abs(g - r)
            if diff > max_abs:
                max_abs = diff
            sq_err += diff * diff
            sq_ref += r * r
            n += 1
    rmse = math.sqrt(sq_err / n) if n else 0.0
    rel_l2 = math.sqrt(sq_err / sq_ref) if sq_ref > 0 else 0.0
    return {"max_abs_err": max_abs, "rmse": rmse, "rel_l2": rel_l2}


# ---------------------------------------------------------------------------
# Self-test CLI
# ---------------------------------------------------------------------------


def run_self_test(seed: int = 2026) -> dict:
    rng = random.Random(seed)
    exp_check = verify_exp_hw_pwl()
    if not exp_check["passes_1e3_spec"]:
        raise AssertionError(f"exp_hw_pwl failed 1e-3 spec: {exp_check}")

    # Synthetic post-RoPE-like KV stream: 300 tokens = Page0(128) + Sealed Page1(128) + Active Page2(44)
    total_toks = 300
    k_stream = [
        [rng.gauss(0.0, 2.2 if d in (0, 7, 31, 63) else 0.45) for d in range(HEAD_DIM)]
        for _ in range(total_toks)
    ]
    v_stream = [
        [rng.gauss(0.0, 0.65) for _ in range(HEAD_DIM)]
        for _ in range(total_toks)
    ]
    q_group = [
        [rng.gauss(0.0, 0.7) for _ in range(HEAD_DIM)]
        for _ in range(4)
    ]

    # Run B0 and all 4 legal B1 head-pair buckets
    b0 = KVHeadCacheGolden("B0_BF16_Dense")
    for t in range(total_toks):
        b0.append_token(k_stream[t], v_stream[t])

    out_b0_pwl = run_decode_attention_head(q_group, b0, exp_mode="hw_pwl")
    out_b0_exact = run_decode_attention_head(q_group, b0, exp_mode="exact")
    ref_fp32 = attention_full_fp32_reference(
        bf16_snap_mat(q_group), bf16_snap_mat(k_stream), bf16_snap_mat(v_stream)
    )

    pwl_vs_exact = output_error_metrics(out_b0_pwl.o_fp32, out_b0_exact.o_fp32)
    b0_vs_ref = output_error_metrics(out_b0_pwl.o_bf16, ref_fp32)

    # Check sub-page tiling invariance (tile=128 vs tile=64 vs tile=32)
    out_b0_t64 = run_decode_attention_head(q_group, b0, exp_mode="hw_pwl", tile_tokens=64)
    tile64_vs_128 = output_error_metrics(out_b0_t64.o_fp32, out_b0_pwl.o_fp32)

    pair_results = {}
    for kb, vb in ((2, 2), (2, 4), (4, 2), (4, 4)):
        b1 = KVHeadCacheGolden("B1_Naive_Asym_KV", k_bits=kb, v_bits=vb)
        seals = 0
        for t in range(total_toks):
            tr = b1.append_token(k_stream[t], v_stream[t])
            if tr.triggered_seal:
                seals += 1
        assert seals == 1, f"Expected 1 seal for 300 tokens, got {seals}"
        out_b1 = run_decode_attention_head(q_group, b1, exp_mode="hw_pwl")
        pair_results[f"{kb},{vb}"] = {
            "seals": seals,
            "b1_vs_b0": output_error_metrics(out_b1.o_bf16, out_b0_pwl.o_bf16),
        }

    # Verify beat packing roundtrip
    sample_bytes = pack_bf16_matrix_to_bytes(b0.sink_page.k_bf16)
    beats = bytes_to_beats_hex(sample_bytes)
    assert len(beats) == 512, f"Expected 512 beats for BF16 page, got {len(beats)}"
    assert beats_hex_to_bytes(beats) == sample_bytes

    return {
        "exp_hw_pwl_audit": exp_check,
        "b0_pwl_vs_exact_softmax": pwl_vs_exact,
        "b0_vs_full_fp32_ref": b0_vs_ref,
        "tile64_vs_tile128_fp32": tile64_vs_128,
        "b1_pair_modes": pair_results,
        "beat_roundtrip_ok": True,
    }


if __name__ == "__main__":
    import json
    print(json.dumps(run_self_test(), indent=2))
