"""Generate compact, deterministic, VCS-ready golden RTL test vectors for B0 & B1 baselines.

Produces 512-bit (64 B) little-endian $readmemh .hex files and JSON manifests under:
  hw-architecture/runs/baseline/vectors/

Suites:
  1. vec_01_write_seal      : All 4 (bits, axis) modes + constant 1e-8 clamp edge case (bit-exact 0.0)
  2. vec_02_softmax         : Multi-tile Online Safe Softmax (full 128-tok + masked partial 37-tok tile)
  3. vec_03_attn_b0_vs_b1   : End-to-end 1-KV-head attention across (2,2)/(2,4)/(4,2)/(4,4), GQA=4 & 7
  4. vec_04_cross_seal_step : Continuous 3-step decode crossing exact 128-token W=1 seal boundary
  5. vec_05_lut_descriptors : Exact 7-int BF16_32b SoA descriptors from frozen 5-model LUTs
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO_ROOT / "hw-architecture" / "model"
INTERFACE_DIR = REPO_ROOT / "interface"
for p in (str(MODEL_DIR), str(INTERFACE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import golden_model as gm  # noqa: E402
import kv_page_codec as codec  # noqa: E402

OUT_ROOT = REPO_ROOT / "hw-architecture" / "runs" / "baseline" / "vectors"
PROFILES_PATH = INTERFACE_DIR / "head_lut_profiles.json"


def write_hex_lines(path: Path, lines: list[str]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(lines) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_json(path: Path, obj: object) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def make_synthetic_page(rng: random.Random, rows: int, outlier_channels: tuple[int, ...]) -> list[list[float]]:
    return [
        [
            codec.round_to_bf16_f32(rng.gauss(0.0, 2.4 if d in outlier_channels else 0.45))
            for d in range(gm.HEAD_DIM)
        ]
        for _ in range(rows)
    ]


def gen_vec_01_write_seal(root: Path, rng: random.Random) -> dict:
    sub = root / "vec_01_write_seal"
    normal_page = make_synthetic_page(rng, gm.PAGE_LEN, (0, 17, 63, 127))
    const_page = [[codec.round_to_bf16_f32(3.25) for _ in range(gm.HEAD_DIM)] for _ in range(gm.PAGE_LEN)]

    cases = [
        ("k_2b_normal", normal_page, 2, 0),
        ("k_4b_normal", normal_page, 4, 0),
        ("v_2b_normal", normal_page, 2, 1),
        ("v_4b_normal", normal_page, 4, 1),
        ("k_2b_const_clamp", const_page, 2, 0),
        ("v_4b_const_clamp", const_page, 4, 1),
    ]
    report = {}
    for name, page, bits, axis in cases:
        cdir = sub / name
        in_bytes = gm.pack_bf16_matrix_to_bytes(page)
        code_bytes, meta_bytes = codec.pack_page_py(page, bits, axis)
        rec = codec.unpack_page_py(code_bytes, meta_bytes, bits, axis)
        ref = codec.fake_quant_page_py(page, bits, axis)
        max_err = max(abs(rec[t][d] - ref[t][d]) for t in range(gm.PAGE_LEN) for d in range(gm.HEAD_DIM))
        assert max_err == 0.0, f"{name}: max_err={max_err}"

        in_beats = gm.bytes_to_beats_hex(in_bytes)
        code_beats = gm.bytes_to_beats_hex(code_bytes)
        meta_beats = gm.bytes_to_beats_hex(meta_bytes)
        assert gm.beats_hex_to_bytes(code_beats) == code_bytes
        assert gm.beats_hex_to_bytes(meta_beats) == meta_bytes

        h_in = write_hex_lines(cdir / "in_bf16_beats.hex", in_beats)
        h_code = write_hex_lines(cdir / "gold_code_beats.hex", code_beats)
        h_meta = write_hex_lines(cdir / "gold_meta_beats.hex", meta_beats)
        meta = {
            "case": name,
            "bits": bits,
            "axis": "channel_K" if axis == 0 else "token_V",
            "in_beats": len(in_beats),
            "code_beats": len(code_beats),
            "meta_beats": len(meta_beats),
            "pack_unpack_max_abs_err": max_err,
            "sha256": {"in": h_in, "code": h_code, "meta": h_meta},
        }
        write_json(cdir / "meta.json", meta)
        report[name] = meta
    return report


def gen_vec_02_softmax(root: Path, rng: random.Random) -> dict:
    sub = root / "vec_02_softmax"
    sm_pwl = gm.OnlineSafeSoftmaxRef("hw_pwl")
    sm_exact = gm.OnlineSafeSoftmaxRef("exact")
    st_pwl = gm.OnlineSoftmaxState()
    st_exact = gm.OnlineSoftmaxState()

    # 3 tiles: tile0 full (128, sink spike), tile1 full (128, higher max), tile2 partial W=1 (valid_len=37)
    tile_specs = [
        ("tile0_full_128", 128, 3.0),
        ("tile1_full_128_newmax", 128, 5.5),
        ("tile2_partial_37_masked", 37, 2.0),
    ]
    tiles_out = []
    max_p_abs_err = 0.0
    for tname, vlen, peak_boost in tile_specs:
        scores = [codec.f32_round(rng.gauss(0.0, 1.8)) for _ in range(gm.PAGE_LEN)]
        scores[0] = codec.f32_round(scores[0] + peak_boost)
        # Put large garbage values beyond valid_len to ensure RTL valid_mask strictly ignores them
        for i in range(vlen, gm.PAGE_LEN):
            scores[i] = codec.f32_round(999.0)

        r_pwl = sm_pwl.process_tile(scores, vlen, st_pwl)
        r_ex = sm_exact.process_tile(scores, vlen, st_exact)
        for i in range(gm.PAGE_LEN):
            if i >= vlen:
                assert r_pwl.p_bf16[i] == 0.0
            err = abs(r_pwl.p_bf16[i] - r_ex.p_bf16[i])
            if err > max_p_abs_err:
                max_p_abs_err = err

        tiles_out.append({
            "name": tname,
            "valid_len": vlen,
            "scores_fp32_u32_hex": [f"{gm.f32_to_u32(s):08x}" for s in scores],
            "gold_p_bf16_u16_hex": [f"{codec.f32_to_bf16_bits(p):04x}" for p in r_pwl.p_bf16],
            "gold_alpha_u32_hex": f"{gm.f32_to_u32(r_pwl.alpha_fp32):08x}",
            "gold_m_new_u32_hex": f"{gm.f32_to_u32(r_pwl.m_new_fp32):08x}",
            "gold_l_new_u32_hex": f"{gm.f32_to_u32(r_pwl.l_new_fp32):08x}",
        })

    inv_l_pwl = sm_pwl.finalize_inv_l(st_pwl)
    inv_l_ex = sm_exact.finalize_inv_l(st_exact)
    payload = {
        "exp_mode": "base2_shift_lut64_pwl",
        "exp_lut_audit": gm.verify_exp_hw_pwl(),
        "tiles": tiles_out,
        "gold_final_inv_l_u32_hex": f"{gm.f32_to_u32(inv_l_pwl):08x}",
        "inv_l_rel_err_vs_exact": abs(inv_l_pwl - inv_l_ex) / inv_l_ex,
        "max_p_bf16_abs_err_vs_exact": max_p_abs_err,
    }
    h = write_json(sub / "softmax_vectors.json", payload)
    return {
        "file": "vec_02_softmax/softmax_vectors.json",
        "sha256": h,
        "inv_l_rel_err_vs_exact": payload["inv_l_rel_err_vs_exact"],
        "max_p_bf16_abs_err_vs_exact": max_p_abs_err,
    }


def gen_vec_03_attn_b0_vs_b1(root: Path, rng: random.Random) -> dict:
    sub = root / "vec_03_attn_b0_vs_b1"
    # 300 tokens = Page0 (128 sink BF16) + Page1 (128 sealed) + Page2 (44 active W=1 BF16)
    total_toks = 300
    k_stream = make_synthetic_page(rng, total_toks, (0, 11, 47, 99))
    v_stream = make_synthetic_page(rng, total_toks, ())
    q_7 = make_synthetic_page(rng, 7, ())

    # Save shared BF16 Page0 & Active Page2 & Q beats once
    p0_k_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(k_stream[:128]))
    p0_v_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(v_stream[:128]))
    p1_k_bf16_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(k_stream[128:256]))
    p1_v_bf16_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(v_stream[128:256]))
    # Pad active page (44 tokens) to 44*4 = 176 beats (exact 64B multiple per token!)
    act_k_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(k_stream[256:]))
    act_v_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(v_stream[256:]))
    q7_beats = gm.bytes_to_beats_hex(gm.pack_bf16_matrix_to_bytes(q_7))

    shared_dir = sub / "shared_inputs"
    write_hex_lines(shared_dir / "q7_bf16_beats.hex", q7_beats)
    write_hex_lines(shared_dir / "page0_sink_k_beats.hex", p0_k_beats)
    write_hex_lines(shared_dir / "page0_sink_v_beats.hex", p0_v_beats)
    write_hex_lines(shared_dir / "page1_b0_dense_k_beats.hex", p1_k_bf16_beats)
    write_hex_lines(shared_dir / "page1_b0_dense_v_beats.hex", p1_v_bf16_beats)
    write_hex_lines(shared_dir / "page2_active44_k_beats.hex", act_k_beats)
    write_hex_lines(shared_dir / "page2_active44_v_beats.hex", act_v_beats)

    configs = [
        ("gqa4_pair22", 4, 2, 2),
        ("gqa4_pair24", 4, 2, 4),
        ("gqa4_pair42", 4, 4, 2),
        ("gqa4_pair44", 4, 4, 4),
        ("gqa5_pair42", 5, 4, 2),
        ("gqa7_pair42", 7, 4, 2),
    ]
    report = {}
    for cname, gqa, kb, vb in configs:
        cdir = sub / cname
        q_sub = q_7[:gqa]
        b0 = gm.KVHeadCacheGolden("B0_BF16_Dense")
        b1 = gm.KVHeadCacheGolden("B1_Naive_Asym_KV", k_bits=kb, v_bits=vb)
        for t in range(total_toks):
            b0.append_token(k_stream[t], v_stream[t])
            b1.append_token(k_stream[t], v_stream[t])

        out_b0 = gm.run_decode_attention_head(q_sub, b0, exp_mode="hw_pwl")
        out_b1 = gm.run_decode_attention_head(q_sub, b1, exp_mode="hw_pwl")
        wp = b1.wire_sealed_pages[0]

        write_hex_lines(cdir / "page1_b1_k_code_beats.hex", gm.bytes_to_beats_hex(wp.k_code_bytes))
        write_hex_lines(cdir / "page1_b1_k_meta_beats.hex", gm.bytes_to_beats_hex(wp.k_meta_bytes))
        write_hex_lines(cdir / "page1_b1_v_code_beats.hex", gm.bytes_to_beats_hex(wp.v_code_bytes))
        write_hex_lines(cdir / "page1_b1_v_meta_beats.hex", gm.bytes_to_beats_hex(wp.v_meta_bytes))

        gold = {
            "case": cname,
            "gqa": gqa,
            "k_bits": kb,
            "v_bits": vb,
            "total_tokens": total_toks,
            "pages": {"sink": 128, "sealed": 128, "active": 44},
            "b0_o_bf16_u16_hex": [[f"{codec.f32_to_bf16_bits(v):04x}" for v in row] for row in out_b0.o_bf16],
            "b1_o_bf16_u16_hex": [[f"{codec.f32_to_bf16_bits(v):04x}" for v in row] for row in out_b1.o_bf16],
            "b0_o_fp32_u32_hex": [[f"{gm.f32_to_u32(v):08x}" for v in row] for row in out_b0.o_fp32],
            "b1_o_fp32_u32_hex": [[f"{gm.f32_to_u32(v):08x}" for v in row] for row in out_b1.o_fp32],
            "b1_vs_b0_err": gm.output_error_metrics(out_b1.o_bf16, out_b0.o_bf16),
        }
        h = write_json(cdir / "golden_outputs.json", gold)
        report[cname] = {
            "gqa": gqa,
            "pair": [kb, vb],
            "b1_vs_b0_rel_l2": round(gold["b1_vs_b0_err"]["rel_l2"], 4),
            "sha256": h,
        }
    return report


def gen_vec_04_cross_seal_step(root: Path, rng: random.Random) -> dict:
    """Continuous 3-step decode across exact 128-token W=1 seal boundary (L=255 -> 256 -> 257)."""
    sub = root / "vec_04_cross_seal_step"
    k_stream = make_synthetic_page(rng, 257, (3, 29, 71))
    v_stream = make_synthetic_page(rng, 257, ())
    q_steps = [make_synthetic_page(rng, 4, ()) for _ in range(3)]

    b1 = gm.KVHeadCacheGolden("B1_Naive_Asym_KV", k_bits=4, v_bits=2)
    # Preload first 254 tokens (Page0 sink 128 + Page1 active 126 tokens)
    for t in range(254):
        tr = b1.append_token(k_stream[t], v_stream[t])
        assert not tr.triggered_seal

    steps_meta = []
    for step_i, tok_idx in enumerate((254, 255, 256)):
        tr = b1.append_token(k_stream[tok_idx], v_stream[tok_idx])
        out = gm.run_decode_attention_head(q_steps[step_i], b1, exp_mode="hw_pwl")
        if tr.triggered_seal:
            wp = b1.wire_sealed_pages[-1]
            write_hex_lines(sub / "sealed_page1_k_code_beats.hex", gm.bytes_to_beats_hex(wp.k_code_bytes))
            write_hex_lines(sub / "sealed_page1_k_meta_beats.hex", gm.bytes_to_beats_hex(wp.k_meta_bytes))
            write_hex_lines(sub / "sealed_page1_v_code_beats.hex", gm.bytes_to_beats_hex(wp.v_code_bytes))
            write_hex_lines(sub / "sealed_page1_v_meta_beats.hex", gm.bytes_to_beats_hex(wp.v_meta_bytes))
        steps_meta.append({
            "decode_step": step_i,
            "total_tokens_after_append": b1.total_tokens,
            "append_beats": tr.append_beats,
            "triggered_seal": tr.triggered_seal,
            "sealed_page_idx": tr.sealed_page_idx,
            "seal_write_beats_total": (
                tr.seal_k_code_beats + tr.seal_k_meta_beats + tr.seal_v_code_beats + tr.seal_v_meta_beats
            ),
            "seal_pack_max_abs_err": tr.seal_pack_max_abs_err,
            "o_bf16_u16_hex": [[f"{codec.f32_to_bf16_bits(v):04x}" for v in row] for row in out.o_bf16],
        })

    assert steps_meta[0]["triggered_seal"] is False
    assert steps_meta[1]["triggered_seal"] is True
    assert steps_meta[1]["seal_write_beats_total"] == 208  # (4,2): 136 + 72 beats
    assert steps_meta[2]["triggered_seal"] is False

    h = write_json(sub / "cross_seal_trace.json", {"k_bits": 4, "v_bits": 2, "steps": steps_meta})
    return {
        "file": "vec_04_cross_seal_step/cross_seal_trace.json",
        "sha256": h,
        "seal_triggered_at_tokens": 256,
        "seal_write_beats": 208,
    }


def gen_vec_05_lut_descriptors(root: Path) -> dict:
    """Export exact 7-int BF16_32b SoA descriptors for representative layers of all 5 frozen models."""
    sub = root / "vec_05_lut_descriptors"
    profiles = json.loads(PROFILES_PATH.read_text(encoding="utf-8"))
    out = {}
    for mk, mv in profiles["models"].items():
        L, _, H = mv["spec"]["shape"]
        alloc = mv["allocation"]
        st_u = alloc["NLGN_Unverified"]
        perm_u = alloc["NLGN_Unverified_physical_to_logical"]
        pairs_u = codec.decode_physical_pairs(st_u, perm_u, L, H)

        # Pick Layer 0 and the layer with the highest (4,2) count
        worst_l = max(range(L), key=lambda l: sum(1 for p in pairs_u[l] if p == (4, 2)))
        selected = sorted({0, worst_l})
        model_layers = {}
        for l_idx in selected:
            desc = codec.build_soa_descriptors(pairs_u[l_idx], total_page_rows=128)
            model_layers[f"layer_{l_idx}"] = {
                "physical_to_logical": perm_u[l_idx],
                "physical_pairs": [list(p) for p in pairs_u[l_idx]],
                "soa_128pages": desc,
            }
        out[mk] = {
            "name": mv["spec"]["name"],
            "layers": L,
            "h_kv": H,
            "gqa": mv["spec"]["GQA"],
            "selected_layers": model_layers,
        }
    h = write_json(sub / "soa_descriptors_5models.json", out)
    return {"file": "vec_05_lut_descriptors/soa_descriptors_5models.json", "sha256": h}


def main() -> None:
    rng = random.Random(2026)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": 2026,
        "beat_bytes": gm.BEAT_BYTES,
        "suites": {
            "vec_01_write_seal": gen_vec_01_write_seal(OUT_ROOT, rng),
            "vec_02_softmax": gen_vec_02_softmax(OUT_ROOT, rng),
            "vec_03_attn_b0_vs_b1": gen_vec_03_attn_b0_vs_b1(OUT_ROOT, rng),
            "vec_04_cross_seal_step": gen_vec_04_cross_seal_step(OUT_ROOT, rng),
            "vec_05_lut_descriptors": gen_vec_05_lut_descriptors(OUT_ROOT),
        },
    }
    write_json(OUT_ROOT / "manifest.json", manifest)
    print(json.dumps(manifest["suites"]["vec_02_softmax"], indent=2))
    print(json.dumps(manifest["suites"]["vec_03_attn_b0_vs_b1"], indent=2))
    print(json.dumps(manifest["suites"]["vec_04_cross_seal_step"], indent=2))
    print("Manifest written to:", OUT_ROOT / "manifest.json")


if __name__ == "__main__":
    main()
