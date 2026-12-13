"""CPU-only exporter. The four *-val.json files contain the frozen Dev_Val slice."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

import yaml


MAIN = ("qwen", "llama", "mistral", "qwen3")
EXTRA = "qwen25_14b"
BUDGET = "3.000"
U, S = "Unconstrained", "Shared_PA"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def field(text, key):
    """Decode only the selected object in a JSON archive."""
    start = text.index(":", text.index(json.dumps(key))) + 1
    return json.JSONDecoder().raw_decode(text[start:].lstrip())[0]


def checked_table(frozen, scores, layers, heads, k):
    # EXP-12 B3 ranks individual slots for U and K/V pairs for S.
    slots = 2 * layers * heads
    bases = range(0, slots, 2 * heads)
    us = set(sorted(range(slots), key=lambda i: (-scores[i], i))[:k])
    keys = [base + h for base in bases for h in range(heads)]
    top = sorted(keys, key=lambda i: (-(scores[i] + scores[i+heads]), i))[:k//2]
    ss = set(top) | {i+heads for i in top}
    table, checks = {}, {}
    for method, name, selected in ((U, "NLGN_Unverified", us), (S, S, ss)):
        state = table[name] = frozen[name]
        perm = name + "_physical_to_logical"
        table[perm] = frozen[perm]
        diff = sum(v != (3 if i in selected else 0) for i, v in enumerate(state))
        order = [sorted(range(heads), key=lambda h: (state[b+h], state[b+heads+h], h))
                 for b in bases]
        if len(state) != slots or len(scores) != slots or diff or table[perm] != order:
            raise ValueError(f"Frozen {method} layout differs from B3")
        checks[method] = dict(slots=slots, high_slots=k, slot_diff=diff)
    return {BUDGET: table}, checks


def prepare(root, output, paths_out=None, val_dir=None, paths_in=None):
    started = datetime.now(timezone.utc).isoformat()
    def archive(n):
        d, = Path(root).glob(f"EXP-{n}_*")
        return d / "out" if (d / "out").is_dir() else d

    r12, r14 = archive(12), archive(14)
    val_dir = Path(val_dir) if val_dir else (r14.parent if r14.name == "out" else r14)
    cfg = yaml.safe_load((r14 / "config.yaml").read_text(encoding="utf8"))
    if cfg["test_split_touched"] or cfg["split"] != "EXP-11 Dev_Val PG-19":
        raise ValueError("Expected frozen Dev_Val export")
    # The B3 config stores the scores and slot counts. No B3 sample files are opened.
    raw = (r12 / "config.yaml").read_text(encoding="utf8")
    specs = field(raw, "models")
    scores = field(raw, "NLGN_Unverified_scores")
    counts = field(raw[raw.index('"NLGN_Unverified_scores"'):], "byte_tables")
    extra = read(r12 / "luts.json")["models"][EXTRA]
    raw = (r14 / "metrics.json").read_text(encoding="utf8")
    b1 = field(raw, "module_b1_b2_live_quality")
    b3 = field(raw, "module_b3_interleaved_decode_latency")
    paths = {m: specs[m]["path"] for m in (*MAIN, EXTRA)}
    if paths_in:
        paths.update(read(paths_in))
    tok = [read(Path(paths[m]) / "tokenizer.json") for m in ("qwen", EXTRA)]
    for key in ("model", "added_tokens", "normalizer", "pre_tokenizer", "post_processor", "decoder"):
        if tok[0][key] != tok[1][key]:
            raise ValueError(f"Qwen tokenizer mismatch in {key}")

    bundle = dict(models={}, allocation={}, slot_check={}, books={}, references={},
                  split=cfg["split"], test_split_touched=False, tokenizer_match=True,
                  vocab_size=len(tok[0]["model"]["vocab"]), budget=BUDGET,
                  lut_source="EXP-12 B3 NLGN_Unverified, four books x R=8, W=1. "
                             "Frozen main-model layouts from EXP-14, 14B from EXP-12 LUTs.",
                  prepare_start_utc=started)
    for m in (*MAIN, EXTRA):
        spec = dict(specs[m])
        spec.pop("path")
        spec["repo_id"] = {"llama": "meta-llama/Llama-3.1-8B-Instruct",
                           "qwen": "Qwen/Qwen2.5-7B-Instruct"}.get(m, spec["name"])
        bundle["models"][m] = spec
        layers, _, heads = spec["shape"]
        frozen = (extra if m == EXTRA else cfg["allocation"][m])[BUDGET]
        k = counts[m]["30"][BUDGET]["W1"]["k"]
        bundle["allocation"][m], bundle["slot_check"][m] = checked_table(
            frozen, scores[m], layers, heads, k)
        if m == EXTRA:
            bundle["books"][m] = bundle["books"]["qwen"]
            continue
        books = field((val_dir / f"{m}-val.json").read_text(encoding="utf8"), "books")
        rows = b1[m]["16384"]["B1_per_book"]
        ids = [b["id"] for b in books]
        if (len(books) != 16 or ids != cfg["ids"][m] or ids != [r["id"] for r in rows]
                or any(len(b["ids"]) != 16384 for b in books)):
            raise ValueError(f"{m} Dev_Val mismatch")
        bundle["books"][m] = books
        low = {}
        for cell in ("4096/1", "4096/4", "16384/1"):
            scans = b3[m][cell]["tuning"]
            low[cell] = {a: next(v["median_ms"] for v in scans[a]["scan"]
                                 if v["PPS"] == 1 and v["mode"] == a+"_HoistedLUT") for a in (U, S)}
        bundle["references"][m] = dict(kld={a: rows[0][a]["KLD"] for a in (U, S)},
                                        kld_pps={a: s["best"]["PPS"] for a, s in
                                                 b3[m]["16384/1"]["tuning"].items()},
                                        hoisted_pps1_ms=low)
    bundle["prepare_end_utc"] = datetime.now(timezone.utc).isoformat()
    data = json.dumps(bundle, separators=(",", ":"), allow_nan=False).encode("utf8")
    if len(data) >= 50_000_000:
        raise ValueError("Bundle must be under 50 MB")
    Path(output).write_bytes(data)
    if paths_out:
        Path(paths_out).write_text(json.dumps(paths), encoding="utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"), help="archive or lab workspace")
    p.add_argument("--val-dir", type=Path)
    p.add_argument("--output", type=Path, default=Path("exp15_bundle.json"))
    p.add_argument("--paths-in", type=Path)
    p.add_argument("--paths-out", type=Path)
    prepare(**vars(p.parse_args()))
