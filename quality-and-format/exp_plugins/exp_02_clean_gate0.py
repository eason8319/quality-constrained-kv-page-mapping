"""EXP-02. CLI stages: self-check, gate, A, B, merge. All scratch stays in --work."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import re
import statistics
import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache


PAGE, PREFIX, UNITS = 128, 3840, 6272
GRID = (28, 2, 4, 28)  # layer, K/V, head, page minus one
FORMATS = {"C0": (2, 128, 4608), "C_b": (4, 128, 8704), "C_g": (2, 32, 6144)}
AXES = {"1A_b": ("C_b", 627), "1B_g": ("C_g", 1673)}
SLOTS = {"1A_b": {"I0_layer": 6, "I0_head": 22},
         "1B_g": {"I0_layer": 15, "I0_head": 60}}
METHODS = ("I0_layer", "I0_head", "I*_R1", "I*_R5")
KEYS = "AMBER BIRCH CEDAR DELTA EMBER FROST GLASS HAZEL IVORY JADE KOALA LEMON MAPLE NORTH OLIVE PEARL QUARTZ RAVEN SOLAR TIGER UMBER VIOLET WILLOW XENON YARROW ZEBRA ACORN BROOK".split()
HEADER = "<|im_start|>user\n"
NEEDLE = "\nThe secret code for {key} is {value}.\n"
QUERY = "\nRetrieve the 7-digit secret codes for {k1}, {k2}, {k3}, and {k4} in that exact order. Output ONLY the four 7-digit numbers separated by single spaces on one line.<|im_end|>\n<|im_start|>assistant\n"
EOS = set()


def dump(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text())


def check_splits(source):
    ids = []
    assert set(source["splits"]) == {"A", "B"}
    for task, parts in source["splits"].items():
        assert {k: len(v) for k, v in parts.items()} == {"Dev/Cal": 16, "Dev/Val": 16, "Test": 64}
        for part, docs in parts.items():
            ids.extend(docs)
            if part != "Test":
                assert [s["id"] for s in source["samples"][task][part]] == docs
    assert len(ids) == len(set(ids)) == 192
    assert all(re.fullmatch(r"train/\d+\.txt", doc) for doc in ids)


def assignments(source):
    rng, result = random.Random(42), {}
    for part in ("Dev/Cal", "Dev/Val"):
        for doc in source["splits"]["B"][part]:
            keys = rng.sample(KEYS, len(KEYS))
            values = list(map(str, rng.sample(range(1000000, 10000000), 28)))
            targets = rng.sample(KEYS, 4)
            pages = [keys.index(k) + 1 for k in targets]
            result[doc] = dict(keys=keys, values=values, targets=targets, needle_pages=pages,
                               expected=[values[p - 1] for p in pages])
    return result


def make_inputs(tokenizer, task, meta, source_root, specs):
    encode = lambda s: tokenizer.encode(s, add_special_tokens=False)
    full = encode((source_root / "books" / Path(meta["id"]).name).read_bytes().decode("utf-8"))
    start = meta["start_token"]
    assert isinstance(start, int) and start >= 0
    meta = dict(id=meta["id"], start_token=start)
    if task == "A":
        assert start + 4096 <= len(full)
        prefix, query, labels = full[start:start + PREFIX], [], full[start + PREFIX:start + 4096]
        expected = None
    else:
        header = encode(HEADER)
        assert start + PREFIX - len(header) <= len(full)
        prefix = header + full[start:start + PREFIX - len(header)]
        spec = specs[meta["id"]]
        for page, (key, value) in enumerate(zip(spec["keys"], spec["values"]), 1):
            needle = encode(NEEDLE.format(key=key, value=value))
            assert len(needle) <= PAGE
            left = page * PAGE + (PAGE - len(needle)) // 2
            prefix[left:left + len(needle)] = needle
            assert prefix[left:left + len(needle)] == needle
        query = encode(QUERY.format(**dict(zip(("k1", "k2", "k3", "k4"), spec["targets"]))))
        expected = spec["expected"]
        labels = encode(" ".join(expected))
        meta["needle_pages"] = spec["needle_pages"]
        assert len(set(spec["keys"])) == len(set(spec["values"])) == 28
        assert len(set(meta["needle_pages"])) == 4
        assert prefix[:len(header)] == header
    assert len(prefix) == PREFIX and labels and (task == "B" or len(labels) == 256)
    return meta, prefix, query, labels, expected


def quantize(x, name, kv):
    bits, group, _ = FORMATS[name]
    y = x.transpose(-1, -2) if kv == 0 else x
    groups = y.float().reshape(*y.shape[:-1], PAGE // group, group)
    lo = groups.amin(-1, keepdim=True)
    scale = ((groups.amax(-1, keepdim=True) - lo) / (2 ** bits - 1)).clamp_min(1e-8)
    dq = (((groups - lo) / scale).round().clamp(0, 2 ** bits - 1) * scale + lo).reshape(y.shape).to(x.dtype)
    return dq.transpose(-1, -2) if kv == 0 else dq


def variants(fp, name):
    result = fp.clone()
    for layer in range(28):
        for kv in range(2):
            result[layer, kv, :, 1:29] = quantize(fp[layer, kv, :, 1:29], name, kv)
    assert torch.equal(result[:, :, :, [0, 29]], fp[:, :, :, [0, 29]])
    return result


def cache(x):
    layers = x.reshape(28, 2, 1, 4, PREFIX, PAGE)
    return DynamicCache([(k, v) for k, v in layers.unbind(0)])


def suffix_logits(model, x, sample):
    hidden = model.model(input_ids=sample["teacher_input"], past_key_values=cache(x),
                         use_cache=True).last_hidden_state
    if sample["query_len"]:
        return model.lm_head(hidden[:, sample["query_len"] - 1:])[0].float()
    # Preserve EXP-01's cache-fork convention for the first suffix target.
    return torch.cat((sample["prefix_logit"], model.lm_head(hidden)[0].float()), dim=0)


@torch.no_grad()
def prepare(model, tokenizer, task, meta, source_root, specs):
    meta, prefix, query, labels, expected = make_inputs(tokenizer, task, meta, source_root, specs)
    tokens = lambda seq: torch.tensor([seq], dtype=torch.long, device="cuda")
    out = model.model(input_ids=tokens(prefix), use_cache=True)
    fp = torch.stack([torch.stack([layer.keys[0], layer.values[0]]) for layer in out.past_key_values.layers])
    fp = fp.reshape(28, 2, 4, 30, PAGE, PAGE)
    sample = dict(meta=meta, prefix_logit=model.lm_head(out.last_hidden_state[:, -1]).float(),
                  query_len=len(query), query=tokens(query), labels=tokens(labels)[0], expected=expected,
                  teacher_input=tokens(query + labels[:-1]))
    del out
    sample["ref"] = suffix_logits(model, fp, sample).log_softmax(-1).cpu()
    sample["fp"] = fp.cpu()
    return sample


def grade(decoded, expected):
    line = next((line for line in decoded.splitlines() if line.strip()), "")
    predicted = re.findall(r"\d+", line)
    return dict(Ordered_EM=float(predicted == expected),
                Needle_Recall=sum(value in predicted for value in expected) / 4,
                decoded=line, extracted=predicted, expected=expected)


@torch.no_grad()
def retrieval(model, tokenizer, x, sample):
    state, ids, answer = cache(x), sample["query"], []
    stop = "max_new_tokens"
    for _ in range(48):
        hidden = model.model(input_ids=ids, past_key_values=state, use_cache=True).last_hidden_state
        ids = model.lm_head(hidden[:, -1:]).argmax(-1)
        token = ids.item()
        if token in EOS:
            stop = "eos"
            break
        answer.append(token)
        if "\n" in tokenizer.decode(answer, skip_special_tokens=True):
            stop = "newline"
            break
    return dict(**grade(tokenizer.decode(answer, skip_special_tokens=True), sample["expected"]),
                stop_reason=stop, generated_tokens=len(answer))


def quality(logp, ref, labels, task):
    kl = (ref.exp() * (ref - logp)).sum(-1)
    if task == "B":
        loss = kl.mean()
        row = {"KLD": loss.item()}
    else:
        assert len(kl) == len(labels) == 256
        nll = -logp.detach().gather(-1, labels[:, None])[:, 0]
        loss = kl[:128].mean()
        row = {name: dict(KLD=kl[span].mean().item(), PPL=math.exp(nll[span].mean().item()))
               for name, span in (("in_suffix", slice(0, 128)), ("held_out", slice(128, 256)))}
    return loss, row


def unsigned_score(gradient, base, target, fp, delta_bytes):
    # Keep all reductions and absolute-value arithmetic in FP32; do not clamp the difference.
    return torch.stack([
        (g[:, :, 1:29].float().abs() *
         ((b[:, :, 1:29].float() - f[:, :, 1:29].float()).abs() -
          (t[:, :, 1:29].float() - f[:, :, 1:29].float()).abs())).sum((-1, -2))
        for g, b, t, f in zip(gradient, base, target, fp)
    ]).cpu() / delta_bytes


class Branch:
    def __init__(self, model, tokenizer, sample, target):
        self.model, self.tokenizer, self.sample = model, tokenizer, sample
        self.fp, self.ref = sample["fp"].to("cuda"), sample["ref"].to("cuda")
        self.base, self.target = variants(self.fp, "C0"), variants(self.fp, target)
        self.delta_bytes = FORMATS[target][2] - FORMATS["C0"][2]

    def evaluate(self, mask=None, *, grad=False, metrics=True, anchor=None):
        if anchor is not None:
            x = {"FP16": self.fp, "C0": self.base, "target": self.target}[anchor]
        else:
            active = torch.nn.functional.pad(mask.to("cuda"), (1, 1))
            x = torch.where(active[..., None, None], self.target, self.base)
        x = x.detach().requires_grad_(grad)
        with torch.set_grad_enabled(grad):
            logp = suffix_logits(self.model, x, self.sample).log_softmax(-1)
            task = "B" if self.sample["query_len"] else "A"
            loss, row = quality(logp, self.ref, self.sample["labels"], task)
            assert torch.isfinite(loss)
            scores = None
            if grad:
                gradient, = torch.autograd.grad(loss, x)
                scores = unsigned_score(gradient, self.base, self.target, self.fp, self.delta_bytes)
                assert scores.shape == GRID and scores.dtype == torch.float32 and scores.isfinite().all()
        if metrics and task == "B":
            row.update(retrieval(self.model, self.tokenizer, x.detach(), self.sample))
        return row, scores


def blank():
    return torch.zeros(GRID, dtype=torch.bool)


def upgrade(mask, scores, method, axis, round_number, rounds):
    if method == "I0_layer":
        rank, used = scores.mean((2, 3)), mask[:, :, 0, 0]
    elif method == "I0_head":
        rank, used = scores.mean(3), mask[:, :, :, 0]
    else:
        rank, used = scores, mask
    slots = SLOTS[axis][method] if method in SLOTS[axis] else AXES[axis][1]
    cumulative = (2 * slots * round_number + rounds) // (2 * rounds)
    needed = cumulative - int(used.sum())
    assert 0 <= needed <= used.numel() - int(used.sum())
    order = rank.masked_fill(used, -torch.inf).reshape(-1).argsort(descending=True, stable=True)
    new = used.contiguous().clone().flatten()
    new[order[:needed]] = True
    new = new.reshape(used.shape + (1,) * (4 - used.ndim)).expand(GRID).clone()
    assert int(new.sum()) == cumulative * (UNITS // used.numel()) and (new | mask).equal(new)
    return new


def summarize(rows):
    result = {}
    for key in rows[0]:
        if key in ("in_suffix", "held_out"):
            result[key] = summarize([r[key] for r in rows])
        elif key in ("KLD", "PPL", "Ordered_EM", "Needle_Recall"):
            values = [row[key] for row in rows]
            assert all(math.isfinite(v) for v in values)
            result[key] = dict(mean=statistics.fmean(values), std=statistics.pstdev(values),
                               median=statistics.median(values))
    return result


def bpe(count, target):
    return 2.25 + count / UNITS * (FORMATS[target][2] - 4608) * 8 / (PAGE * PAGE)


def train_lut(model, tokenizer, cal, axis, method):
    target, _ = AXES[axis]
    masks = [blank()]
    for r in range(1, 6):
        scores = torch.zeros(GRID, dtype=torch.float32)
        for sample in cal:
            branch = Branch(model, tokenizer, sample, target)
            scores += branch.evaluate(masks[-1], grad=True, metrics=False)[1]
            del branch
        masks.append(upgrade(masks[-1], scores / len(cal), method, axis, r, 5))
        print("calibration", axis, method, r, flush=True)
    rows = []
    for sample in cal:
        branch = Branch(model, tokenizer, sample, target)
        row, _ = branch.evaluate(masks[-1], metrics=False)
        rows.append(dict(id=sample["meta"]["id"], **row))
        del branch
    return masks, rows


def composition(masks):
    counts = torch.stack(masks).sum(0)
    total = int(counts.sum())
    by_layer, by_page = counts.sum((1, 2, 3)).tolist(), counts.sum((0, 1, 2))
    return dict(K_ratio=int(counts[:, 0].sum()) / total, V_ratio=int(counts[:, 1].sum()) / total,
                top5_layers=Counter(dict(enumerate(by_layer))).most_common(5),
                page_band_ratio={name: int(by_page[span].sum()) / total for name, span in
                                 (("1..9", slice(0, 9)), ("10..19", slice(9, 19)), ("20..28", slice(19, 28)))})


def enrichment(masks, samples):
    result = {}
    for kv, label in enumerate("KV"):
        hits = total = 0
        for mask, sample in zip(masks, samples):
            counts = mask[:, kv].sum((0, 1))
            hits += sum(int(counts[p - 1]) for p in sample["meta"]["needle_pages"])
            total += int(counts.sum())
        fraction = hits / total if total else None
        result[label] = dict(hits=hits, upgrades=total, fraction=fraction, uniform_baseline=4 / 28,
                             enrichment_ratio=fraction / (4 / 28) if total else None)
    return result


def run_axis(model, tokenizer, task, axis, cal, val, anchors):
    target, _ = AXES[axis]
    lut, cal_rows = {}, {}
    for method in METHODS[:2]:
        lut[method], cal_rows[method] = train_lut(model, tokenizer, cal, axis, method)
    rows, masks = {m: [] for m in METHODS}, {m: [] for m in METHODS}
    trajectory = {m: [[] for _ in range(2 if m == "I*_R1" else 6)] for m in METHODS}
    for sample in val:
        doc = sample["meta"]["id"]
        branch = Branch(model, tokenizer, sample, target)
        base, initial = branch.evaluate(blank(), grad=True)
        for method in METHODS:
            if method in trajectory:
                trajectory[method][0].append(dict(id=doc, **base))
            mask, scores = blank(), initial
            rounds = 1 if method == "I*_R1" else 5
            for r in range(1, rounds + 1):
                mask = lut[method][r] if method in lut else upgrade(mask, scores, method, axis, r, rounds)
                row, scores = branch.evaluate(mask, grad=(method == "I*_R5" and r < 5))
                if method in trajectory:
                    trajectory[method][r].append(dict(id=doc, **row))
            rows[method].append(dict(id=doc, **row))
            masks[method].append(mask)
        print(task, axis, doc, "complete", flush=True)
        del branch
    result = {}
    diag = dict(trajectory={}, composition={}, needle_enrichment={}, monotonicity={})
    for method in METHODS:
        count = int(masks[method][0].sum())
        assert all(int(m.sum()) == count for m in masks[method])
        entry = dict(upgraded=count, realized_bpe=bpe(count, target), dev_val=summarize(rows[method]), raw=rows[method])
        if method in lut:
            entry.update(dev_cal=summarize(cal_rows[method]), dev_cal_raw=cal_rows[method])
            slots = lut[method][-1][:, :, :, 0] if method == "I0_head" else lut[method][-1][:, :, 0, 0]
            entry["frozen_slots"] = slots.nonzero().tolist()
        result[method] = entry
        reference = anchors[target]["raw"]
        assert [r["id"] for r in reference] == [r["id"] for r in rows[method]]
        if task == "A":
            wins = {part: sum(row[part]["KLD"] < anchor[part]["KLD"] for row, anchor in zip(rows[method], reference))
                    for part in ("in_suffix", "held_out")}
        else:
            wins = dict(KLD=sum(row["KLD"] < anchor["KLD"] for row, anchor in zip(rows[method], reference)))
        diag["monotonicity"][method] = dict(uniform_target=target, samples=16, count_below_uniform= wins)
        if method in trajectory:
            rounds = len(trajectory[method]) - 1
            schedule = [int(m.sum()) for m in lut[method]] if method in lut else [
                (2 * AXES[axis][1] * r + rounds) // (2 * rounds) for r in range(rounds + 1)]
            diag["trajectory"][method] = [dict(round=r, realized_bpe=bpe(schedule[r], target),
                                               dev_val=summarize(v), raw=v) for r, v in enumerate(trajectory[method])]
        if method in ("I0_head", "I*_R5"):
            diag["composition"][method] = composition(masks[method])
        if task == "B" and method.startswith("I*"):
            diag["needle_enrichment"][method] = enrichment(masks[method], val)
    return result, diag


def load_model(source_root):
    global EOS
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    model_dir = source_root / "model"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(model_dir, local_files_only=True, dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    c = model.config
    assert (c.model_type, c.num_hidden_layers, c.num_attention_heads, c.num_key_value_heads, c.hidden_size) == ("qwen2", 28, 28, 4, 3584)
    eos = model.generation_config.eos_token_id
    EOS = {eos} if isinstance(eos, int) else set(eos)
    assert not any(p.requires_grad for p in model.parameters())
    return model, tok


def runtime(start):
    torch.cuda.synchronize()
    return dict(runtime_seconds=time.monotonic() - start, peak_vram_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_vram_reserved_bytes=torch.cuda.max_memory_reserved())


def environment():
    return dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name(), eos=sorted(EOS))


def gate(root, source_root):
    start = time.monotonic()
    source = read(root / "inputs.json")
    check_splits(source)
    specs = assignments(source)
    model, tok = load_model(source_root)
    rows = []
    for meta in source["samples"]["B"]["Dev/Val"]:
        sample = prepare(model, tok, "B", meta, source_root, specs)
        result = retrieval(model, tok, sample["fp"].to("cuda"), sample)
        rows.append(dict(id=meta["id"], KLD=0.0, **result))
        print("FP16 gate", meta["id"], result["Ordered_EM"], result["decoded"], flush=True)
        del sample
    passed = all(row["Ordered_EM"] == 1.0 for row in rows)
    dump(root / "gate.json", dict(passed=passed, dev_val=summarize(rows), raw=rows,
                                  environment=environment(), **runtime(start)))
    merge(root, source_root, gate_only=True)
    return passed


def run(task, root, source_root):
    gate_result = read(root / "gate.json")
    assert gate_result["passed"] and len(gate_result["raw"]) == 16, "FP16 hard gate not passed"
    start = time.monotonic()
    source = read(root / "inputs.json")
    check_splits(source)
    model, tok = load_model(source_root)
    specs = assignments(source)
    samples = {part: [prepare(model, tok, task, meta, source_root, specs)
                      for meta in source["samples"][task][part]] for part in ("Dev/Cal", "Dev/Val")}
    anchors = {name: [] for name in ("FP16", "C0", "C_g", "C_b")}
    for sample in samples["Dev/Val"]:
        for target in ("C_b", "C_g"):
            branch = Branch(model, tok, sample, target)
            names = (("FP16", "FP16"), ("C0", "C0"), ("C_b", "target")) if target == "C_b" else (("C_g", "target"),)
            for name, anchor in names:
                row, _ = branch.evaluate(anchor=anchor)
                anchors[name].append(dict(id=sample["meta"]["id"], **row))
            del branch
    if task == "B":
        assert anchors["FP16"] == gate_result["raw"]
    anchors = {name: dict(realized_bpe=16.0 if name == "FP16" else FORMATS[name][2] * 8 / (PAGE * PAGE),
                          dev_val=summarize(rows), raw=rows) for name, rows in anchors.items()}
    metrics, diag = dict(anchors=anchors), {}
    for axis in AXES:
        metrics[axis], diag[axis] = run_axis(model, tok, task, axis, samples["Dev/Cal"], samples["Dev/Val"], anchors)
        dump(root / f"partial-{task}.json", dict(metrics=metrics, diag=diag))
    diag.update(runtime(start))
    dump(root / f"task-{task}.json", dict(metrics=metrics, diag=diag, environment=environment()))


def effective_config(source, source_root):
    specs = assignments(source)
    samples = {task: {part: [dict(id=s["id"], start_token=s["start_token"],
                                **({"needle_pages": specs[s["id"]]["needle_pages"]} if task == "B" else {}))
                              for s in values] for part, values in parts.items()}
               for task, parts in source["samples"].items()}
    return dict(experiment="EXP-02_clean_gate0", model="Qwen/Qwen2.5-7B-Instruct",
                local_model_path=str(source_root / "model"), dtype="bfloat16", weights_frozen=True,
                attention="sdpa", seed=42, page_tokens=128, prefix_tokens=3840, protected=["page 0", "page 29", "entire suffix"],
                pool_pages=[1, 28], grid=dict(order=["layer", "K/V", "kv_head", "page_minus_one"], shape=GRID, units=UNITS),
                quantizer=dict(K="per channel, grouped along tokens", V="per token, grouped along head_dim",
                               minimum_scale=1e-8, zero_point="minimum", rounding="ties to even", arithmetic="FP32 fake quant, BF16 reconstruction",
                               metadata_bytes_per_group=4),
                formats={k: dict(bits=b, group=g, unit_bytes=n) for k, (b, g, n) in FORMATS.items()},
                axes={axis: dict(target=target, unit_budget=budget, static_slot_budgets=SLOTS[axis])
                      for axis, (target, budget) in AXES.items()}, target_bpe=2.45, rounds=5,
                realized_bpe_denominator="controllable pool only; protected tokens excluded",
                score="sum(abs(gradient) * (abs(C0-FP) - abs(target-FP))) / delta_bytes, FP32",
                score_scope="remaining C0 units only; no clamp on error reduction",
                lut_aggregation="sum numerator / sum delta bytes over all Dev/Cal units in each slot",
                rounding="nearest cumulative r/5 of exact final slot budget, ties up",
                ranking="stable descending, ties in layer/KV/head/page storage order",
                splits=source["splits"], samples=samples, test_split_touched=False,
                task_A=dict(suffix_tokens=256, selection_targets=[0, 128], held_out_targets=[128, 256],
                            first_target="reuse EXP-01 clean prefill final logit, included in first 128 targets",
                            loss="mean full-vocabulary forward KL on first 128 targets only"),
                task_B=dict(header=HEADER, query=QUERY, needle=NEEDLE, keys=KEYS, query_keys=4,
                            answer="four ordered 7-digit numbers, single spaces, no leading space",
                            rng="one Python random.Random(42) stream; Dev/Cal then Dev/Val in EXP-01 order; sample key permutation, values, then targets",
                            background="reuse EXP-01 start_token; header plus background truncated to exactly 3840 tokens",
                            placement="centered equal-length replacement within pages 1..28",
                            loss="mean full-vocabulary forward KL over answer tokens only, excluding query and EOS",
                            decoding="greedy; at most 48 new tokens; stop on model EOS or first newline",
                            grading="first non-empty line; all digit runs must exactly equal ordered four values",
                            hard_gate="all 16 Dev/Val FP16 Ordered_EM == 1.0", uniform_baseline=4 / 28),
                summary="unweighted mean, population std (ddof=0), median of per-sample metrics",
                diagnostics="zero-based layers; page bands [1..9], [10..19], [20..28]; enrichment pooled within K/V",
                defaults=["fixed 28-codeword list recorded in task_B.keys", "Python Random(42) stream order recorded in task_B.rng",
                          "nearest cumulative round budgets, stable storage-order ties", "population std (ddof=0)",
                          "reuse EXP-01 first Task A target clean prefill logit", "JSON encoding valid as YAML 1.2"])


def merge(root, source_root, gate_only=False):
    source = read(root / "inputs.json")
    check_splits(source)
    gate_result = read(root / "gate.json")
    config = effective_config(source, source_root)
    status = "gate_passed" if gate_result["passed"] else "aborted_fp16_gate"
    metrics = dict(status=status, hard_gate=gate_result)
    diag = dict(status=status, step1_started=False, test_split_touched=False,
                hard_gate=dict(passed=gate_result["passed"], failures=[r for r in gate_result["raw"] if r["Ordered_EM"] != 1.0],
                               runtime_seconds=gate_result["runtime_seconds"],
                               peak_vram_allocated_bytes=gate_result["peak_vram_allocated_bytes"]))
    config["environment"] = {"gate": gate_result["environment"]}
    if not gate_only:
        assert gate_result["passed"]
        for task in "AB":
            result = read(root / f"task-{task}.json")
            metrics[task], diag[task] = result["metrics"], result["diag"]
            config["environment"][task] = result["environment"]
            for axis, (_, budget) in AXES.items():
                for method, row in metrics[task][axis].items():
                    assert len(row["raw"]) == 16
                    assert [r["id"] for r in row["raw"]] == source["splits"][task]["Dev/Val"]
                    if method.startswith("I*"):
                        assert row["upgraded"] == budget
                    else:
                        assert len(row["dev_cal_raw"]) == 16
        metrics["status"] = diag["status"] = "complete"
        diag["step1_started"] = True
    out = root / "out"
    out.mkdir(exist_ok=True)
    dump(out / "config.yaml", config)
    dump(out / "metrics.json", metrics)
    dump(out / "diag.log", diag)


def self_check():
    torch.manual_seed(42)
    for axis in AXES:
        for method in METHODS:
            mask = blank()
            rounds = 1 if method == "I*_R1" else 5
            for r in range(1, rounds + 1):
                mask = upgrade(mask, torch.zeros(GRID), method, axis, r, rounds)
            expected = AXES[axis][1] if method.startswith("I*") else SLOTS[axis][method] * (112 if method == "I0_layer" else 28)
            assert mask.sum() == expected
    x = torch.randn(2, 3, 128, 128)
    for kv in range(2):
        for fmt in FORMATS:
            q = quantize(x, fmt, kv)
            assert q.shape == x.shape and q.isfinite().all()
            assert torch.equal(quantize(torch.ones_like(x), fmt, kv), torch.ones_like(x))
    expected = ["1234567", "2345678", "3456789", "4567890"]
    assert grade("\n" + " ".join(expected) + "\n999", expected)["Ordered_EM"] == 1
    assert grade(" ".join(expected[::-1]), expected)["Ordered_EM"] == 0
    assert grade(" ".join(expected) + " 999", expected)["Ordered_EM"] == 0
    assert grade(" ".join(expected[:2]), expected)["Needle_Recall"] == 0.5
    logp = torch.randn(256, 7).log_softmax(-1).requires_grad_()
    ref = torch.randn(256, 7).log_softmax(-1)
    loss, _ = quality(logp, ref, torch.zeros(256, dtype=torch.long), "A")
    grad, = torch.autograd.grad(loss, logp)
    assert torch.count_nonzero(grad[128:]) == 0 and torch.count_nonzero(grad[:128]) > 0
    fp = torch.zeros(1, 2, 1, 30, 2, 2)
    base, target, gradient = fp + 2, fp + 0.5, fp - 3
    assert torch.all(unsigned_score(gradient, base, target, fp, 2) == 9)
    assert torch.equal(unsigned_score(-gradient, base, target, fp, 2), unsigned_score(gradient, base, target, fp, 2))
    assert len(set(KEYS)) == 28
    print("self-check passed", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("self-check", "gate", "A", "B", "merge"), required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    args = parser.parse_args()
    if args.task == "self-check":
        self_check()
    elif args.task == "gate":
        raise SystemExit(0 if gate(args.work, args.source) else 2)
    elif args.task == "merge":
        merge(args.work, args.source)
    else:
        run(args.task, args.work, args.source)
