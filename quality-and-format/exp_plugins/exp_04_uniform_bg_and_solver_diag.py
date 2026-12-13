"""EXP-04. GPU stages write private shards to --work; only merge emits the archive."""
import argparse
import hashlib
import math
from pathlib import Path
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import exp_02_clean_gate0 as old
import exp_03_head_diag_and_topdown_bg as prev


NAME = "EXP-04_uniform_bg_and_solver_diag"
ROOT = Path.home() / "workspace"
EXP02 = ROOT / "EXP-02_clean_gate0" / "out"
EXP03 = ROOT / "EXP-03_head_diag_and_topdown_bg" / "out"
SOURCE = ROOT / "EXP-01_gate0"
LLAMA_REV = "0e9e39f249a16976918f6564b8830bc894c89659"
PATHS = {"llama": Path.home() / "hf-cache/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots" / LLAMA_REV,
         "qwen": SOURCE / "model"}
NAMES = {"qwen": "Qwen2.5-7B-Instruct", "llama": "Llama-3.1-8B-Instruct"}
SHAPES = {"qwen": (28, 2, 4), "llama": (32, 2, 8)}
PAGE, PREFIX = old.PAGE, old.PREFIX
POOL = slice(1, 29)
CAL, VAL = prev.CAL, prev.VAL
FOCUS = (0, 0, 1)
BASE, LOW = (4, 128), (2, 128)
TARGETS = ((2, 64), (2, 32), LOW)
SYMMETRIC = (LOW, (2, 64), (2, 32), (2, 16), BASE, (4, 64), (4, 32), (8, 128))
ASYMMETRIC = (((2, 32), LOW), (LOW, (2, 32)), (BASE, LOW), (LOW, BASE),
              (BASE, (2, 64)), (BASE, (2, 32)))


def fmt(c):
    return f"{c[0]}g{c[1]}"


GRID = {"FP16": None, **{fmt(c): (c, c) for c in SYMMETRIC},
        **{f"K{fmt(k)}_V{fmt(v)}": (k, v) for k, v in ASYMMETRIC}}
assert len(GRID) == 15
for c in SYMMETRIC:
    old.FORMATS[c] = (*c, int(PAGE ** 2 * (c[0] + 32 / c[1]) / 8))


def load_model(arch):
    torch.manual_seed(42)
    torch.cuda.reset_peak_memory_stats()
    tok = AutoTokenizer.from_pretrained(PATHS[arch], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(PATHS[arch], local_files_only=True,
                dtype=torch.float16, attn_implementation="sdpa").to("cuda").eval().requires_grad_(False)
    c = model.config
    assert (c.num_hidden_layers, 2, c.num_key_value_heads) == SHAPES[arch]
    assert c.hidden_size // c.num_attention_heads == PAGE
    eos = model.generation_config.eos_token_id
    old.EOS = set(eos if isinstance(eos, list) else [eos])
    return model, tok


def template_parts(tok):
    marker = "EXP04_USER_CONTENT_MARKER"
    value = tok.apply_chat_template([dict(role="user", content=marker)],
                                    add_generation_prompt=True, tokenize=False)
    assert value.count(marker) == 1
    return value.split(marker)


def make_sample_ids(tok, source_tok, arch, task, meta, specs):
    text = (SOURCE / "books" / Path(meta["id"]).name).read_bytes().decode("utf-8")
    encode = lambda s: tok.encode(s, add_special_tokens=False)
    start = meta["start_token"]
    if arch == "llama":
        # Preserve the book passage when token boundaries differ across models.
        original = source_tok(text, add_special_tokens=False, return_offsets_mapping=True)
        char_start = original["offset_mapping"][start][0]
        full = encode(text[char_start:])
    else:
        full = encode(text)[start:]
        char_start = None
    if task == "A":
        assert len(full) >= 4096, (meta["id"], len(full), "short passage")
        return full[:PREFIX], [], full[PREFIX:4096], None, [], char_start
    head, tail = template_parts(tok)
    header = encode(head)
    prefix = header + full[:PREFIX - len(header)]
    spec = specs[meta["id"]]
    assert len(prefix) == PREFIX and len(header) <= PAGE and spec["needle_pages"] == meta["needle_pages"]
    spans = []
    for page, (key, value) in enumerate(zip(spec["keys"], spec["values"]), 1):
        needle = encode(old.NEEDLE.format(key=key, value=value))
        left = page * PAGE + (PAGE - len(needle)) // 2
        end = left + len(needle)
        assert left // PAGE == (end - 1) // PAGE == page
        prefix[left:end] = needle
        spans.append([page, left, end])
    assert [r[0] for r in spans] == list(range(1, 29))
    for (page, left, end), key, value in zip(spans, spec["keys"], spec["values"]):
        assert tok.decode(prefix[left:end]) == old.NEEDLE.format(key=key, value=value)
    query_text = old.QUERY.split("<|im_end|>")[0].format(**dict(zip(("k1", "k2", "k3", "k4"), spec["targets"])))
    query = encode(query_text + tail)
    labels = encode(" ".join(spec["expected"]))
    assert PREFIX + len(query) + max(len(labels), 48) <= 4096
    return prefix, query, labels, spec["expected"], spans, char_start


def cache(x):
    layers, _, heads = x.shape[:3]
    assert x.dtype == torch.float16
    return DynamicCache([(k, v) for k, v in x.reshape(layers, 2, 1, heads, PREFIX, PAGE).unbind(0)])


def suffix_logits(model, x, sample):
    state = cache(x)
    out = model.model(input_ids=sample["teacher_input"], past_key_values=state, use_cache=True)
    assert all(layer.keys.dtype == layer.values.dtype == torch.float16 for layer in state.layers)
    assert state.get_seq_length() == PREFIX + sample["teacher_input"].shape[1]
    hidden = out.last_hidden_state
    if sample["query_len"]:
        return model.lm_head(hidden[:, sample["query_len"] - 1:])[0].float()
    return torch.cat((sample["prefix_logit"], model.lm_head(hidden)[0].float()))


@torch.no_grad()
def prepare(model, tok, source_tok, arch, task, meta, specs):
    prefix, query, labels, expected, spans, char_start = make_sample_ids(tok, source_tok, arch, task, meta, specs)
    tokens = lambda seq: torch.tensor([seq], device="cuda", dtype=torch.long)
    output = model.model(input_ids=tokens(prefix), use_cache=True)
    fp = torch.stack([torch.stack((l.keys[0], l.values[0])) for l in output.past_key_values.layers])
    fp = fp.reshape(*SHAPES[arch], 30, PAGE, PAGE)
    assert fp.dtype == torch.float16 and fp.isfinite().all()
    sample = dict(id=meta["id"], prefix_logit=model.lm_head(output.last_hidden_state[:, -1]).float(),
                  query_len=len(query), query=tokens(query), teacher_input=tokens(query + labels[:-1]),
                  labels=tokens(labels)[0], expected=expected, spans=spans, source_char=char_start)
    del output
    sample["ref"] = suffix_logits(model, fp, sample).log_softmax(-1)
    assert sample["ref"].shape[0] == len(labels) and sample["ref"].isfinite().all()
    return fp, sample


def variant(fp, pair):
    if pair is None:
        return fp
    x = fp.clone()
    for layer in range(len(x)):
        for kv, c in enumerate(pair):
            x[layer, kv, :, POOL] = old.quantize(fp[layer, kv, :, POOL], c, kv)
    assert torch.equal(x[:, :, :, 0], fp[:, :, :, 0]) and torch.equal(x[:, :, :, 29], fp[:, :, :, 29])
    assert x.isfinite().all()
    return x


@torch.no_grad()
def retrieval(model, tok, x, sample):
    state, ids, answer = cache(x), sample["query"], []
    for _ in range(48):
        hidden = model.model(input_ids=ids, past_key_values=state, use_cache=True).last_hidden_state
        logits = model.lm_head(hidden[:, -1:])
        assert logits.isfinite().all()
        ids = logits.argmax(-1)
        token = ids.item()
        if token in old.EOS:
            break
        answer.append(token)
        if "\n" in tok.decode(answer, skip_special_tokens=True):
            break
    assert all(l.keys.dtype == l.values.dtype == torch.float16 for l in state.layers)
    line = tok.decode(answer, skip_special_tokens=True).partition("\n")[0]
    grade = old.grade(line, sample["expected"])
    return {k: grade[k] for k in ("Ordered_EM", "Needle_Recall")}


def kl(logp, ref):
    return (ref.exp() * (ref - logp)).sum(-1).mean()


@torch.no_grad()
def evaluate(model, tok, x, s):
    logp = suffix_logits(model, x, s).log_softmax(-1)
    row = dict(id=s["id"], KLD=kl(logp, s["ref"]).item())
    if s["expected"] is None:
        row["PPL"] = math.exp(-logp.gather(1, s["labels"][:, None]).mean().item())
    else:
        row.update(retrieval(model, tok, x, s))
    assert all(math.isfinite(v) for k, v in row.items() if k != "id")
    return row


def summarize(rows, task, ids):
    assert len(ids) == 16 and [r["id"] for r in rows] == ids
    kld = [r["KLD"] for r in rows]
    out = dict(KLD=dict(mean=statistics.fmean(kld), median=statistics.median(kld)))
    if task == "A":
        peak = max(rows, key=lambda r: r["KLD"])
        ppl = [r["PPL"] for r in rows]
        out["KLD"].update(std=statistics.pstdev(kld), max=peak["KLD"])
        out.update(PPL=dict(mean=statistics.fmean(ppl), median=statistics.median(ppl)),
                   max_sample_id=peak["id"], max_kld=peak["KLD"])
    else:
        out.update(Ordered_EM=statistics.fmean(r["Ordered_EM"] for r in rows),
                   Needle_Recall=statistics.fmean(r["Needle_Recall"] for r in rows),
                   failed_sample_ids=[r["id"] for r in rows if not r["Ordered_EM"]])
    return out


def grid_run(args, model, tok, source_tok, cfg, specs):
    arch, task, work = args.arch, args.task, args.work
    keys = list(GRID)
    if args.stage == "gate":
        assert (arch, task) == ("llama", "B")
        keys = ["FP16", fmt(LOW)]
    elif arch == "llama":
        gate = old.read(work / "gate.json")
        if task == "B":
            if not gate["gate"]["passed"]:
                return dict(metrics={}, skipped=True)
            keys = [k for k in keys if k not in gate["metrics"]]
    rows, spans, char_offsets = {k: [] for k in keys}, [], {}
    for meta in cfg["samples"][task][VAL]:
        fp, s = prepare(model, tok, source_tok, arch, task, meta, specs)
        if s["spans"]:
            spans.append([s["spans"][0], s["spans"][-1]])
        if s["source_char"] is not None:
            char_offsets[meta["id"]] = s["source_char"]
        for k in keys:
            row = evaluate(model, tok, variant(fp, GRID[k]), s)
            if k == "FP16":
                assert row["KLD"] == 0.
            rows[k].append(row)
        print(task, meta["id"], flush=True)
    result = dict(metrics={k: summarize(r, task, cfg["splits"][task][VAL]) for k, r in rows.items()},
                  char_offsets=char_offsets)
    if spans:
        result["boundary"] = dict(samples=len(spans), pages=list(range(1, 29)),
                                  first_last_distinct=sorted({tuple(map(tuple, pair)) for pair in spans}))
    if args.stage == "gate":
        fp_em, low_em = [result["metrics"][k]["Ordered_EM"] for k in keys]
        reasons = [msg for failed, msg in ((fp_em < .9375, "FP16 Ordered_EM below 0.9375"),
                                            (low_em > .625, "(2,128) Ordered_EM above 0.625")) if failed]
        result["gate"] = dict(passed=not reasons, FP16_Ordered_EM=fp_em, uniform_2g128_Ordered_EM=low_em,
                              failed_criteria=reasons)
    return result


def recover_pool(args, cfg, specs):
    # EXP-02 saves R5 coordinates in storage order. EXP-03 captured each cumulative set.
    # Four R1 slots are already known. Recover the first two R2 additions using EXP-02
    # calibration in its original precision, objective, prompt and 128-target window.
    task = args.task
    archived = old.read(EXP03 / "metrics.json")["bottom_up"][task]["1A_b"]["LUT_" + task]
    frozen = old.read(EXP02 / "metrics.json")[task]["1A_b"]["I0_head"]["frozen_slots"]
    assert archived[-1] == frozen and [len(r) for r in archived] == [4, 9, 13, 18, 22]
    first = prev.as_mask(archived[0])
    model, tok = old.load_model(SOURCE)
    scores = torch.zeros(old.GRID)
    for meta in cfg["samples"][task][CAL]:
        sample = old.prepare(model, tok, task, meta, SOURCE, specs)
        branch = old.Branch(model, tok, sample, "C_b")
        scores += branch.evaluate(first, grad=True, metrics=False)[1]
        del branch, sample
    scores /= 16
    second = old.upgrade(first, scores, "I0_head", "1A_b", 2, 5)
    assert prev.slots(second) == archived[1], (task, prev.slots(second), archived[1])
    order = scores.mean(3).masked_fill(first[..., 0], -torch.inf).flatten().argsort(descending=True, stable=True)
    added = [list(unflatten(i)) for i in order[:2].tolist()]
    return dict(top6=archived[0] + added, round1=archived[0], round2_additions=added)


def unflatten(i):
    layer, rem = divmod(i, 8)
    kv, head = divmod(rem, 4)
    return layer, kv, head


def grad_run(args, model, tok, cfg, specs):
    assert args.task == "A"
    objectives = ("forward_KL", "top1_log_odds")
    totals = {obj: torch.zeros((2, *SHAPES["qwen"]), dtype=torch.float32) for obj in objectives}
    norms = {obj: [] for obj in objectives}
    for meta in cfg["samples"]["A"][CAL]:
        fp, s = prepare(model, tok, tok, "qwen", "A", meta, specs)
        high, low = variant(fp, (BASE, BASE)), variant(fp, (LOW, LOW))
        winners = s["ref"].argmax(-1)
        for obj in objectives:
            x = high.detach().requires_grad_()
            logits = suffix_logits(model, x, s)
            loss = (kl(logits.log_softmax(-1), s["ref"]) if obj == "forward_KL"
                    else prev.margin_loss(logits, winners))
            assert loss.isfinite()
            grad, = torch.autograd.grad(loss, x)
            err = torch.empty_like(totals[obj], device="cuda")
            layer_norms = []
            for layer in range(len(fp)):
                g = grad[layer, :, :, POOL].float().abs()
                clean = fp[layer, :, :, POOL].float()
                layer_norms.append(torch.linalg.vector_norm(g))
                for i, v in enumerate((high, low)):
                    diff = (v[layer, :, :, POOL].float() - clean).abs()
                    err[i, layer] = (g * diff).sum((-1, -2, -3))
            norm = torch.linalg.vector_norm(torch.stack(layer_norms)).item()
            assert err.isfinite().all() and math.isfinite(norm) and norm > 0.
            norms[obj].append(norm)
            totals[obj] += err.cpu()
            del x, logits, grad, loss, err
        print("grad", meta["id"], flush=True)
    ranks, rank_values, details = {}, {}, {}
    for obj in objectives:
        high, low = totals[obj]
        score = ((low - high) / (old.FORMATS[BASE][2] - old.FORMATS[LOW][2])).flatten()
        assert score.numel() == 224 and score.isfinite().all()
        order = score.argsort(descending=True, stable=True).tolist()
        ranks[obj] = order
        scores = score.tolist()
        rank_values[obj] = [1 + sum(x > v for x in scores) + (scores.count(v) - 1) / 2 for v in scores]
        focus = order.index(1)
        assert unflatten(1) == FOCUS and math.fsum(scores) != 0
        details[obj] = dict(gradient_norm=dict(mean=statistics.fmean(norms[obj]),
                            max_sample_share=max(norms[obj]) / math.fsum(norms[obj])),
                            top30=[dict(rank=r, slot=unflatten(idx), score=scores[idx])
                                   for r, idx in enumerate(order[:30], 1)],
                            focus=dict(slot=FOCUS, rank=focus + 1, score=scores[1],
                                       score_share=scores[1] / math.fsum(scores)))
    both = {}
    for k in (22, 60):
        overlap = [unflatten(i) for i in ranks[objectives[0]][:k] if i in ranks[objectives[1]][:k]]
        both[f"top{k}"] = dict(count=len(overlap), slots=overlap)
    both["spearman_224"] = statistics.correlation(*rank_values.values())
    return dict(metrics=dict(objectives=details, comparison=both))


def read_pool(work):
    top = {t: old.read(work / f"pool-qwen-{t}.json")["top6"] for t in ("A", "B")}
    assert all(len(set(map(tuple, slots))) == 6 for slots in top.values())
    pool = sorted({tuple(slot) for group in top.values() for slot in group} | {FOCUS})
    return top, pool


def profile_run(args, model, tok, cfg, specs):
    task = args.task
    top, pool = read_pool(args.work)
    base_rows, records = [], {(slot, c): [] for slot in pool for c in TARGETS}
    for meta in cfg["samples"][task][VAL]:
        fp, s = prepare(model, tok, tok, "qwen", task, meta, specs)
        x = variant(fp, (BASE, BASE))
        base_rows.append(evaluate(model, tok, x, s))
        for slot in pool:
            # Only this individual slot's controllable pages are ever written.
            where = (*slot, POOL)
            saved = x[where].clone()
            for c in TARGETS:
                downgraded = old.quantize(fp[where], c, slot[1])
                l1 = (saved.float() - downgraded.float()).abs().sum().item()
                assert math.isfinite(l1) and downgraded.isfinite().all()
                x[where] = downgraded
                row = evaluate(model, tok, x, s)
                records[slot, c].append((row, l1))
            x[where] = saved
        print("profile", task, meta["id"], flush=True)
    ids = cfg["splits"][task][VAL]
    baseline = summarize(base_rows, task, ids)
    results = []
    for slot in pool:
        values = {}
        for c in TARGETS:
            rows, l1s = zip(*records[slot, c])
            avg = summarize(rows, task, ids)
            value = dict(mean_KLD=avg["KLD"]["mean"],
                         delta_KLD_true=avg["KLD"]["mean"] - baseline["KLD"]["mean"],
                         L1_sum=math.fsum(l1s))
            if task == "B":
                value["Ordered_EM"] = avg["Ordered_EM"]
            values[fmt(c)] = value
        denom = values[fmt(LOW)]
        for value in values.values():
            for ratio, field in (("r_KLD", "delta_KLD_true"), ("r_L1", "L1_sum")):
                value[ratio] = value[field] / denom[field] if denom[field] != 0. else None
        results.append(dict(slot=slot, targets=values))
    return dict(top6=top, baseline=baseline, metrics=results)


def bpe(pair):
    return 16. if pair is None else sum(b + 32 / g for b, g in pair) / 2


def pareto(rows, task):
    def signature(key):
        r = rows[key]
        quality = ((r["KLD"]["mean"], r["PPL"]["mean"]) if task == "A" else
                   (-r["Ordered_EM"], -r["Needle_Recall"], r["KLD"]["mean"]))
        return (bpe(GRID[key]), *quality)
    coords = {key: signature(key) for key in rows}
    return [key for key, pt in coords.items()
            if not any(other != pt and all(a <= b for a, b in zip(other, pt)) for other in coords.values())]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def merge(work, cfg):
    shards = {}

    def get(key):
        shards[key] = old.read(work / (key + ".json"))
        return shards[key]

    gate = get("gate")
    gate_keys = {"FP16", fmt(LOW)}
    assert set(gate["metrics"]) == gate_keys
    gate_status = gate["gate"]
    assert gate_status["passed"] == (gate["metrics"]["FP16"]["Ordered_EM"] >= .9375 and
                                    gate["metrics"][fmt(LOW)]["Ordered_EM"] <= .625)
    boundary = gate["boundary"]
    assert boundary["samples"] == 16 and boundary["pages"] == list(range(1, 29))
    for first, last in boundary["first_last_distinct"]:
        for (page, lo, hi), expected in ((first, 1), (last, 28)):
            assert page == lo // PAGE == (hi - 1) // PAGE == expected and lo < hi
    assert cfg["test_split_touched"] is False
    metrics, retained, templates, starts = {}, {}, {}, {}
    for arch, name in NAMES.items():
        metrics[name], retained[name], starts[name] = {}, {}, {}
        for task in ("A", "B"):
            if (arch, task) == ("llama", "B"):
                part = gate
                rows = dict(part["metrics"])
                if gate_status["passed"]:
                    more = get("grid-llama-B")
                    assert not (more["metrics"].keys() & rows.keys())
                    rows.update(more["metrics"])
            else:
                part = get(f"grid-{arch}-{task}")
                rows = part["metrics"]
            if (arch, task) == ("llama", "B") and not gate_status["passed"]:
                assert set(rows) == gate_keys
            else:
                assert set(rows) == set(GRID)
            assert all(x == 0. for x in rows["FP16"]["KLD"].values())
            for entry in rows.values():
                ids = cfg["splits"][task][VAL]
                if task == "A":
                    assert entry["max_sample_id"] in ids and entry["max_kld"] == entry["KLD"]["max"]
                else:
                    assert set(entry["failed_sample_ids"]) <= set(ids)
                    assert 16 * (1. - entry["Ordered_EM"]) == len(entry["failed_sample_ids"])
            metrics[name][task] = {k: rows[k] for k in GRID if k in rows}
            retained[name][task] = pareto(rows, task)
            templates[name] = part["template_parts"]
            if arch == "llama":
                assert set(part["char_offsets"]) == set(cfg["splits"][task][VAL])
                starts[name][task] = part["char_offsets"]
    top, pool = read_pool(work)
    grad = get("grad")["metrics"]
    for details in grad["objectives"].values():
        top30 = details["top30"]
        assert len({tuple(row["slot"]) for row in top30}) == 30
        assert [r["rank"] for r in top30] == list(range(1, 31))
        assert all(a["score"] >= b["score"] for a, b in zip(top30, top30[1:]))
        assert 1 <= details["focus"]["rank"] <= 224 and tuple(details["focus"]["slot"]) == FOCUS
    profiles = {}
    for task in ("A", "B"):
        get(f"pool-qwen-{task}")
        rows = get(f"profile-qwen-{task}")
        assert rows["top6"] == top and [tuple(r["slot"]) for r in rows["metrics"]] == pool
        # Validate each profile against its own paired base. The uniform base is
        # reported alongside it to make any execution-dependent difference visible.
        base_row = rows["baseline"]
        grid_row = metrics[NAMES["qwen"]][task][fmt(BASE)]
        for row in rows["metrics"]:
            assert set(row["targets"]) == set(map(fmt, TARGETS))
            denom = row["targets"][fmt(LOW)]
            for value in row["targets"].values():
                assert value["delta_KLD_true"] == value["mean_KLD"] - base_row["KLD"]["mean"]
                for ratio, field in (("r_KLD", "delta_KLD_true"), ("r_L1", "L1_sum")):
                    expected = value[field] / denom[field] if denom[field] else None
                    assert value[ratio] == expected
        profiles[task] = dict(paired_baseline=base_row, grid_baseline_mean_KLD=grid_row["KLD"]["mean"],
                              rows=rows["metrics"])
    metrics["module_3"] = dict(probe_3_1=grad, probe_3_2=dict(source_top6=top, **profiles))
    formats = {k: dict(K=v[0] if v else "FP16", V=v[1] if v else "FP16", bpe=bpe(v))
               for k, v in GRID.items()}
    config = dict(experiment=NAME, seed=42, test_split_touched=False,
        models={NAMES[k]: dict(path=str(p), shape=SHAPES[k], slots=math.prod(SHAPES[k]), head_dim=PAGE,
                       weight_index_sha256=digest(p / "model.safetensors.index.json"),
                       tokenizer_config_sha256=digest(p / "tokenizer_config.json")) for k,p in PATHS.items()},
        qwen_source_manifest_sha256=digest(SOURCE / "model-manifest.json"), llama_revision=LLAMA_REV,
        reference_dtype="float16", protected_dtype="float16", weights_frozen=True, attention="sdpa",
        context_max=4096, prefix=PREFIX, page_tokens=PAGE, protected=["Page 0", "Page 29", "entire suffix"],
        controllable_pages=[1, 28], controllable_tokens=3584, formats=formats,
        quantizer=dict(K="per channel on page-token axis", V="per token on head_dim axis",
                arithmetic="FP32 affine min/max; scale >= 1e-8; round ties to even; FP16 reconstruction",
                metadata_bits=32, bpe_denominator="controllable pool only"),
        splits={t:{p:cfg["splits"][t][p] for p in (CAL, VAL)} for t in ("A","B")},
        samples=cfg["samples"], data_source=str(SOURCE / "books"), native_template_parts=templates,
        llama_source_character_offsets=starts[NAMES["llama"]],
        task_A=dict(data="PG-19", window="all 256 gold suffix targets",
               first_target="EXP-02 shared final clean prefill logit", reference="teacher-forced full-vocabulary KL(FP16||candidate)",
               PPL="exp(sample mean gold-token NLL)", summary="equal sample weight, population std"),
        task_B=dict(data="28-key MK-NIAH", sample_assignments="EXP-02 Python random.Random(42), Dev/Cal then Dev/Val",
               keys=old.KEYS, needle=old.NEEDLE, query=old.QUERY.split("<|im_end|>")[0], query_keys=4,
               expected="four 7-digit numbers in query order, separated by one space", placement="center of each page 1..28",
               generation="greedy, max 48 new tokens; stop at first newline or model EOS",
               Ordered_EM="EXP-02 ordered digit-run list equality on first physical line",
               Needle_Recall="fraction of four expected values in extracted first-line numbers",
               KLD="teacher-forced gold answer only; query/EOS excluded"),
        gate=dict(model=NAMES["llama"], task="B", split=VAL, min_FP16_EM=.9375, max_2g128_EM=.625,
                  failed_action="skip remaining 13 Task B configurations"),
        probe_3_1=dict(model=NAMES["qwen"], task="A", split=CAL, rounds_per_objective=1, base=BASE, target=LOW,
                    log_odds="mean(logsumexp(non-winners)-winner_logit); winners frozen at FP16",
                    score="(sum |grad| |low-FP16| - sum |grad| |base-FP16|) / 4096; FP32 totals over samples and pages",
                    ties="stable layer,K/V,head; Spearman average ranks", score_share="score / sum of all 224 scores",
                    grad_norm="L2 over controllable K,V; max share of sum of 16 per-sample norms"),
        probe_3_2=dict(split=VAL, base=BASE, target_formats=TARGETS, slots=pool, task_top6=top,
                    selection="EXP-02 I0_head 1A_b: four R1 slots plus first two R2 additions, using original BF16 calibration",
                    history_validation="R1 from EXP-03 archived LUT; replay R2 checked against R2 LUT; R5 checked against EXP-02",
                    ratio="ratio of mean paired KLD increments; sum of L1 over all samples and Pages 1..28; zero denominator = null"),
        nondominated_measured=dict(criteria="min pool bpe and mean KLD; A also minimizes mean PPL; B maximizes EM and recall; at least one strict improvement",
                                    configs=retained), environment={k:v["environment"] for k,v in shards.items()},
        defaults=["Use the 15 explicitly enumerated configurations.",
                  "Across tokenizers use the same source character at the archived Qwen start token.",
                  "Use frozen EXP-02 grading, decoding limits and first Task A target; native template defaults.",
                  "Use exact empirical Pareto dominance on measured aggregates; no saturation tolerance was specified."])
    times = {k:v["runtime"] for k,v in shards.items()}
    starts = [(work / (k + ".json")).stat().st_mtime - v["runtime_seconds"] for k,v in times.items()]
    ends = [(work / (k + ".json")).stat().st_mtime for k in times]
    diag = dict(hard_gate=gate_status, llama_needle_boundary_half_open=boundary,
                probe_3_1_gradient_summary=grad["objectives"], self_check=dict(status="passed",
                test_split_touched=False, fp16_self_KLD=0., all_finite=True, protected_fp16=True,
                all_28_needles_in_pool=True),
                runtime=dict(wall_seconds=max(ends)-min(starts), by_stage=times,
                             peak_vram_allocated_bytes=max(v["peak_vram_allocated_bytes"] for v in times.values())))
    out = work / "out"
    out.mkdir(exist_ok=True)
    for name, doc in (("config.yaml", config), ("metrics.json", metrics), ("diag.log", diag)):
        old.dump(out / name, doc)
    assert {p.name for p in out.iterdir()} == {"config.yaml", "metrics.json", "diag.log"}
    print("self-check passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work", type=Path, default=ROOT / NAME)
    p.add_argument("--stage", required=True, choices=("gate", "grid", "pool", "grad", "profile", "merge"))
    p.add_argument("--arch", choices=NAMES, default="qwen")
    p.add_argument("--task", choices=("A", "B"), default="A")
    args = p.parse_args()
    start = time.monotonic()
    cfg, specs, source = prev.load_inputs(EXP02)
    assert source == SOURCE
    if args.stage == "merge":
        return merge(args.work, cfg)
    if args.stage == "pool":
        data = recover_pool(args, cfg, specs)
    else:
        model, tok = load_model(args.arch)
        source_tok = tok if args.arch == "qwen" else AutoTokenizer.from_pretrained(PATHS["qwen"], local_files_only=True)
        if args.stage in ("gate", "grid"):
            data = grid_run(args, model, tok, source_tok, cfg, specs)
        else:
            assert args.arch == "qwen"
            data = (grad_run if args.stage == "grad" else profile_run)(args, model, tok, cfg, specs)
        data["template_parts"] = template_parts(tok)
    data.update(environment=old.environment(), runtime=old.runtime(start))
    key = args.stage if args.stage in ("gate", "grad") else f"{args.stage}-{args.arch}-{args.task}"
    old.dump(args.work / (key + ".json"), data)


if __name__ == "__main__":
    main()
