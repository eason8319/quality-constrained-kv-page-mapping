"""EXP-05. Calibration scores are exact, single-slot teacher-forced forwards."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

import exp_02_clean_gate0 as frozen
import exp_04_uniform_bg_and_solver_diag as prior


NAME = "EXP-05_forward_head_bg_frontier"
DTYPE = torch.bfloat16
STATES = ((2, 128), (2, 64), (2, 32), (4, 128))
UNITS = (0, 1, 3, 8)  # quarter-bit increments over 2g128
TRACKS = {"Head_b": (0, 3), "Head_g": (0, 1, 2), "Head_joint": (0, 1, 2, 3)}
ANCHORS = (2.250, 2.375, 2.625, 3.000, 3.250, 3.625)
QWEN_BUDGETS = (2.375, 2.500, 2.625, 2.750, 3.000, 3.250, 3.375, 3.625)
TRANSFER = (2.375, 2.625, 3.000, 3.250)
SWAPS = (2.625, 3.250)
GRID = {"BF16": None, "2g128": (0, 0), "K2g64_V2g128": (1, 0), "2g64": (1, 1),
        "K2g32_V2g128": (2, 0), "K2g32_V2g64": (2, 1), "2g32": (2, 2),
        "K4g128_V2g128": (3, 0), "K4g128_V2g64": (3, 1), "K4g128_V2g32": (3, 2),
        "4g128": (3, 3)}
CAL, VAL = prior.CAL, prior.VAL


def write(path, doc):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def cost(state):
    return sum(UNITS[c] for c in state)


def capacity(budget, n):
    units = (budget - 2.25) * 4 * n
    assert units == int(units)
    return int(units)


def describe(state, arch):
    layers, _, heads = prior.SHAPES[arch]
    if state is None:
        return dict(actual_bpe=16., K=[0]*4, V=[0]*4)
    assert len(state) == layers * 2 * heads and set(state) <= set(range(4))
    counts = [[0]*4 for _ in range(2)]
    for i, c in enumerate(state):
        counts[(i // heads) % 2][c] += 1
    return dict(actual_bpe=2.25 + cost(state) / (4 * len(state)), K=counts[0], V=counts[1])


def uniform(arch, pair):
    if pair is None:
        return None
    layers, _, heads = prior.SHAPES[arch]
    return [c for _ in range(layers) for c in pair for _ in range(heads)]


def load_model(arch):
    torch.manual_seed(42)
    assert torch.cuda.is_bf16_supported()
    path = prior.PATHS[arch]
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, local_files_only=True, dtype=DTYPE,
                attn_implementation="sdpa").eval().requires_grad_(False).to("cuda")
    assert all(p.dtype == DTYPE for p in model.parameters())
    c = model.config
    assert (c.num_hidden_layers, 2, c.num_key_value_heads) == prior.SHAPES[arch]
    assert c.hidden_size // c.num_attention_heads == 128
    eos = model.generation_config.eos_token_id
    frozen.EOS = set(eos if isinstance(eos, list) else [eos])
    return model, tok


def cache(x):
    layers, _, heads = x.shape[:3]
    assert x.dtype == DTYPE
    return DynamicCache([(k, v) for k, v in x.view(layers, 2, 1, heads, 3840, 128).unbind(0)])


def check_cache(kv):
    assert all(l.keys.dtype == l.values.dtype == DTYPE for l in kv.layers)


def log_probs(model, s, hidden):
    assert hidden.dtype == DTYPE
    if s["query_len"]:
        logits = model.lm_head(hidden[:, s["query_len"] - 1:])[0].float()
    else:
        logits = torch.cat((s["prefix_logit"], model.lm_head(hidden)[0].float()))
    return logits.log_softmax(-1)


def full(model, s, x):
    kv = cache(x)
    hidden = model.model(input_ids=s["teacher"], past_key_values=kv, use_cache=True).last_hidden_state
    check_cache(kv)
    assert kv.get_seq_length() == 3840 + s["teacher"].shape[1]
    return log_probs(model, s, hidden)


def prepare(model, tok, source_tok, arch, task, meta, specs):
    prefix, query, labels, expected, _, offset = prior.make_sample_ids(tok, source_tok, arch, task, meta, specs)
    tokens = lambda seq: torch.tensor([seq], device="cuda", dtype=torch.long)
    out = model.model(input_ids=tokens(prefix), use_cache=True)
    check_cache(out.past_key_values)
    fp = torch.stack([torch.stack((l.keys[0], l.values[0])) for l in out.past_key_values.layers])
    fp = fp.reshape(*prior.SHAPES[arch], 30, 128, 128)
    s = dict(id=meta["id"], query_len=len(query), query=tokens(query), teacher=tokens(query + labels[:-1]),
             labels=tokens(labels)[0], expected=expected, source_character=offset,
             prefix_logit=model.lm_head(out.last_hidden_state[:, -1]).float())
    del out
    assert fp.dtype == DTYPE and all(l.isfinite().all().item() for l in fp)
    s["ref"] = full(model, s, fp)
    assert s["ref"].shape[0] == len(labels) and s["ref"].isfinite().all()
    s["prob"] = s["ref"].exp()
    return s, fp


def bank(fp):
    variants = []
    for fmt in STATES:
        x = fp.clone()
        for layer in range(len(x)):
            for kv in (0, 1):
                pool = fp[layer, kv, :, 1:29]
                x[layer, kv, :, 1:29] = frozen.quantize(pool, fmt, kv)
        assert torch.equal(x[:, :, :, 0], fp[:, :, :, 0])
        assert torch.equal(x[:, :, :, 29], fp[:, :, :, 29])
        assert all(l.isfinite().all().item() for l in x)
        variants.append(x.flatten(0, 2))
    return variants


def mixed(variants, state, arch):
    x = torch.stack([variants[c][i] for i, c in enumerate(state)])
    return x.view(*prior.SHAPES[arch], 30, 128, 128)


def divergence(logp, s):
    return (s["prob"] * (s["ref"] - logp)).sum(-1).mean().item()


def decode(model, tok, s, x):
    kv, ids, answer = cache(x), s["query"], []
    for _ in range(48):
        last = model.model(input_ids=ids, past_key_values=kv, use_cache=True).last_hidden_state[:, -1:]
        logits = model.lm_head(last)
        assert logits.isfinite().all()
        ids = logits.argmax(-1)
        token = ids.item()
        if token in frozen.EOS:
            break
        answer.append(token)
        if "\n" in tok.decode(answer, skip_special_tokens=True):
            break
    check_cache(kv)
    line = tok.decode(answer, skip_special_tokens=True).partition("\n")[0]
    grade = frozen.grade(line, s["expected"])
    return dict(Ordered_EM=grade["Ordered_EM"], Needle_Recall=grade["Needle_Recall"], first_line=line)


def measure(model, tok, s, x):
    logp = full(model, s, x)
    row = dict(id=s["id"], KLD=divergence(logp, s))
    if s["expected"] is None:
        row["PPL"] = math.exp(-logp.gather(1, s["labels"][:, None]).mean().item())
    else:
        row.update(decode(model, tok, s, x))
    return row


def capture(model, s, x):
    inputs = []

    def save(layer, args, kwargs):
        inputs.append((args[0], {k: v for k, v in kwargs.items() if k != "past_key_values"}))

    layers = model.model.layers
    hooks = [layer.register_forward_pre_hook(save, with_kwargs=True) for layer in layers]
    try:
        kld = divergence(full(model, s, x), s)
    finally:
        for hook in hooks:
            hook.remove()
    assert len(inputs) == len(layers)
    return kld, inputs


def replay(model, s, x, inputs, start):
    kv = cache(x)
    hidden = inputs[start][0]
    for index in range(start, len(inputs)):
        hidden = model.model.layers[index](hidden, past_key_values=kv, **inputs[index][1])
    return divergence(log_probs(model, s, model.model.norm(hidden)), s)


class Run:
    def __init__(self, args):
        self.work, self.arch, self.task = args.work, args.arch, args.task
        self.cfg, self.specs, source = prior.prev.load_inputs(prior.EXP02)
        assert source == prior.SOURCE
        self.n = math.prod(prior.SHAPES[self.arch])
        self.folder = self.work / (self.arch + "-" + self.task)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.model, self.tok = load_model(self.arch)
        self.source_tok = self.tok if self.arch == "qwen" else AutoTokenizer.from_pretrained(
            prior.PATHS["qwen"], local_files_only=True)

    def sample(self, meta):
        return prepare(self.model, self.tok, self.source_tok, self.arch, self.task, meta, self.specs)

    def evaluate(self, label, part, states):
        path = self.folder / (label + ".json")
        if path.exists():
            data = frozen.read(path)
            assert data["states"] == states and data["split"] == part
            return data
        torch.cuda.reset_peak_memory_stats()
        start = time.monotonic()
        rows, offsets = defaultdict(list), {}
        for meta in self.cfg["samples"][self.task][part]:
            s, fp = self.sample(meta)
            variants = bank(fp)
            if s["source_character"] is not None:
                offsets[s["id"]] = s["source_character"]
            for key, state in states.items():
                x = fp if state is None else mixed(variants, state, self.arch)
                row = measure(self.model, self.tok, s, x)
                if state is None:
                    assert row["KLD"] == 0.
                rows[key].append(row)
                del x
            del s, fp, variants
        ids = self.cfg["splits"][self.task][part]
        metrics = {key: dict(**prior.summarize(values, self.task, ids), **describe(states[key], self.arch))
                   for key, values in rows.items()}
        failed = {r["id"]: r["first_line"] for r in rows.get("BF16", []) if r.get("Ordered_EM") == 0}
        data = dict(states=states, metrics=metrics, split=part, failed_lines=failed, offsets=offsets,
                    runtime=frozen.runtime(start), env=frozen.environment(), template=prior.template_parts(self.tok))
        write(path, data)
        return data

    def scan(self, label, state, pairs, audit=False):
        path = self.folder / (label + ".json")
        fingerprint = dict(state=state, pairs=[list(p) for p in pairs])
        if path.exists():
            data = frozen.read(path)
            assert all(data[k] == v for k, v in fingerprint.items())
            return data
        audit_indices = set(random.Random(42).sample(range(len(pairs)), 3)) if audit else set()
        heads = prior.SHAPES[self.arch][2]
        rows = []
        for index, meta in enumerate(self.cfg["samples"][self.task][CAL]):
            shard = self.folder / "scratch" / label / f"{index:02d}.json"
            if shard.exists():
                row = frozen.read(shard)
                assert row["id"] == meta["id"] and row["fingerprint"] == fingerprint
                rows.append(row)
                continue
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats()
            s, fp = self.sample(meta)
            variants = bank(fp)
            del fp
            x = mixed(variants, state, self.arch)
            anchor, inputs = capture(self.model, s, x)
            scores, errors = [], []
            flat = x.flatten(0, 2)
            for j, (slot, target) in enumerate(pairs):
                flat[slot].copy_(variants[target][slot])
                result = replay(self.model, s, x, inputs, slot // (2 * heads))
                if j in audit_indices:
                    error = abs(result - divergence(full(self.model, s, x), s))
                    assert error < 1e-6, (meta["id"], slot, target, error)
                    errors.append(error)
                scores.append(result)
                flat[slot].copy_(variants[state[slot]][slot])
            del flat, x, variants, inputs, s
            row = dict(id=meta["id"], anchor=anchor, scores=scores, errors=errors,
                       runtime=frozen.runtime(start), fingerprint=fingerprint)
            write(shard, row)
            rows.append(row)
            print(label, index+1, "/16", round(row["runtime"]["runtime_seconds"], 1), flush=True)
        losses = [r["anchor"] for r in rows]
        mean = statistics.fmean(losses)
        data = dict(**fingerprint, cal_kld=mean, cal_max_sample_share=max(losses)/sum(losses) if sum(losses) else 0.,
                    gains=[mean-statistics.fmean(values) for values in zip(*(r["scores"] for r in rows))],
                    tested_pairs=len(pairs), cache_max_abs_error=max((e for r in rows for e in r["errors"]), default=None),
                    audited_pairs=[pairs[i] for i in sorted(audit_indices)],
                    runtime=dict(runtime_seconds=sum(r["runtime"]["runtime_seconds"] for r in rows),
                                 peak_vram_allocated_bytes=max(r["runtime"]["peak_vram_allocated_bytes"] for r in rows)))
        write(path, data)
        return data

    def initial(self):
        grid = {k: uniform(self.arch, v) for k, v in GRID.items()
                if (self.arch, self.task) != ("llama", "B") or k in ("BF16", "2g128")}
        self.evaluate("baseline", VAL, grid)
        if (self.arch, self.task) != ("llama", "B"):
            self.scan("round0", [0]*self.n, [(s, c) for s in range(self.n) for c in (1, 2, 3)], audit=True)


def segments(state, allowed, data):
    by_slot = defaultdict(dict)
    for (slot, c), gain in zip(data["pairs"], data["gains"], strict=True):
        if c in allowed and c > state[slot] and gain > 0:
            by_slot[slot][c] = gain
    ordered = []
    for slot, gains in by_slot.items():
        gains[state[slot]] = 0.
        hull = []
        for c in sorted(gains):
            if hull and gains[c] <= gains[hull[-1]]:
                continue
            while len(hull) >= 2:
                a, b = hull[-2:]
                if (gains[b]-gains[a])*(UNITS[c]-UNITS[b]) > (gains[c]-gains[b])*(UNITS[b]-UNITS[a]):
                    break
                hull.pop()
            hull.append(c)
        for a, b in zip(hull, hull[1:]):
            slope = (gains[b] - gains[a]) / (UNITS[b] - UNITS[a])
            ordered.append((-slope, slot, a, b))
    return sorted(ordered)


def advance(anchor, ordered, budget):
    state = list(anchor)
    cap, spent = capacity(budget, len(state)), cost(state)
    events = []
    for _, slot, a, b in ordered:
        delta = UNITS[b] - UNITS[a]
        if state[slot] == a and spent + delta <= cap:
            state[slot] = b
            spent += delta
            events.append([slot, b])
    saturated = spent < cap and not any(state[slot] == a for _, slot, a, b in ordered)
    return state, events, saturated


def verify_budget(state, budget, saturated=False):
    gap = capacity(budget, len(state)) - cost(state)
    assert gap >= 0 and (saturated or gap <= .005 * 4 * len(state)), (budget, gap, len(state))


def key(budget):
    return f"{budget:.3f}"


def frontier(run, track):
    all_budgets = QWEN_BUDGETS if run.arch == "qwen" else ANCHORS[1:]
    allowed = TRACKS[track]
    state = [0] * run.n
    states, saturation, history, diag = {}, {}, [], []
    stopped = False
    for stage, (before, after) in enumerate(zip(ANCHORS, ANCHORS[1:])):
        if track == "Head_g" and after > 3:
            break
        ticks = [b for b in all_budgets if before < b <= after]
        if stopped:
            for b in ticks:
                states[key(b)], saturation[key(b)] = state.copy(), True
            continue
        pairs = [(s, c) for s, current in enumerate(state) for c in allowed if c > current]
        if not stage:
            data = frozen.read(run.folder / "round0.json")
            assert data["state"] == state and len(data["pairs"]) == run.n * 3
        else:
            if track == "Head_g" and ticks == [3.]:
                pairs = []
            data = run.scan(f"{track}-round{stage}", state, pairs)
        ordered = segments(state, allowed, data)
        anchor = state.copy()
        for b in ticks:
            if track == "Head_g" and b == 3.:
                # The specified uniform endpoint is evaluated directly.
                chosen, events, sat = [2]*run.n, [[s, 2] for s, c in enumerate(anchor) if c < 2], False
            else:
                chosen, events, sat = advance(anchor, ordered, b)
            verify_budget(chosen, b, sat)
            states[key(b)], saturation[key(b)] = chosen, sat
            if b == after:
                state, stopped = chosen, sat
                history.extend(events)
        diag.append(dict(anchor_target_bpe=before, anchor_actual_bpe=describe(anchor, run.arch)["actual_bpe"],
                         next_target_bpe=after, cal_kld=data["cal_kld"], cal_max_sample_share=data["cal_max_sample_share"],
                         tested_pairs=data["tested_pairs"], track_pairs=len(pairs), shared_round0=stage == 0,
                         early_saturated=stopped, target_saturation={key(b): saturation[key(b)] for b in ticks}))
    val = run.evaluate(track+"-val", VAL, states)
    write(run.folder / (track+".json"), dict(states=states, saturation=saturation, events=history,
                                              diag=diag, metrics=val["metrics"]))


def choose_swaps(anchor, budget, data, saturated):
    downs, ups = [], []
    for (s, c), gain in zip(data["pairs"], data["gains"], strict=True):
        delta = UNITS[c] - UNITS[anchor[s]]
        if delta < 0:
            downs.append((gain/delta, s, c, -gain, -delta))
        else:
            ups.append((-gain/delta, s, c, gain, delta))
    state, used, moves = anchor.copy(), set(), []
    cap, spent = capacity(budget, len(state)), cost(state)
    downs.sort()
    ups.sort()

    def feasible():
        for loss_rate, down, low, loss, freed in downs:
            if down in used:
                continue
            for negative_rate, up, high, gain, required in ups:
                if -negative_rate <= loss_rate:
                    break
                new_spent = spent - freed + required
                if up == down or up in used or gain <= loss or new_spent > cap:
                    continue
                if not saturated and cap - new_spent > .005 * 4 * len(state):
                    continue
                yield down, low, up, high, new_spent

    while len(used) < 16:
        best = next(feasible(), None)
        if best is None:
            break
        down, low, up, high, spent = best
        state[down], state[up] = low, high
        used.update((down, up))
        moves.append([down, low, up, high])
    verify_budget(state, budget, saturated)
    return state, moves


def swap(run):
    assert (run.arch, run.task) == ("qwen", "A")
    source = frozen.read(run.folder / "Head_joint.json")
    states, summary, records = {}, {}, {}
    for budget in SWAPS:
        k = key(budget)
        anchor = source["states"][k]
        pairs = [(s, c) for s, current in enumerate(anchor) for c in (current-1, current+1) if 0 <= c <= 3]
        data = run.scan("swap-"+k, anchor, pairs)
        chosen, moves = choose_swaps(anchor, budget, data, source["saturation"][k])
        states[k+"-before"], states[k+"-after"] = anchor, chosen
        summary[k] = dict(swapped_slots=2*len(moves), exchanges=moves, tested_pairs=len(pairs))
    cal = run.evaluate("swap-cal", CAL, states)["metrics"]
    val = run.evaluate("swap-val", VAL, {k: v for k, v in states.items() if k.endswith("-after")})["metrics"]
    for budget in SWAPS:
        k = key(budget)
        records[k] = dict(swapped_slots=summary[k]["swapped_slots"])
        for split, left, right in ((CAL, cal[k+"-before"], cal[k+"-after"]),
                                   (VAL, source["metrics"][k], val[k+"-after"])):
            delta = {m: {f: right[m][f] - left[m][f] for f in ("mean", "median")} for m in ("KLD", "PPL")}
            records[k][split] = dict(before=left, after=right, delta=delta)
            summary[k][split] = {m: right[m]["mean"] - left[m]["mean"] for m in ("KLD", "PPL")}
    write(run.folder / "swap.json", dict(metrics=records, diag=summary, states=states))


def balanced(streams, n, budget):
    state, charged, cursor = [0]*n, [0, 0], [0, 0]
    cap = capacity(budget, n)
    while sum(charged) < cap:
        live = [side for side in (0, 1) if cursor[side] < len(streams[side])]
        if not live:
            break
        side = min(live, key=lambda side: (charged[side], side))
        slot, c = streams[side][cursor[side]]
        cursor[side] += 1
        delta = UNITS[c] - UNITS[state[slot]]
        if 0 < delta <= cap - sum(charged):
            state[slot] = c
            charged[side] += delta
    assert cost(state) == sum(charged)
    return state


def transfer(run):
    assert run.arch == "qwen"
    lut_by_track, result = {}, {}
    for track in ("Head_b", "Head_joint"):
        a, b = [frozen.read(run.work / ("qwen-"+task) / (track+".json")) for task in ("A", "B")]
        origin, name = (b, "LUT_B") if run.task == "A" else (a, "LUT_A")
        states = {}
        for budget in TRANSFER:
            k = key(budget)
            states[name+"-"+k] = origin["states"][k]
            joint = balanced((a["events"], b["events"]), run.n, budget)
            verify_budget(joint, budget, a["saturation"][k] and b["saturation"][k])
            states["LUT_A+B-"+k] = joint
        val = run.evaluate("transfer-"+track, VAL, states)
        result[track], lut_by_track[track] = val["metrics"], states
    write(run.folder / "transfer.json", dict(states=lut_by_track, metrics=result))


def merge(work):
    cfg, specs, source = prior.prev.load_inputs(prior.EXP02)
    old_config = prior.ROOT / prior.NAME / "out/config.yaml"
    previous = frozen.read(old_config)
    assert prior.digest(old_config) == "28df1cc76e7bf1633bf517e3b5bd87d16f9d447293ac63b95a93c098e16dfbec"
    assert prior.digest(prior.EXP02 / "config.yaml") == "a50a784e6c586f33164efea26f661aea76cce79a5d6e1c44e4e6bb0691fbdb85"
    assert previous["samples"] == cfg["samples"] and not cfg["test_split_touched"]
    assert previous["qwen_source_manifest_sha256"] == prior.digest(source / "model-manifest.json")
    for arch, path in prior.PATHS.items():
        meta = previous["models"][prior.NAMES[arch]]
        assert prior.digest(path / "model.safetensors.index.json") == meta["weight_index_sha256"]
        assert prior.digest(path / "tokenizer_config.json") == meta["tokenizer_config_sha256"]

    modules = ("module_0_baselines", "module_1_qwen", "module_2_swap", "module_3_transfer", "module_4_llama")
    metrics = {m: {} for m in modules}
    lut = {m: {} for m in modules[1:]}
    diag = dict(reanchors={}, swap={}, self_check={}, runtime={})
    cache_errors, environments, offsets = {}, {}, {}
    frontiers = {}

    def check_row(row, state, arch, task, part):
        assert all(row[k] == v for k, v in describe(state, arch).items())
        ids = cfg["splits"][task][part]
        assert len(ids) == 16
        if task == "A":
            assert set(row["KLD"]) == {"mean", "median", "std", "max"} and set(row["PPL"]) == {"mean", "median"}
            assert row["max_sample_id"] in ids and row["max_kld"] == row["KLD"]["max"]
        else:
            assert set(row["KLD"]) == {"mean", "median"} and 0 <= row["Needle_Recall"] <= 1
            assert set(row["failed_sample_ids"]) <= set(ids)
            assert len(set(row["failed_sample_ids"])) == 16 * (1-row["Ordered_EM"])

    for arch, task in (("llama", "B"), ("qwen", "A"), ("qwen", "B"), ("llama", "A")):
        slug, name = arch+"-"+task, prior.NAMES[arch]
        folder = work / slug
        base = frozen.read(folder / "baseline.json")
        n = math.prod(prior.SHAPES[arch])
        grid = {"BF16", "2g128"} if slug == "llama-B" else set(GRID)
        assert set(base["metrics"]) == grid and base["split"] == VAL
        assert base["template"] == previous["native_template_parts"][name]
        for k, row in base["metrics"].items():
            check_row(row, uniform(arch, GRID[k]), arch, task, VAL)
        assert all(v == 0. for v in base["metrics"]["BF16"]["KLD"].values())
        metrics[modules[0]].setdefault(name, {})[task] = base["metrics"]
        if arch == "llama":
            assert base["offsets"] == previous["llama_source_character_offsets"][task]
            offsets[task] = {VAL: base["offsets"]}
        environments[slug] = base["env"]
        for file in sorted(folder.glob("*.json")):
            stage_data = frozen.read(file)
            if "runtime" in stage_data:
                diag["runtime"][slug+"/"+file.stem] = stage_data["runtime"]
        if slug == "llama-B":
            bf, low = (base["metrics"][k] for k in ("BF16", "2g128"))
            assert set(base["failed_lines"]) == set(bf["failed_sample_ids"])
            diag["llama_B_gate"] = dict(BF16=bf, uniform_2g128=low, BF16_failed_first_lines=base["failed_lines"],
                                        passed=bf["Ordered_EM"] >= .9375 and low["Ordered_EM"] <= .625)
            continue
        module = modules[1] if arch == "qwen" else modules[4]
        root = frozen.read(folder / "round0.json")
        assert root["tested_pairs"] == 3*n and len(set(map(tuple, root["audited_pairs"]))) == 3
        assert 0 <= root["cache_max_abs_error"] < 1e-6
        cache_errors[slug] = dict(pairs=root["audited_pairs"], max_abs_error=root["cache_max_abs_error"])
        diag["reanchors"][slug], metrics[module][task], lut[module][task] = {}, {}, {}
        for track, allowed in TRACKS.items():
            f = frozen.read(folder / (track+".json"))
            budgets = QWEN_BUDGETS if arch == "qwen" else ANCHORS[1:]
            ticks = [b for b in budgets if track != "Head_g" or b <= 3.]
            assert set(f["states"]) == set(f["metrics"]) == set(map(key, ticks))
            for b in ticks:
                k, state = key(b), f["states"][key(b)]
                verify_budget(state, b, f["saturation"][k])
                assert set(state) <= set(allowed)
                check_row(f["metrics"][k], state, arch, task, VAL)
                if track == "Head_g" and b == 3. and not f["saturation"][k]:
                    assert state == [2]*n
            replayed = [0]*n
            for slot, c in f["events"]:
                assert replayed[slot] < c
                replayed[slot] = c
            assert replayed == f["states"][key(ticks[-1])]
            for row in f["diag"]:
                assert 0 < row["cal_max_sample_share"] <= 1 and row["cal_kld"] > 0
            diag["reanchors"][slug][track] = f["diag"]
            metrics[module][task][track], lut[module][task][track] = f["metrics"], f["states"]
            frontiers[arch, task, track] = f

    swap_data = frozen.read(work / "qwen-A/swap.json")
    f = frontiers["qwen", "A", "Head_joint"]
    for budget in SWAPS:
        k = key(budget)
        before, after = [swap_data["states"][k+suffix] for suffix in ("-before", "-after")]
        assert before == f["states"][k]
        changed = sum(a != b for a, b in zip(before, after, strict=True))
        record = swap_data["metrics"][k]
        assert changed == record["swapped_slots"] <= 16 and changed % 2 == 0
        assert all(abs(a-b) <= 1 for a, b in zip(before, after))
        verify_budget(after, budget, f["saturation"][k])
        for part in (CAL, VAL):
            check_row(record[part]["before"], before, "qwen", "A", part)
            check_row(record[part]["after"], after, "qwen", "A", part)
        assert record[VAL]["before"] == f["metrics"][k]
    metrics[modules[2]], lut[modules[2]], diag["swap"] = swap_data["metrics"], swap_data["states"], swap_data["diag"]
    for task, other in (("A", "B"), ("B", "A")):
        x = frozen.read(work / ("qwen-"+task) / "transfer.json")
        for track in ("Head_joint", "Head_b"):
            a, b = [frontiers["qwen", t, track] for t in ("A", "B")]
            expected = {}
            for budget in TRANSFER:
                k = key(budget)
                joint = balanced((a["events"], b["events"]), 224, budget)
                verify_budget(joint, budget, a["saturation"][k] and b["saturation"][k])
                expected["LUT_A+B-"+k] = joint
                expected["LUT_"+other+"-"+k] = frontiers["qwen", other, track]["states"][k]
            assert x["states"][track] == expected and set(x["metrics"][track]) == set(expected)
            for label, state in expected.items():
                check_row(x["metrics"][track][label], state, "qwen", task, VAL)
        metrics[modules[3]][task], lut[modules[3]][task] = x["metrics"], x["states"]

    # Reconstruct the frozen source-character coordinate for Llama Cal as well.
    tok, source_tok = [AutoTokenizer.from_pretrained(prior.PATHS[a], local_files_only=True) for a in ("llama", "qwen")]
    offsets["A"][CAL] = {meta["id"]: prior.make_sample_ids(tok, source_tok, "llama", "A", meta, specs)[-1]
                          for meta in cfg["samples"]["A"][CAL]}
    config = {k: previous[k] for k in ("seed", "test_split_touched", "models", "qwen_source_manifest_sha256",
              "llama_revision", "weights_frozen", "attention", "context_max", "prefix", "page_tokens", "protected",
              "controllable_pages", "controllable_tokens", "splits", "samples", "data_source", "native_template_parts",
              "task_A", "task_B")}
    config["task_A"]["reference"] = "Teacher-forced KL(BF16 || candidate), full vocabulary at each of 256 targets"
    config.update(experiment=NAME, dtype="bfloat16", reference_dtype="bfloat16", protected_dtype="bfloat16",
                  reconstruction_dtype="bfloat16", state_encoding=[prior.fmt(c) for c in STATES],
                  slot_order=["layer", "K/V", "KV head"], llama_source_character_offsets=offsets,
                  formats={k: dict(K="BF16" if v is None else prior.fmt(STATES[v[0]]),
                                   V="BF16" if v is None else prior.fmt(STATES[v[1]]),
                                   bpe=16. if v is None else 2.25+(UNITS[v[0]]+UNITS[v[1]])/8) for k,v in GRID.items()},
                  quantizer=dict(K="per-channel, page token axis", V="per-token, head_dim axis",
                                 arithmetic="FP32 asymmetric min/max, scale floor 1e-8, round ties-to-even",
                                 metadata_bits=32, bpe_denominator="controllable pool only"),
                  allocation=dict(objective="equal-sample mean cal forward KLD", allowed_states=TRACKS,
                                  state_delta_quarter_bits=UNITS, anchors=ANCHORS, round0_shared=True,
                                  budgets_Qwen=QWEN_BUDGETS, budgets_Llama=ANCHORS[1:], Head_g_end=3.,
                                  intermediate="independent budget truncation from same scanned anchor",
                                  solver="positive-gain upper concave envelope, decreasing slope, predecessor must fit",
                                  early_stop="no further positive envelope segment across slots",
                                  cal_max_sample_share="largest anchor sample KLD divided by sum of all 16",
                                  calibration_decode=False, max_non_saturated_bpe_gap=.005),
                  swap=dict(budgets=SWAPS, rounds=1, maximum_changed_slots=16,
                            rule="lowest loss/bit with highest feasible gain/bit, strictly positive predicted pair gain, disjoint adjacent moves"),
                  transfer=dict(budgets=TRANSFER, tracks=["Head_b", "Head_joint"],
                                merge="lower realized bits charged first, take maximum per slot, skip over-budget events"),
                  gate=dict(split=VAL, model=prior.NAMES["llama"], diagnostic_only=True,
                            min_BF16_Ordered_EM=.9375, max_2g128_Ordered_EM=.625),
                  cache_check=dict(seed=42, pairs_per_model_task=3, samples_per_pair=16, absolute_KLD_limit=1e-6),
                  environment=environments, batch_size=1, frozen_exp02_config_sha256=prior.digest(prior.EXP02/"config.yaml"),
                  frozen_exp04_config_sha256=prior.digest(old_config), plugin_sha256=prior.digest(Path(__file__)),
                  defaults=["Stable ties by flat slot and target state. A wins ties in charged transfer bits.",
                            "Count each changed swap slot once. Preserve the specified budget tolerance for each accepted pair.",
                            "Use the locked source character across tokenizers and EXP-02 shared prefill logit for the first suffix target."])
    diag["self_check"] = dict(status="passed", test_split_touched=False, dtype="bfloat16", BF16_self_KLD=0.,
                              all_finite=True, protected_BF16=True, cache_checks=cache_errors, LUT_budgets_verified=True)
    out = work/"out"
    out.mkdir(exist_ok=True)
    for file, data in (("config.yaml", config), ("metrics.json", metrics), ("diag.log", diag)):
        frozen.dump(out/file, data)
    write(out/"luts.json", dict(encoding=config["state_encoding"], slot_order=config["slot_order"], **lut))
    assert {p.name for p in out.iterdir()} == {"config.yaml", "metrics.json", "diag.log", "luts.json"}
    print("self-check passed")


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=prior.ROOT / NAME)
    parser.add_argument("--arch", choices=("qwen", "llama"))
    parser.add_argument("--task", choices=("A", "B"))
    parser.add_argument("--stage", choices=("initial", "frontier", "swap", "transfer", "merge"), required=True)
    parser.add_argument("--track", choices=tuple(TRACKS))
    args = parser.parse_args()
    if args.stage == "merge":
        return merge(args.work)
    assert args.arch and args.task
    run = Run(args)
    if args.stage == "initial":
        run.initial()
    elif args.stage == "frontier":
        assert args.track and (run.arch, run.task) != ("llama", "B")
        frontier(run, args.track)
    elif args.stage == "swap":
        swap(run)
    elif args.stage == "transfer":
        transfer(run)


if __name__ == "__main__":
    main()
