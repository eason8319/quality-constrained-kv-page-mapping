"""EXP-08. Run with --stage prepare on CPU, then --stage all on one RTX 4090."""
import argparse
import gc
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import transformers
from transformers import AutoTokenizer, DynamicCache

NAME = "EXP-08_recency_scaling_and_clean_downstream"
ARCHES = ("qwen", "llama")
ROOT = Path.home() / "workspace"
EXP07 = "EXP-07_2state_extrapolation_and_layer_baseline"
EXP06 = "EXP-06_bg_equal_byte_verdict"
sys.path.append(str(ROOT / EXP07))
import exp_07_2state_extrapolation_and_layer_baseline as e07

e05 = e07.e05
prior = e07.prior
A_KEY = "module_a_recency_scaling"
B_KEY = "module_b_uuid_niah"
C_KEY = "module_c_clean_downstream"
GRID = ("BF16", "2g128", "Layer_b@2.625", "Refined_b@2.625", "2g32",
        "Layer_b@3.000", "Refined_b@3.000", "Head_b+g@3.000",
        "K4g128_V2g128", "Refined_b@3.250")


def read_doc(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def policies08(arch, tables07, tables06):
    states = {}
    for name in GRID:
        if name in e05.GRID:
            states[name] = e05.uniform(arch, e05.GRID[name])
        else:
            family, bpe = name.split("@")
            table = (tables06["models"][prior.NAMES[arch]] if family == "Head_b+g"
                     else tables07["models"][arch])
            states[name] = table[family][bpe]
    costs = {name: sum(4608 + 512 * e05.UNITS[c] for c in states[name])
             for name in ("2g32", "Layer_b@3.000", "Refined_b@3.000", "Head_b+g@3.000")}
    if set(costs.values()) != {math.prod(prior.SHAPES[arch]) * 6144}:
        raise ValueError(f"{arch}: unequal controlled bytes per page: {costs}")
    return states, costs


def cache_pairs(cache):
    return tuple((layer.keys, layer.values) for layer in cache.layers)


def stage2_cache(base, choices):
    layers = []
    for layer, pair in enumerate(base):
        parts = []
        for kv, raw in enumerate(pair):
            if len(choices) == 1 and choices[0] is None:
                parts.append(raw)
                continue
            dest = raw.expand(len(choices), -1, -1, -1).clone()
            for index, state in enumerate(choices):
                codes = e07._ds_slice_policy(state, layer, kv, raw.size(1))
                e07._ds_quantize_range(dest[index], 128, raw.size(2), codes, kv)
            parts.append(dest)
        layers.append(tuple(parts))
    return DynamicCache(layers)


def answer_lprobs(model, live, first, labels):
    if len(labels) == 1:
        return first.float().log_softmax(-1)
    teacher = DynamicCache(cache_pairs(live))
    ids = torch.tensor([labels[:-1]], device=model.device).expand(first.size(0), -1)
    hidden = model.model(input_ids=ids, past_key_values=teacher, use_cache=True).last_hidden_state
    logits = torch.cat((first, model.lm_head(hidden)), dim=1)
    return logits.float().log_softmax(-1)


def greedy08(model, tok, live, first, cap, stop_newline):
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    seqs = [[] for _ in range(first.size(0))]
    active = [True] * len(seqs)
    logits = first
    valid = torch.ones((), dtype=torch.bool, device=first.device)
    for step in range(cap):
        valid &= torch.isfinite(logits.abs().amax())
        picked = logits.argmax(-1)
        for row, token in enumerate(picked.flatten().tolist()):
            if active[row]:
                if token in eos:
                    active[row] = False
                else:
                    seqs[row].append(token)
                    if stop_newline and "\n" in tok.decode(seqs[row], skip_special_tokens=True):
                        active[row] = False
        if step + 1 == cap or not any(active):
            break
        hidden = model.model(input_ids=picked, past_key_values=live, use_cache=True).last_hidden_state
        logits = model.lm_head(hidden)
    if not valid.item():
        raise ValueError("Nonfinite decoding logits")
    texts = [tok.decode(ids, skip_special_tokens=True) for ids in seqs]
    return [text.split("\n", 1)[0] for text in texts] if stop_newline else texts


@torch.inference_mode()
def evaluate08(model, tok, prompt_ids, names, states, *, cap, stop_newline=False,
               labels=None, reference_first=False):
    """Evaluate a gate or the remaining policies. Only stage two supplies answer logits."""
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=model.device)
    end = (len(prompt_ids) // 128 - 1) * 128
    sample_first = None
    if reference_first:
        full = model.model(input_ids=ids, use_cache=False).last_hidden_state
        sample_first = model.lm_head(full[:, -1:]).argmax(-1).item()
        del full
    prefix = model.model(input_ids=ids[:, :end], use_cache=True).past_key_values
    e05.check_cache(prefix)
    base = cache_pairs(prefix)
    reference = None
    results = {}
    first_matches = None
    # Evaluate the BF16 KL reference alone so it is identical in gate and grid passes.
    compare = labels is not None
    schedule = (["BF16"] if compare or "BF16" in names else []) + [n for n in names if n != "BF16"]
    width = 1 if len(prompt_ids) > 8192 else 2
    groups = []
    if schedule and schedule[0] == "BF16":
        groups.append(["BF16"])
        schedule = schedule[1:]
    groups.extend(schedule[i:i + width] for i in range(0, len(schedule), width))
    for group in groups:
        live = stage2_cache(base, [states[n] for n in group])
        tail = ids[:, end:].expand(len(group), -1)
        hidden = model.model(input_ids=tail, past_key_values=live, use_cache=True).last_hidden_state
        first = model.lm_head(hidden[:, -1:])
        del hidden
        e05.check_cache(live)
        if sample_first is not None and group == ["BF16"]:
            first_matches = (first.argmax(-1).item() == sample_first)
        divergences = [None] * len(group)
        if compare:
            logp = answer_lprobs(model, live, first, labels)
            if group == ["BF16"]:
                reference = logp
            divergences = (reference.exp() * (reference - logp)).sum(-1).mean(-1).tolist()
            del logp
            if not all(math.isfinite(value) for value in divergences):
                raise ValueError("Nonfinite UUID answer KLD")
        if group != ["BF16"] or "BF16" in names:
            texts = greedy08(model, tok, live, first, cap, stop_newline)
            for name, text, kl in zip(group, texts, divergences):
                results[name] = dict(text=text, KLD=kl)
        del live, first
    return results, first_matches


A_LENGTHS = (4096, 8192, 16384)
A_WINDOWS = (1, 2, 4, 8, 16)
A_POLICIES = ("BF16", "2g128", "2g32", "Layer_b@3.000", "Refined_b@3.000")


def a_config(records):
    return dict(
        samples=records, prefix_ranges={str(n): [16384 - n, 16128] for n in A_LENGTHS},
        suffix_range=[16128, 16384], W_tail=list(A_WINDOWS), policies=list(A_POLICIES),
        KLD="mean token KL(BF16 || policy) per book; population statistics across books",
        PPL="exp(mean gold-token NLL) per book; mean and median across books as in EXP-07",
        reducer="1-KLD_mean(W)/KLD_mean(1); null for zero denominator or unreached threshold",
        first_logit="EXP-07 dense-LM teacher-forcing convention, BF16 final prefix logit then 255 suffix inputs",
    )


def _a_quantized_copy(base, state):
    layers = []
    for layer, pair in enumerate(base):
        quantized = []
        for kv, raw in enumerate(pair):
            dest = raw.clone()
            heads, length = raw.shape[1:3]
            codes = e07._ds_slice_policy(state, layer, kv, heads)
            e07._ds_quantize_range(dest[0], 128, length - 128, codes, kv)
            quantized.append(dest)
        layers.append(tuple(quantized))
    return layers


def _a_book(model, prefix, labels, states):
    length = len(prefix)
    dev = model.device
    pre = model.model(input_ids=torch.tensor([prefix], device=dev), use_cache=True)
    base = tuple((layer.keys, layer.values) for layer in pre.past_key_values.layers)
    prefix_logit = model.lm_head(pre.last_hidden_state[:, -1]).float()
    del pre
    ref = e07._m2_lprobs(model, base, prefix_logit, [], labels, dev)
    prob = ref.exp()
    target = torch.tensor(labels, device=dev)[:, None]
    ref_ppl = math.exp(-ref.gather(1, target).mean().item())
    rows = {w: {"BF16": dict(KLD=0., PPL=ref_ppl)} for w in A_WINDOWS}
    for name in A_POLICIES[1:]:
        variant = _a_quantized_copy(base, states[name])
        previous = 1
        for w in A_WINDOWS:
            if w > previous:
                restore = slice(length - 128 * w, length - 128 * previous)
                for original, output in zip(base, variant):
                    for source, dest in zip(original, output):
                        dest[:, :, restore].copy_(source[:, :, restore])
            logp = e07._m2_lprobs(model, variant, prefix_logit, [], labels, dev)
            kld = (prob * (ref - logp)).sum(-1).mean().item()
            ppl = math.exp(-logp.gather(1, target).mean().item())
            if not math.isfinite(kld) or not math.isfinite(ppl):
                raise ValueError("Nonfinite PG-19 KLD or PPL")
            rows[w][name] = dict(KLD=kld, PPL=ppl)
            del logp
            previous = w
        del variant
    return rows


@torch.inference_mode()
def module_a(run, books, states, baseline, log):
    """books is the ordered sequence of (EXP-07 meta, 16384 model-native token IDs)."""
    lengths = {}
    for n in A_LENGTHS:
        by_window = {w: {k: [] for k in A_POLICIES} for w in A_WINDOWS}
        for meta, tokens in books:
            if len(tokens) != 16384:
                raise ValueError(f"{meta['id']}: expected frozen 16K slice, got {len(tokens)} tokens")
            result = _a_book(run.model, tokens[16384-n:16128], tokens[16128:], states)
            for w in A_WINDOWS:
                for name in A_POLICIES:
                    by_window[w][name].append(result[w][name])
        curves = {str(w): {name: e07._m2_summarize(rows) for name, rows in cells.items()}
                  for w, cells in by_window.items()}
        thresholds = {}
        for name in A_POLICIES:
            base_kl = curves["1"][name]["KLD"]["mean"]
            for w in A_WINDOWS:
                cell = curves[str(w)][name]
                cell["KLD_reduction_vs_W1"] = 1 - cell["KLD"]["mean"] / base_kl if base_kl else None
            thresholds[name] = {
                key: next((w for w in A_WINDOWS if base_kl and
                           curves[str(w)][name]["KLD_reduction_vs_W1"] >= threshold), None)
                for key, threshold in (("W50", .5), ("W70", .7))
            }
        head_vs_layer = {
            w: 1 - cells["Refined_b@3.000"]["KLD"]["mean"] / cells["Layer_b@3.000"]["KLD"]["mean"]
            if cells["Layer_b@3.000"]["KLD"]["mean"] else None
            for w, cells in curves.items()
        }
        lengths[str(n)] = dict(windows=curves, minimum_W=thresholds,
                               refined_vs_layer_KLD_reduction=head_vs_layer)
        log("module_a_length", arch=run.arch, length=n, n=len(books))
    reproduced = lengths["16384"]["windows"]["1"]
    errors = {metric: max(abs(reproduced[name][metric][key] - baseline[name][metric][key])
                          for name in A_POLICIES for key in reproduced[name][metric])
              for metric in ("KLD", "PPL")}
    return lengths, errors


# Module B. The text, UUIDs and target depth are paired across architectures.
import hashlib
import random
import re
import statistics
import uuid
from pathlib import Path


B_QUERY08 = "\nWhat is the special magic UUID for {key}? Output ONLY the UUID on one line."
B_NEEDLE08 = "One of the special magic UUIDs for {key} is: {value}."
B_UUID08 = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![0-9a-f])", re.I)
B_POLICIES08 = ("BF16", "2g128", "Layer_b@2.625", "Refined_b@2.625", "2g32",
                "Layer_b@3.000", "Refined_b@3.000", "Head_b+g@3.000",
                "K4g128_V2g128", "Refined_b@3.250")


def prepare_b08(config07, tokenizers):
    paths = config07['input_paths']
    roots = [Path(paths['frozen_pg19_books']), Path(paths['additional_pg19_books'])]
    sets = config07['module2']['samples']
    labels = ('niah_4k', 'niah_16k')
    result = {arch: dict(samples={k: [] for k in labels}) for arch in tokenizers}
    templates = {}
    for arch, tok in tokenizers.items():
        header, trailer = prior.template_parts(tok)
        templates[arch] = tok.encode(header, add_special_tokens=False), trailer
    records = {}
    for label in labels:
        for row in sets[label]['rows']:
            records.setdefault(row['id'], []).append((label, row))
    by_id = {arch: {} for arch in tokenizers}
    for doc, entries in records.items():
        candidates = [candidate for root in roots for candidate in (root / Path(doc).name, root / doc)]
        book = next((path for path in candidates if path.is_file()), None)
        if book is None:
            raise FileNotFoundError(f'Missing archived EXP-07 NIAH book {doc} under {roots}')
        text = book.read_bytes().decode('utf-8')
        for arch, tok in tokenizers.items():
            cached = {}
            header, trailer = templates[arch]
            for label, row in entries:
                prefix_len = sets[label]['prefix_tokens']
                qt, cs = row['source_qwen_start_token'], row['source_character_start']
                start_char = cs if arch == 'llama' else 0
                if start_char not in cached:
                    cached[start_char] = tok.encode(text[start_char:], add_special_tokens=False)
                start = qt if arch == 'qwen' else 0
                needed = prefix_len - len(header)
                passage = cached[start_char][start:start + needed]
                if len(passage) != needed:
                    raise ValueError(f'{doc} {arch} {label}: expected {needed} frozen source tokens')
                meta = dict(id=doc, source_qwen_start_token=qt, source_character_start=cs,
                            source_tokens_from_start=needed, prefix_tokens=prefix_len)
                by_id[arch][label, doc] = (meta, header + passage, trailer)
    for arch in result:
        for label in labels:
            result[arch]['samples'][label] = [by_id[arch][label, row['id']] for row in sets[label]['rows']]
    return result


def _b_rng08(doc, purpose):
    seed = hashlib.sha256(f'42/EXP-08/niah/{doc}/{purpose}'.encode()).digest()
    return random.Random(int.from_bytes(seed, 'big'))


def _b_uuids08(doc, count):
    rng = _b_rng08(doc, 'uuid')
    draw = lambda: str(uuid.UUID(int=rng.getrandbits(128), version=4))
    return [(draw(), draw()) for _ in range(count)]


def _b_pages08(label, tier):
    if label == 'niah_4k':
        return list(range(1, 29))
    if tier == 'reduced_28':
        return [1 + round(i * 123 / 27) for i in range(28)]
    return list(range(1, 125, 2 if tier == 'tier_1' else 1))


class BPageCapacity08(ValueError):
    pass


def _b_pair08(doc, arch, needles, tokenizers):
    # A perfect matching puts two complete, newline-separated sentences in every page.
    # If either model cannot represent this tier, the other can still run independently.
    import networkx as nx
    lengths = {}
    for model, tok in tokenizers.items():
        lengths[model] = [list(map(len, tok([s + ending for s in needles], add_special_tokens=False)['input_ids']))
                          for ending in ('\n', '')]
    def match(models):
        graph = nx.Graph()
        graph.add_nodes_from(range(len(needles)))
        for i in range(len(needles)):
            for j in range(i + 1, len(needles)):
                for a, b in ((i, j), (j, i)):
                    if all(lengths[m][0][a] + lengths[m][1][b] <= 128 for m in models):
                        graph.add_edge(i, j, order=(a, b))
                        break
        pairs = nx.max_weight_matching(graph, maxcardinality=True)
        return sorted(graph[a][b]['order'] for a, b in pairs)
    pairs = match(tuple(tokenizers))
    if 2 * len(pairs) < len(needles):
        pairs = match((arch,))
    if 2 * len(pairs) < len(needles):
        minimum = sum(map(min, zip(*lengths[arch])))
        raise BPageCapacity08(f'{arch} {doc}: 56 frozen UUID needles require >= {minimum} tokens; '
                              f'28 x 128 = 3584 available, maximum disjoint fitting pairs={len(pairs)}/28')
    return pairs


def _b_prompt08(arch, tok, raw, label, tier, tokenizers):
    meta, base, trailer = raw
    doc = meta['id']
    pages = _b_pages08(label, tier)
    double = label == 'niah_4k' and tier == 'tier_2'
    pairs = _b_uuids08(doc, len(pages) * (2 if double else 1))
    sentences = [B_NEEDLE08.format(key=key, value=value) for key, value in pairs]
    placements = _b_pair08(doc, arch, sentences, tokenizers) if double else [(i,) for i in range(len(pages))]
    # The first generated pair is the target at every density and on both models.
    # Its per-book relative depth is independent of the needle strings and tokenizer.
    depth = _b_rng08(doc, 'depth').random()
    slot = int(depth * len(pages))
    target_group = next(group for group in placements if 0 in group)
    placements.remove(target_group)
    _b_rng08(doc, 'placements').shuffle(placements)
    placements.insert(slot, target_group)
    prefix = base.copy()
    encode = lambda text: tok.encode(text, add_special_tokens=False)
    for page, group in zip(pages, placements):
        parts = [encode(sentences[i] + ('\n' if j + 1 < len(group) else '')) for j, i in enumerate(group)]
        size = sum(map(len, parts))
        if size > 128:
            raise BPageCapacity08(f'{arch} {doc}: page {page} needs {size} tokens, capacity 128')
        at = page * 128 + (128 - size) // 2
        for i, part in zip(group, parts):
            prefix[at:at + len(part)] = part
            if i == 0:
                target_span = [at, at + len(part)]
            at += len(part)
    key, expected = pairs[0]
    prompt = prefix + encode(B_QUERY08.format(key=key) + trailer)
    coordinates = dict(**meta, prompt_tokens=len(prompt), pool_end=(len(prompt) // 128 - 1) * 128,
                       target_page=pages[slot], target_token_range=target_span)
    return dict(meta=coordinates, ids=prompt, labels=encode(expected), expected=expected)


def _b_score08(text, expected):
    line = text.partition('\n')[0].removesuffix('\r').lower()
    match = B_UUID08.search(line)
    # Award partial positional credit for a truncated or malformed first UUID-like token.
    partial = re.search(r'(?<![a-z0-9])[a-f0-9]{8}[a-z0-9-]*', line)
    candidate = match.group() if match else (partial.group() if partial else '')
    digits = candidate.replace('-', '')
    return dict(Exact_Match=int(bool(match) and match.group() == expected), Clean_EM=int(line == expected),
                Char_Acc=sum(x == y for x, y in zip(digits, expected.replace('-', ''))) / 32)


def _b_eval08(model, tok, dataset, names, states):
    rows = {name: [] for name in names}
    for sample in dataset:
        out, _ = evaluate08(model, tok, sample['ids'], names, states, cap=48, stop_newline=True,
                            labels=sample['labels'])
        for name, value in out.items():
            if name in rows:
                rows[name].append(dict(KLD=value['KLD'], **_b_score08(value['text'], sample['expected'])))
    return rows


def _b_summary08(rows):
    out = {key: statistics.fmean(r[key] for r in rows) for key in ('Exact_Match', 'Clean_EM', 'Char_Acc')}
    kl = [r['KLD'] for r in rows]
    return dict(n=len(rows), **out, KLD=dict(mean=statistics.fmean(kl), median=statistics.median(kl),
                                            std=statistics.pstdev(kl), max=max(kl)))


def run_b08(arch, model, tok, inputs, states, log):
    metrics = {}
    config = dict(query=B_QUERY08, needle=B_NEEDLE08, max_new_tokens=48, stop=['newline', 'EOS'],
                  assignment='UUIDv4 via Random(SHA256(42/EXP-08/niah/{book}/uuid)); target is first pair; '
                             'independent depth and placements domains',
                  Clean_EM='literal first line equals target ignoring case',
                  Char_Acc='first standard UUID; otherwise first UUID-like token; missing positions score zero',
                  samples={})
    for label, samples in inputs['samples'].items():
        attempts, tier = [], 'tier_1'
        selection = config['samples'][label] = dict(attempts=[])
        while True:
            pages = _b_pages08(label, tier)
            count = len(pages) * (2 if label == 'niah_4k' and tier == 'tier_2' else 1)
            try:
                dataset = [_b_prompt08(arch, tok, s, label, tier, inputs['tokenizers']) for s in samples]
            except BPageCapacity08 as exc:
                gate = dict(tier=tier, needle_count=count, bf16_sane=None, cliff_passed=None,
                            skipped=True, blocked=True, status='required_tier_unrepresentable', reason=str(exc))
                selection['attempts'].append(dict(tier=tier, needle_count=count, pages=pages, blocked=True))
                log('module_b_gate', arch=arch, task=label, **gate)
                metrics[label] = dict(attempts=attempts, gate=gate, policies={}, paired_vs_refined={})
                break
            rows = _b_eval08(model, tok, dataset, B_POLICIES08[:2], states)
            controls = {name: _b_summary08(data) for name, data in rows.items()}
            bf, low = (controls[k]['Exact_Match'] for k in ('BF16', '2g128'))
            ties = sum(b['Exact_Match'] == q['Exact_Match'] for b, q in zip(rows['BF16'], rows['2g128']))
            gate = dict(tier=tier, needle_count=count, BF16_Exact_Match=bf, uniform_2g128_Exact_Match=low,
                        bf16_vs_2g128_ties=ties, cliff_drop_pt=100 * (bf - low), bf16_sane=bf >= .90,
                        qualified_cliff=bf >= .90 and low <= .625, cliff_passed=bf >= .90 and 100 * (bf - low) >= 5.,
                        blocked=False, skipped=bf < .90 or low >= .875)
            gate['status'] = ('bf16_below_threshold' if bf < .90 else 'no_cliff' if low >= .875 else
                              'qualified_cliff' if gate['qualified_cliff'] else 'shallow_cliff')
            log('module_b_gate', arch=arch, task=label, **gate)
            attempts.append(dict(**gate, controls=controls))
            selection['attempts'].append(dict(tier=tier, needle_count=count, pages=pages,
                                              rows=[x['meta'] for x in dataset]))
            if tier == 'tier_1' and bf >= .90 and low >= .8125:
                tier = 'tier_2'
                continue
            if tier == 'tier_1' and label == 'niah_16k' and bf < .90:
                tier = 'reduced_28'
                continue
            paired = {}
            if not gate['skipped']:
                rows.update(_b_eval08(model, tok, dataset, B_POLICIES08[2:], states))
                for name, data in rows.items():
                    delta = [r['Exact_Match'] - ref['Exact_Match'] for r, ref in zip(data, rows['Refined_b@3.000'])]
                    paired[name] = dict(wins=delta.count(1), ties=delta.count(0), losses=delta.count(-1),
                                        mean_diff_pt=100 * statistics.fmean(delta))
            metrics[label] = dict(attempts=attempts, gate=gate,
                                  policies={k: _b_summary08(v) for k, v in rows.items()}, paired_vs_refined=paired)
            break
    return metrics, config


# EXP-08 module C

C_TASKS = ("hotpotqa", "2wikimqa", "repobench-p")
C_SANITY = {"hotpotqa": 35.0, "2wikimqa": 25.0, "repobench-p": 35.0}


def _c_pack(tok, task, row, template, sample_id):
    prompt = template.format(**row)
    question_char = None
    if task == "repobench-p":
        tokens = tok.encode(prompt, add_special_tokens=True)
    else:
        rendered = tok.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
        marker = "Question: " + row["input"]
        question_char = rendered.index(prompt) + prompt.rindex(marker)
        encoded = tok(rendered, add_special_tokens=False, return_offsets_mapping=True)
        tokens = encoded["input_ids"]
    packed = e07._ds_pack(sample_id, tokens, row["answers"], 8192)
    meta = packed["meta"]
    meta["pool_end"] = (meta["prefix_tokens"] // 128 - 1) * 128
    if question_char is not None:
        source_token = next(i for i, (a, b) in enumerate(encoded["offset_mapping"])
                            if a <= question_char < b)
        retained_before = 0
        for a, b in meta["retained_ranges"]:
            if a <= source_token < b:
                meta["question_start_token"] = retained_before + source_token - a
                break
            retained_before += b - a
        else:
            raise ValueError(f"{task} {sample_id} question was removed by the locked truncation")
    return packed


def _c_wiki_rows(path, split_root):
    # Read IDs and file offsets first. Unselected contexts never enter inference.
    import re
    import random
    split_dir = Path(split_root) / "longbench" / "2wikimqa"
    parts = [split_dir / (name + ".txt") for name in ("D_cal", "D_sel")]
    allowed = None
    if any(p.exists() for p in parts):
        allowed = {key for p in parts for key in p.read_text(encoding="utf-8").splitlines()}
    offsets = {}
    identifier = re.compile(rb'(?<!\\)"_id"\s*:\s*"([a-f0-9]+)"')
    with path.open("rb") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            sample_id = "longbench/2wikimqa/" + identifier.search(line)[1].decode("ascii")
            if allowed is None or sample_id in allowed:
                offsets[sample_id] = pos
        if allowed is not None and set(offsets) != allowed:
            raise ValueError("Missing 2wikimqa development IDs in the specified input")
        candidates = sorted(offsets)
        random.Random(42).shuffle(candidates)
        origin = "D_cal union D_sel" if allowed is not None else "new Dev/Val"
        for sample_id in candidates:
            f.seek(offsets[sample_id])
            yield sample_id, json.loads(f.readline()), origin


def prepare_c(cfg07, tokenizers, *, wiki_path=None, split_root=None, data_dir=None):
    """Select both models' common development rows before any model inference."""
    from fuzzywuzzy import fuzz
    import fuzzywuzzy
    paths = cfg07["input_paths"]
    data = Path(data_dir) if data_dir is not None else Path(paths["longbench_prompts"]).parent
    template_path = (data / "dataset2prompt.json" if data_dir is not None
                     else Path(paths["longbench_prompts"]))
    templates = json.loads(template_path.read_text(encoding="utf-8"))
    splits = Path(split_root) if split_root is not None else data / "splits"
    samples = {arch: {} for arch in tokenizers}
    manifest = dict(templates={t: templates[t] for t in C_TASKS},
                    data_revision=cfg07["downstream"]["longbench_data_revision"],
                    evaluator_revision=cfg07["downstream"]["longbench_evaluator_revision"],
                    fuzzywuzzy_version=fuzzywuzzy.__version__,
                    fuzzywuzzy_matcher=fuzz.SequenceMatcher.__module__,
                    template_path=str(template_path), split_root=str(splits),
                    two_wiki_sampling="seed=42 shuffle of sorted IDs, first 32 eligible on both tokenizers",
                    prompt_encoding="native chat for QA, raw template with tokenizer defaults for RepoBench-P",
                    tasks={})
    for task in C_TASKS:
        if task == "2wikimqa":
            path = Path(wiki_path) if wiki_path is not None else data / (task + ".jsonl")
            rows = _c_wiki_rows(path, splits)
        else:
            path = data / (task + ".jsonl") if data_dir is not None else Path(paths["longbench"][task]["data"])
            ordered = [r["id"] for r in cfg07["downstream"]["tasks"][task]["rows"]]
            if len(ordered) != 32 or len(set(ordered)) != 32:
                raise ValueError(f"{task} frozen archive must identify exactly 32 unique rows")
            frozen_rows = e07._ds_allowed_rows(path, task, set(ordered))
            rows = ((key, frozen_rows[key], "EXP-07 frozen D_cal union D_sel") for key in ordered)
        for arch in tokenizers:
            samples[arch][task] = []
        coords = []
        for sample_id, row, origin in rows:
            packed = {arch: _c_pack(tok, task, row, templates[task], sample_id) for arch, tok in tokenizers.items()}
            if min(s["meta"]["prefix_tokens"] for s in packed.values()) < 2304:
                if task != "2wikimqa":
                    raise ValueError(f"{sample_id} violates the locked 2304-token cutoff on the clean template")
                continue
            coordinate = {"id": sample_id}
            for arch, sample in packed.items():
                samples[arch][task].append(sample)
                coordinate[arch] = {k: v for k, v in sample["meta"].items() if k != "id"}
            coords.append(coordinate)
            if len(coords) == 32:
                break
        rows.close()
        if len(coords) != 32:
            raise ValueError(f"{task} has only {len(coords)} eligible rows in the specified pool")
        manifest["tasks"][task] = dict(data_path=str(path), selected_from=origin, rows=coords)
    return samples, manifest


def run_c(arch, model, tok, samples_for_arch, states, log):
    import statistics
    result = {}
    for task in C_TASKS:
        batch = samples_for_arch[task]
        fractions = [s["meta"]["controllable_fraction"] for s in batch]
        coverage = dict(mean=statistics.fmean(fractions), min=min(fractions), max=max(fractions))
        leaked = sum(s["meta"]["question_start_token"] < s["meta"]["pool_end"] for s in batch) if task != "repobench-p" else None
        log("module_c_pool", arch=arch, task=task, controllable_fraction=coverage, question_in_stage1_count=leaked)
        if leaked or coverage["mean"] < .80:
            raise ValueError(f"{arch}/{task}: question_in_stage1_count={leaked}, pool_fraction={coverage['mean']}")
        scores = {name: [] for name in states}
        previews = []
        reference_matches = []

        def score_group(names, gate):
            for index, sample in enumerate(batch):
                check_first = gate and index == 0 and task in ("hotpotqa", "2wikimqa")
                predictions, matches = evaluate08(model, tok, sample["ids"], names, states,
                                                  cap=64, reference_first=check_first)
                if check_first:
                    reference_matches.append(bool(matches))
                    if not matches:
                        log("module_c_reference_mismatch", arch=arch, task=task, id=sample["meta"]["id"])
                        raise ValueError(f"{arch}/{task} BF16 first token differs between split and full prefill")
                for name in names:
                    output = predictions[name]["text"]
                    metric_task = "hotpotqa" if task == "2wikimqa" else task
                    scores[name].append(e07._ds_score(metric_task, output, sample["answers"]))
                    if name == "BF16" and index < 3:
                        previews.append(output.partition("\n")[0])

        score_group(["BF16", "2g128"], True)
        bf16 = 100 * statistics.fmean(scores["BF16"])
        drop = 100 * statistics.fmean(a - b for a, b in zip(scores["BF16"], scores["2g128"]))
        ties = sum(a == b for a, b in zip(scores["BF16"], scores["2g128"]))
        sane = bf16 >= C_SANITY[task]
        gate = dict(bf16_sanity_passed=sane, bf16_template_anomaly=not sane, cliff_drop_pt=drop,
                    cliff_passed=drop >= 5.0, bf16_vs_2g128_ties=ties,
                    skip_reason="bf16_template_anomaly" if not sane else ("cliff_drop_below_2pt" if drop < 2.0 else None))
        event = dict(arch=arch, task=task, bf16_score_pt=bf16, minimum_bf16_pt=C_SANITY[task], **gate)
        if not sane:
            event["bf16_first_lines"] = previews
        log("module_c_gate", **event)
        if gate["skip_reason"] is None:
            score_group([n for n in states if n not in ("BF16", "2g128")], False)
        metric = "Edit_Similarity" if task == "repobench-p" else "token_F1"
        metrics, pairs = {}, {}
        ref = scores["Refined_b@3.000"]
        for name, values in scores.items():
            if not values:
                continue
            points = 100 * statistics.fmean(values)
            metrics[name] = dict(metric=metric, n=len(values), score_pt=points, official_score=round(points, 2))
            if ref:
                delta = [value - r for value, r in zip(values, ref)]
                pairs[name] = dict(mean_diff_pt=100 * statistics.fmean(delta), wins=sum(v > 0 for v in delta),
                                   ties=delta.count(0), losses=sum(v < 0 for v in delta))
        result[task] = dict(gate=gate, policies=metrics, controllable_fraction=coverage,
                            question_in_stage1_count=leaked, bf16_first_matches=reference_matches,
                            **{"paired_vs_Refined_b@3.000": pairs})
    return result


def verdict08(metrics):
    """Evaluate full-precision aggregates; retain coverage when a gate stops a slice."""
    architectures = ("qwen", "llama")
    dense = metrics.get("module_a_recency_scaling", {})
    moat = []
    weak_16k = []
    incomplete = []
    for arch in architectures:
        for n in A_LENGTHS:
            curves = dense.get(arch, {}).get(str(n), {})
            reductions = curves.get("refined_vs_layer_KLD_reduction", {})
            if any(reductions.get(str(w)) is None for w in A_WINDOWS):
                incomplete.append(f"{arch}/pg19_{n}: missing KLD curve")
            for w in (1, 2, 4):
                reduction = reductions.get(str(w))
                if reduction is not None:
                    moat.append(reduction)
                    if n == 16384 and w == 4 and reduction < .10:
                        weak_16k.append(dict(arch=arch, reduction=reduction))
    moat_min = min(moat, default=None)
    go_a = len(moat) == 18 and moat_min >= .15

    # The retrieval difficulty target and the common five-point decision gate are distinct.
    retrieval = metrics.get("module_b_uuid_niah", {})
    downstream = metrics.get("module_c_clean_downstream", {})
    refined = "Refined_b@3.000"
    small_g = ("Head_b+g@3.000", "2g32")
    required = {refined, "Layer_b@3.000", "Refined_b@2.625", "Layer_b@2.625", *small_g}
    qualified = {}
    for arch in architectures:
        for task in ("niah_4k", "niah_16k", "hotpotqa", "2wikimqa", "repobench-p"):
            is_niah = task.startswith("niah")
            block = (retrieval if is_niah else downstream).get(arch, {}).get(task, {})
            gate = block.get("gate", {})
            policies = block.get("policies", {})
            field, scale = ("Exact_Match", 100.) if is_niah else ("score_pt", 1.)
            scores = {name: row[field] * scale for name, row in policies.items()
                      if row.get(field) is not None}
            sanity = gate.get("bf16_sane" if is_niah else "bf16_sanity_passed")
            label = f"{arch}/{task}"
            if sanity is None or not {"BF16", "2g128"}.issubset(scores):
                incomplete.append(label + ": gate unavailable")
                continue
            if not sanity or scores["BF16"] - scores["2g128"] < 5.:
                continue
            qualified[(arch, task)] = scores
            missing = sorted(required.difference(scores))
            if missing:
                incomplete.append(label + ": missing " + ", ".join(missing))

    comparisons = {(f"Refined_b@{b}", rival): [] for b in ("2.625", "3.000")
                   for rival in (f"Layer_b@{b}", "2g32")}
    gains = {name: [] for name in small_g}
    drops, drift = [], []
    for (arch, task), scores in qualified.items():
        for (head, rival), gaps in comparisons.items():
            if head in scores and rival in scores:
                gaps.append(scores[head] - scores[rival])
        if refined not in scores:
            continue
        drop = scores["BF16"] - scores[refined]
        drops.append(drop)
        for rival, diffs in gains.items():
            if rival in scores:
                diffs.append(scores[rival] - scores[refined])
        for rival in ("Layer_b@3.000", "2g32"):
            if rival in scores and drop > 5. and scores[rival] - scores[refined] >= 2.:
                drift.append(dict(arch=arch, task=task, rival=rival, bf16_drop_pt=drop,
                                  rival_gain_pt=scores[rival] - scores[refined]))

    def full_mean(values):
        return statistics.fmean(values) if values and len(values) == len(qualified) else None

    margins = {head + "_minus_" + rival: full_mean(values)
               for (head, rival), values in comparisons.items()}
    gain_means = {name: full_mean(values) for name, values in gains.items()}
    mean_drop, max_drop = full_mean(drops), max(drops, default=None)
    go_bc = (mean_drop is not None and mean_drop <= 3. and max_drop <= 5.
             and all(v is not None and v > 0. for v in margins.values()))

    paired_tasks = sorted({task for arch, task in qualified
                           if all((a, task) in qualified for a in architectures)})
    stable = {name: [] for name in small_g}
    for task in paired_tasks:
        for rival in small_g:
            scores_by_model = [qualified[arch, task] for arch in architectures]
            if all(rival in s and refined in s and s[rival] - s[refined] >= 2.
                   for s in scores_by_model):
                stable[rival].append(task)
    go_g = bool(paired_tasks) and all(
        gain_means[name] is not None and gain_means[name] < 2. and not stable[name]
        for name in small_g
    )
    if not qualified:
        incomplete.append("no sane slice with a five-point cliff")
    elif not paired_tasks:
        incomplete.append("no common true-cliff task on both models")
    stable_tasks = {rival: sorted({"uuid_niah" if key.startswith("niah_") else key for key in keys})
                    for rival, keys in stable.items()}
    if weak_16k or drift or any(len(tasks) >= 2 for tasks in stable_tasks.values()):
        decision = "Pivot"
    elif incomplete:
        decision = "Not_evaluable"
    elif go_a and go_bc and go_g:
        decision = "Go"
    else:
        decision = "Inconclusive"
    return dict(decision=decision, eligible_slices=[f"{a}/{t}" for a, t in qualified],
                incomplete=incomplete, min_KLD_reduction_W124=moat_min,
                ref3_mean_bf16_drop_pt=mean_drop, ref3_max_observed_bf16_drop_pt=max_drop,
                refined_minus_control_mean_pt=margins, challenger_minus_ref3_mean_pt=gain_means,
                cross_model_eligible_slices=paired_tasks, stable_small_g_slices=stable,
                stable_small_g_tasks=stable_tasks,
                drift=drift, weak_16k_W4=weak_16k,
                go_numeric_conditions=dict(module_a=go_a, downstream=go_bc, small_g=go_g))


def prepare08(args, cfg):
    tok = {a: AutoTokenizer.from_pretrained(prior.PATHS[a], local_files_only=True) for a in ARCHES}
    b = prepare_b08(cfg, tok)
    c, manifest = prepare_c(cfg, tok, wiki_path=args.wiki_path)
    e05.write(args.work / "private/c_manifest.json", manifest)
    for arch in ARCHES:
        e05.write(args.work / "private" / f"prepared-{arch}.json", dict(b=b[arch], c=c[arch]))


@torch.inference_mode()
def execute08(args):
    directory = args.work / "private"
    directory.mkdir(parents=True, exist_ok=True)
    log_path = directory / "diag.jsonl"

    def log(event, **values):
        record = json.dumps(dict(event=event, **values), ensure_ascii=False, allow_nan=False)
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(record + "\n")
        print(record, flush=True)

    cfg = read_doc(args.archive07 / "config.yaml")
    if args.stage == "prepare":
        prepare08(args, cfg)
        return
    random.seed(42)
    torch.manual_seed(42)
    started = time.monotonic()
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != cfg["gpu"]:
        raise ValueError(f"Expected one RTX 4090, got {torch.cuda.device_count()} CUDA devices, {torch.cuda.get_device_name()}")
    if not all((directory / f"prepared-{a}.json").is_file() for a in ARCHES):
        prepare08(args, cfg)
    luts07 = read_doc(args.archive07 / "luts.json")
    luts06 = read_doc(args.archive06 / "luts.json")
    old = read_doc(args.archive07 / "metrics.json")[e07.METRIC_KEYS07[1]]
    frozen_rows = cfg["module2"]["samples"]["pg19_16k"]["rows"]
    config = {k: cfg[k] for k in ("seed", "dtype", "attention", "weights_frozen", "page_tokens",
                                   "models", "format_codes", "quantization", "gpu")}
    config.update(experiment=NAME, test_split_touched=False, runtime_target_seconds=7200,
                  environment=dict(torch=torch.__version__, transformers=transformers.__version__,
                                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(),
                                   job=os.environ.get("SLURM_JOB_ID"), cpu_threads=torch.get_num_threads()),
                  tables=dict(exp07=str(args.archive07 / "luts.json"), exp06=str(args.archive06 / "luts.json"),
                              layer_noninteger="EXP-07 primary ceil table"),
                  controllable_bytes_per_page_3bpe={}, effective_bpe={},
                  policies=list(GRID), module_a=a_config(frozen_rows), module_b={},
                  module_c=read_doc(directory / "c_manifest.json"),
                  decode=dict(mode="greedy BF16", stop_B="EOS or first newline", stop_C="EOS",
                              cap_B=48, cap_C=64, min_C=2304, max_C=8192),
                  two_stage="L is the entire formatted prompt; end=(L//128-1)*128; "
                            "prefill [0,end), quantize [128,end), replay [end,L); greedily sample from its last logit",
                  gates=dict(B=dict(bf16_min=.90, strong_2g128_max=.625, tier2_2g128_min=.8125,
                                    skip_2g128_min=.875), C=dict(bf16_min=C_SANITY, skip_drop_below_pt=2),
                             true_cliff_min_pt=5),
                  preregistration=dict(go_moat_min=.15, go_mean_drop_max_pt=3, go_single_drop_max_pt=5,
                                       go_small_g_mean_gain_lt_pt=2, pivot_drift_loss_gt_pt=5,
                                       pivot_drift_rival_min_pt=2, pivot_small_g_min_tasks=2,
                                       pivot_small_g_gain_min_pt=2, pivot_16k_w4_moat_lt=.10,
                                       aggregation="equal weight per sane model/task-length slice with >=5pt drop; "
                                       "overall superiority = positive mean difference"))
    metrics = {k: {} for k in (A_KEY, B_KEY, C_KEY)}
    repro = {}
    tokenizers = {a: AutoTokenizer.from_pretrained(prior.PATHS[a], local_files_only=True) for a in ARCHES}
    for arch in ARCHES:
        states, config["controllable_bytes_per_page_3bpe"][arch] = policies08(arch, luts07, luts06)
        config["effective_bpe"][arch] = {name: e05.describe(s, arch)["actual_bpe"] for name, s in states.items()}
        prepared = read_doc(directory / f"prepared-{arch}.json")
        prepared["b"]["tokenizers"] = tokenizers
        path = args.dense_inputs / f"inputs-{arch}.json"
        rows = read_doc(path)["sets"]["pg19_16k"]
        # The dense token cache is addressed by archived ID and both source coordinates.
        fields = ("id", "source_qwen_start_token", "source_character_start")
        if [[r[0][f] for f in fields] for r in rows] != [[r[f] for f in fields] for r in frozen_rows]:
            raise ValueError(f"{arch}: cached 16K books differ from frozen EXP-07 coordinates")
        books = [(meta, prefix + suffix) for meta, prefix, _, suffix, _ in rows]
        config["module_a"].setdefault("frozen_native_token_inputs", {})[arch] = str(path)
        model, tokenizer = e05.load_model(arch)
        if model.config._attn_implementation != "sdpa" or any(p.requires_grad for p in model.parameters()):
            raise ValueError("Model configuration differs from the frozen BF16 SDPA baseline")
        for key in metrics:
            shard = directory / f"{arch}-{key}.json"
            if shard.is_file():
                item = read_doc(shard)
            else:
                torch.cuda.reset_peak_memory_stats()
                t0 = time.monotonic()
                log("module_start", arch=arch, module=key)
                if key == A_KEY:
                    result, extra = module_a(SimpleNamespace(arch=arch, model=model), books, states,
                                             old[arch]["pg19_16k"], log)
                elif key == B_KEY:
                    result, extra = run_b08(arch, model, tokenizer, prepared["b"], states, log)
                else:
                    result, extra = run_c(arch, model, tokenizer, prepared["c"], states, log), None
                torch.cuda.synchronize()
                item = dict(result=result, extra=extra, seconds=time.monotonic() - t0,
                            peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
                e05.write(shard, item)
                log("module_finish", arch=arch, module=key, seconds=item["seconds"],
                    peak_cuda_allocated_bytes=item["peak_cuda_allocated_bytes"])
            metrics[key][arch] = item["result"]
            if key == A_KEY:
                repro[arch] = item["extra"]
            if key == B_KEY:
                config["module_b"][arch] = item["extra"]
        del model, tokenizer, prepared
        gc.collect()
        torch.cuda.empty_cache()
    metrics["verdict_summary"] = verdict08(metrics)
    downstream = [cell for tasks in metrics[C_KEY].values() for cell in tasks.values()]
    qa = [cell for cell in downstream if cell["question_in_stage1_count"] is not None]
    checks = dict(split_dtype_finite=(not config["test_split_touched"] and config["dtype"] == "bfloat16"
                  and bool(json.dumps(metrics, allow_nan=False))),
                  two_stage_prefill=all(x["question_in_stage1_count"] == 0 and
                                        x["bf16_first_matches"] == [True] for x in qa) and len(qa) == 4,
                  equal_bytes_3bpe=all(len(set(v.values())) == 1 for v in config["controllable_bytes_per_page_3bpe"].values()),
                  coverage_and_reproduction=max(v for errors in repro.values() for v in errors.values()) < 1e-4
                  and min(x["controllable_fraction"]["mean"] for x in downstream) >= .80)
    log("self_check", passed=all(checks.values()), **checks, reproduction_max_abs_delta=repro,
        elapsed_seconds=time.monotonic() - started)
    if not all(checks.values()):
        raise ValueError("EXP-08 registered self-check failed")
    out = args.work / "out"
    e05.write(out / "metrics.json", metrics)
    e05.write(out / "config.yaml", config)
    (out / "diag.log").write_bytes(log_path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=ROOT / NAME)
    parser.add_argument("--stage", choices=("prepare", "all"), required=True)
    parser.add_argument("--archive07", type=Path, required=True, help="completed EXP-07 three inputs and LUT")
    parser.add_argument("--archive06", type=Path, default=ROOT / EXP06 / "out")
    parser.add_argument("--dense-inputs", type=Path, help="EXP-07 private frozen model-native inputs")
    parser.add_argument("--wiki-path", type=Path, required=True)
    options = parser.parse_args()
    if options.dense_inputs is None:
        options.dense_inputs = options.archive07.parent / "private"
    execute08(options)
