"""EXP-07. Run with --stage prepare (CPU) then --stage all on one RTX 4090."""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import re
import statistics
import string
from collections import Counter
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT07 = Path.home() / "workspace"
NAME07 = "EXP-07_2state_extrapolation_and_layer_baseline"
for folder07 in ("EXP-02_clean_gate0", "EXP-03_head_diag_and_topdown_bg",
                 "EXP-04_uniform_bg_and_solver_diag", "EXP-05_forward_head_bg_frontier"):
    sys.path.append(str(ROOT07 / folder07))

import torch
import transformers
from transformers import AutoTokenizer, DynamicCache

import exp_02_clean_gate0 as frozen
import exp_03_head_diag_and_topdown_bg as e03
import exp_04_uniform_bg_and_solver_diag as prior
import exp_05_forward_head_bg_frontier as e05


# EXP-07 module 1.  All checkpoint files are private to the cloud work directory.


M1_BUDGETS = (2.375, 2.625, 3.000, 3.250, 3.625)


def _m1_expand(units, width):
    return [code for code in units for _ in range(width)]


def _m1_to(sample, device):
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in sample.items()}


class _M1Forward:
    def __init__(self, run):
        self.run = run
        self.heads = prior.SHAPES[run.arch][2]
        self.folder = run.folder / "module1"
        self.cal = run.cfg["samples"]["A"][e05.CAL]
        assert len(self.cal) == 16 and [m["id"] for m in self.cal] == run.cfg["splits"]["A"][e05.CAL]
        self.cal_banks = {}
        self.scans = {}
        self.cal_scores = {}
        self.offsets = {e05.CAL: {}, e05.VAL: {}}

    def prepare(self, meta, part):
        run = self.run
        sample, fp = e05.prepare(run.model, run.tok, run.source_tok, run.arch, "A", meta, run.specs)
        assert fp.dtype == torch.bfloat16 and sample["id"] == meta["id"]
        assert sample["query_len"] == 0 and sample["labels"].numel() == 256
        self.offsets[part][meta["id"]] = dict(start_token=meta["start_token"],
                                              source_character=sample["source_character"])
        return sample, fp

    def cal_inputs(self, meta):
        # Save just the two deterministic reconstructions and one log-probability
        # reference on the host. Only the current book's inputs need GPU memory.
        doc = meta["id"]
        device = self.run.model.device
        if doc in self.cal_banks:
            stored, bank = self.cal_banks[doc]
            sample = _m1_to(stored, device)
            sample["prob"] = sample["ref"].exp()
            return sample, bank
        sample, fp = self.prepare(meta, e05.CAL)
        bank = {}
        for code in (0, 3):
            fmt = e05.STATES[code]
            bank[code] = prior.variant(fp, (fmt, fmt)).flatten(0, 2).cpu()
        stored = {k: sample[k] for k in ("teacher", "query_len", "ref", "prefix_logit", "labels", "id", "expected")}
        self.cal_banks[doc] = _m1_to(stored, "cpu"), bank
        return sample, bank

    def scan(self, label, units, width, targets, audit=False):
        """Return paired full-Cal gains for each single opposite state."""
        heads = self.heads
        assert width in (1, heads) and len(units) * width == math.prod(prior.SHAPES[self.run.arch])
        scan_key = (width, tuple(units))
        if scan_key in self.scans:
            anchor, gains, check = self.scans[scan_key]
            # The previous layer refinement scanned every unit on this exact
            # clean anchor, including all donors required by the next stage.
            if all(u in gains for u in targets) and (not audit or check is not None):
                return anchor, {u: gains[u] for u in targets}, check if audit else None
        audited = sorted(random.Random(42).sample(targets, 3)) if audit else []
        signature = dict(units=units, width=width, targets=targets, audited=audited)
        rows = []
        state = _m1_expand(units, width)
        for index, meta in enumerate(self.cal):
            path = self.folder / label / f"scan-{index:02d}.json"
            row = e05.frozen.read(path) if path.exists() else None
            if (row is not None and row["id"] == meta["id"] and
                all(row["signature"][k] == signature[k] for k in ("units", "width", "targets")) and
                (not audit or row["signature"]["audited"] == audited)):
                self.offsets[e05.CAL][meta["id"]] = row["coordinates"]
            else:
                sample, bank = self.cal_inputs(meta)
                gpu_bank = {c: x.to(self.run.model.device) for c, x in bank.items()}
                x = e05.mixed(gpu_bank, state, self.run.arch)
                anchor, hidden = e05.capture(self.run.model, sample, x)
                flat = x.flatten(0, 2)
                gains, errors = [], []
                for unit in targets:
                    span = slice(unit * width, (unit + 1) * width)
                    old = units[unit]
                    flat[span].copy_(gpu_bank[3 - old][span])
                    score = e05.replay(self.run.model, sample, x, hidden, unit * width // (2 * heads))
                    if unit in audited:
                        direct = e05.divergence(e05.full(self.run.model, sample, x), sample)
                        error = abs(score - direct)
                        assert error < 1e-6, (meta["id"], unit, width, score, direct)
                        errors.append(error)
                    gains.append(anchor - score)
                    flat[span].copy_(gpu_bank[old][span])
                del flat, x, gpu_bank, hidden, sample
                row = dict(id=meta["id"], signature=signature, anchor=anchor, gains=gains, errors=errors,
                           coordinates=self.offsets[e05.CAL][meta["id"]])
                e05.write(path, row)
            rows.append(row)
        gains = {u: [row["gains"][i] for row in rows] for i, u in enumerate(targets)}
        audit_data = None
        if audit:
            audit_data = dict(unit_width_in_heads=width, unit_and_state=[[u, 3 - units[u]] for u in audited],
                              n_samples=len(rows), max_abs_KLD_error=max(e for row in rows for e in row["errors"]))
        anchor = [row["anchor"] for row in rows]
        self.scans[scan_key] = anchor, gains, audit_data
        self.cal_scores[tuple(state)] = anchor
        return anchor, gains, audit_data

    def verify(self, label, units, width):
        path = self.folder / label / "full.json"
        state = _m1_expand(units, width)
        key = tuple(state)
        if key in self.cal_scores:
            return self.cal_scores[key]
        ids = [m["id"] for m in self.cal]
        if path.exists():
            saved = e05.frozen.read(path)
            if saved["state"] == state and saved["ids"] == ids:
                self.cal_scores[key] = saved["KLD"]
                return saved["KLD"]
        result = []
        for meta in self.cal:
            sample, bank = self.cal_inputs(meta)
            x = e05.mixed(bank, state, self.run.arch).to(self.run.model.device)
            result.append(e05.divergence(e05.full(self.run.model, sample, x), sample))
            del x, sample
        e05.write(path, dict(state=state, ids=ids, KLD=result))
        self.cal_scores[key] = result
        return result

    def validate(self, tables, historical):
        run = self.run
        val = run.cfg["samples"]["A"][e05.VAL]
        ids = run.cfg["splits"]["A"][e05.VAL]
        assert len(ids) == 16 and [m["id"] for m in val] == ids
        states = {tuple(s) for table in tables.values() for s in table.values()}
        ordered = sorted(states.difference(historical))
        if not ordered:
            return historical
        rows = {s: [] for s in ordered}
        for i, meta in enumerate(val):
            path = self.folder / "validation" / f"{i:02d}.json"
            saved = e05.frozen.read(path) if path.exists() else None
            if saved is not None and saved["id"] == meta["id"] and list(map(tuple, saved["states"])) == ordered:
                self.offsets[e05.VAL][meta["id"]] = saved["coordinates"]
                values = saved["values"]
            else:
                sample, fp = self.prepare(meta, e05.VAL)
                bank = {}
                for code in (0, 3):
                    fmt = e05.STATES[code]
                    bank[code] = prior.variant(fp, (fmt, fmt)).flatten(0, 2)
                del fp
                values = []
                for state in ordered:
                    x = e05.mixed(bank, state, run.arch)
                    values.append(e05.measure(run.model, run.tok, sample, x))
                    del x
                del sample, bank
                e05.write(path, dict(id=meta["id"], states=ordered, values=values,
                                     coordinates=self.offsets[e05.VAL][meta["id"]]))
            for state, value in zip(ordered, values, strict=True):
                rows[state].append(value)
        metrics = historical.copy()
        for state, values in rows.items():
            metrics[state] = dict(**prior.summarize(values, "A", ids), **e05.describe(state, run.arch))
        return metrics


def _m1_refine(units, anchor, gains, verify, deal_cap, check_cap):
    assert len(anchor) == 16 and len(gains) == len(units)
    donors, recipients = [], []
    for unit, code in enumerate(units):
        delta = gains[unit]
        assert len(delta) == 16 and code in (0, 3)
        gain = statistics.fmean(delta)
        if code == 3:
            donors.append((-gain, unit))
        elif gain > 0 and sum(x > 0 for x in delta) >= 10:
            recipients.append((gain, unit))
    ordered = sorted((loss - gain, d, r, loss, gain)
                     for loss, d in donors for gain, r in recipients if gain > loss)
    state, now = list(units), list(anchor)
    locked, failures = set(), [0] * len(units)
    checks, consecutive, deals = [], 0, 0
    stop = "no_eligible_untried_positive_net_pair"
    for _, donor, recipient, loss, gain in ordered:
        if donor in locked or recipient in locked or failures[donor] >= 2 or failures[recipient] >= 2:
            continue
        assert state[donor] == 3 and state[recipient] == 0
        candidate = state.copy()
        candidate[donor], candidate[recipient] = 0, 3
        index = len(checks) + 1
        trial = verify(index, candidate)
        assert len(trial) == 16 and all(math.isfinite(v) for v in trial)
        delta = [a - b for a, b in zip(now, trial, strict=True)]
        before, after = statistics.fmean(now), statistics.fmean(trial)
        min_loo = min(statistics.fmean(delta[:i] + delta[i + 1:]) for i in range(16))
        improved = sum(d > 0 for d in delta)
        accept = after <= before * 0.995 and min_loo > 0 and improved >= 10
        checks.append(dict(verification=index, donor=donor, recipient=recipient, predicted_loss=loss,
                           predicted_gain=gain, cal_before=before, candidate_cal=after, min_LOO_gain=min_loo,
                           improved_samples=improved, accepted=accept))
        if accept:
            state, now = candidate, trial
            locked.update((donor, recipient))
            consecutive = 0
            deals += 1
        else:
            failures[donor] += 1
            failures[recipient] += 1
            consecutive += 1
        if deals >= deal_cap or len(checks) >= check_cap or consecutive >= 5:
            stop = ("deal_limit" if deals >= deal_cap else
                    "verification_limit" if len(checks) >= check_cap else "five_consecutive_rejections")
            break
    before, after = statistics.fmean(anchor), statistics.fmean(now)
    assert after <= before and state.count(3) == units.count(3)
    return state, dict(cal_kld_before=before, cal_kld_after=after, accepted=deals, verified=len(checks),
                       recipient_count_after_prefilter=len(recipients), candidates_with_positive_net=len(ordered),
                       locked_units=sorted(locked), consecutive_rejections_at_stop=consecutive, stop_reason=stop,
                       tabu_units=[i for i, n in enumerate(failures) if n >= 2],
                       fail_count={str(i): n for i, n in enumerate(failures) if n}, verifications=checks)


def _m1_search(ctx, label, units, width, audit=False):
    anchor, gains, cache_check = ctx.scan(label, units, width, list(range(len(units))), audit)
    def verify(index, candidate):
        return ctx.verify(f"{label}/pair-{index:02d}", candidate, width)
    deal_cap, check_cap = (10, 20) if width == 1 else (6, 12)
    refined, summary = _m1_refine(units, anchor, gains, verify, deal_cap, check_cap)
    return refined, summary, cache_check


def _m1_metric(state, arch, row):
    desc = e05.describe(state, arch)
    assert all(row[k] == v for k, v in desc.items())
    return dict(KLD=row["KLD"], PPL=row["PPL"], actual_bpe=desc["actual_bpe"], K=desc["K"], V=desc["V"],
                K_4bit_slots=desc["K"][3], V_4bit_slots=desc["V"][3],
                controlled_bytes=28 * (len(state) * 4608 + 512 * e05.cost(state)))


@torch.inference_mode()
def run_module_1(run, old_luts, old_metrics):
    started = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    ctx = _M1Forward(run)
    model_name = prior.NAMES[run.arch]
    inherited = old_luts["models"][model_name]
    old_best = old_metrics["module_1_topdown_and_bestb"][model_name]
    old_joint = old_metrics["module_2_swap_1forN"][model_name]
    tables = {"Refined_b": {}, "Layer_b": {}, "Layer_b_floor": {}}
    diag = dict(trades={}, clean_layer_stages={}, cache_audits={}, task_A_4k_coordinates=ctx.offsets)
    width = ctx.heads
    clean = [3] * (prior.SHAPES[run.arch][0] * 2)
    for step, budget in enumerate(reversed(M1_BUDGETS)):
        b = e05.key(budget)
        best = inherited["Best_b"][b]
        e05.verify_budget(best, budget)
        assert set(best) <= {0, 3} and len(best) == len(clean) * width
        refined, info, check = _m1_search(ctx, "head-" + b, best, 1, audit=step == 0)
        info["EXP06_Best_b_cal_kld"] = old_best[b]["Best_b"][e05.CAL]["KLD"]["mean"]
        if check:
            diag["cache_audits"]["head"] = check
        tables["Refined_b"][b] = refined
        diag["trades"][b] = {"Refined_b": info}

        active = [i for i, state in enumerate(clean) if state == 3]
        anchor, gains, _ = ctx.scan("clean-layer-" + b, clean, width, active)
        # Positive loss means degradation. Negative losses remain first in line.
        ranking = sorted(active, key=lambda unit: (-statistics.fmean(gains[unit]), unit))
        fraction = (budget - 2.25) * len(clean) / 2
        main_count, floor_count = math.ceil(fraction), math.floor(fraction)
        counts = {"Layer_b": main_count}
        if floor_count != main_count:
            assert run.arch == "qwen"
            counts["Layer_b_floor"] = floor_count
        assert main_count <= len(active)
        stage = dict(anchor_4bit_units=len(active), anchor_cal_kld=statistics.fmean(anchor), variants={})
        for track, count in counts.items():
            clean_target = clean.copy()
            for i in ranking[:len(active) - count]:
                clean_target[i] = 0
            units, info, _ = _m1_search(ctx, f"{track}-{b}", clean_target, width)
            lut = _m1_expand(units, width)
            desc = e05.describe(lut, run.arch)
            assert units.count(3) == count and desc["actual_bpe"] == 2.25 + 2 * count / len(units)
            stage["variants"][track] = dict(units_4bit=count, actual_bpe=desc["actual_bpe"],
                                           downgraded=ranking[:len(active) - count])
            tables[track][b] = lut
            diag["trades"][b][track] = info
            if track == "Layer_b":
                next_anchor = clean_target
        clean = next_anchor
        diag["clean_layer_stages"][b] = stage
        print("module_1", run.arch, b, "calibration complete", flush=True)

    # Frozen EXP-06 validation scores also apply to any unchanged, identical LUT.
    ctx.cal_banks.clear()
    historical = {}
    for b in map(e05.key, M1_BUDGETS):
        historical[tuple(inherited["Best_b"][b])] = old_best[b]["Best_b"][e05.VAL]
        historical[tuple(inherited["Head_b+g"][b])] = old_joint[b]["after"][e05.VAL]
    val = ctx.validate(tables, historical)
    metrics = {}
    for budget in M1_BUDGETS:
        b = e05.key(budget)
        best, joint = inherited["Best_b"][b], inherited["Head_b+g"][b]
        rows = {"Best_b": _m1_metric(best, run.arch, old_best[b]["Best_b"][e05.VAL]),
                "Head_b+g": _m1_metric(joint, run.arch, old_joint[b]["after"][e05.VAL])}
        for track, table in tables.items():
            if b in table:
                rows[track] = _m1_metric(table[b], run.arch, val[tuple(table[b])])
        for state in (best, joint, tables["Refined_b"][b]):
            e05.verify_budget(state, budget)
        if budget == 3.0:
            assert {r["controlled_bytes"] for r in rows.values()} == {28 * len(best) * 6144}
        rows["relative_reduction"] = {
            candidate + "_vs_" + reference: {
                metric: {s: 1 - rows[candidate][metric][s] / rows[reference][metric][s] for s in ("mean", "median")}
                for metric in ("KLD", "PPL")}
            for candidate, reference in (("Refined_b", "Best_b"), ("Refined_b", "Layer_b"),
                                         ("Head_b+g", "Refined_b"))}
        metrics[b] = rows
    diag["runtime"] = e05.frozen.runtime(started)
    return metrics, tables, diag


_M2_QUERY = "\nWhat is the 7-digit secret code for {k1}? Output ONLY the 7-digit number on one line."
_M2_BANDS = {"front": (1, 41), "middle": (42, 82), "back": (83, 124)}


def _m2_assignment(doc, legacy):
    if doc in legacy:
        return legacy[doc]
    seed = int(hashlib.sha256(f"42/EXP-07/niah/{doc}".encode()).hexdigest(), 16)
    rng = random.Random(seed)
    keys = rng.sample(frozen.KEYS, 28)
    values = list(map(str, rng.sample(range(1000000, 10000000), 28)))
    target = rng.choice(frozen.KEYS)
    return dict(keys=keys, values=values, targets=[target], expected=[values[keys.index(target)]])


def _m2_datasets(run, books_dir):
    """Choose the same books and source character on both architectures before any evaluation."""
    if hasattr(run, "prepared_sets07"):
        return run.prepared_sets07
    books_dir = Path(books_dir)
    if (books_dir / "train").is_dir():
        books_dir = books_dir / "train"
    originals = prior.SOURCE / "books"
    splits = run.cfg["splits"]
    unavailable = {doc for parts in splits.values() for ids in parts.values() for doc in ids}
    forbidden = {doc for parts in splits.values() for part in ("Dev/Cal", "Test") for doc in parts[part]}
    extra = sorted({f"train/{p.name}" for p in books_dir.glob("*.txt")
                    if re.fullmatch(r"[0-9]+\.txt", p.name)} - unavailable)
    random.Random(42).shuffle(extra)
    other_tok = (run.tok if run.arch == "llama" else
                 AutoTokenizer.from_pretrained(prior.PATHS["llama"], local_files_only=True))
    source_tok = run.source_tok
    encode = lambda tok, text: tok.encode(text, add_special_tokens=False)
    head, tail = prior.template_parts(run.tok)
    header = encode(run.tok, head)
    qwen_header_len = len(encode(source_tok, prior.template_parts(source_tok)[0]))
    llama_header_len = len(encode(other_tok, prior.template_parts(other_tok)[0]))
    assert len(header) <= 128
    consumed = set()
    results = {}

    def take_sample(task, doc, qwen_start, context):
        assert re.fullmatch(r"train/[0-9]+\.txt", doc) and doc not in forbidden
        book = originals / Path(doc).name if doc in unavailable else books_dir / Path(doc).name
        blob = book.read_bytes()
        source = blob.decode("utf-8")
        qwen = source_tok(source, add_special_tokens=False, return_offsets_mapping=True)
        qtoks = qwen["input_ids"]
        prefix_length = context - 256
        # EXP-04's 4K retrieval windows contain the original chat header inside the 3840 tokens.
        qwen_needed = context if context == 16384 else prefix_length - qwen_header_len
        llama_needed = context if context == 16384 else prefix_length - llama_header_len
        if len(qtoks) < qwen_needed:
            return None
        # EXP-04 convention: Qwen slices its original tokenization, Llama retokenizes from that character.
        # At 16K, retain the old passage start when both tokenizers have enough remaining tokens.
        if context == 16384 and len(qtoks) - qwen_start < context:
            qwen_start = 0
        char_start = qwen["offset_mapping"][qwen_start][0]
        llama = encode(other_tok, source[char_start:])
        if context == 16384 and len(llama) < context and qwen_start:
            qwen_start = 0
            char_start = qwen["offset_mapping"][0][0]
            llama = encode(other_tok, source[char_start:])
        if len(qtoks) - qwen_start < qwen_needed or len(llama) < llama_needed:
            return None
        tokens = qtoks[qwen_start:] if run.arch == "qwen" else llama
        meta = dict(id=doc,
                    source_qwen_start_token=qwen_start, source_character_start=char_start,
                    prefix_length=prefix_length, controllable_pages=prefix_length // 128 - 2)
        if task == "pg19":
            assert context == 16384 and meta["controllable_pages"] == 124
            meta.update(source_tokens_taken_from_start=context, suffix_length=256)
            return meta, tokens[:prefix_length], [], tokens[prefix_length:context], None
        prefix = header + tokens[:prefix_length - len(header)]
        assignment = _m2_assignment(doc, run.specs)
        n_pool = meta["controllable_pages"]
        pages = [1 + round(i * (n_pool - 1) / 27) for i in range(28)]
        assert len(set(pages)) == 28 and pages[0] == 1 and pages[-1] == n_pool
        spans = []
        for page, key, value in zip(pages, assignment["keys"], assignment["values"]):
            needle = frozen.NEEDLE.format(key=key, value=value)
            ids = encode(run.tok, needle)
            begin = page * 128 + (128 - len(ids)) // 2
            end = begin + len(ids)
            assert begin // 128 == (end - 1) // 128 == page and run.tok.decode(ids) == needle
            prefix[begin:end] = ids
            spans.append([begin, end])
        target = assignment["targets"][0]
        expected = assignment["expected"][0]
        idx = assignment["keys"].index(target)
        assert assignment["values"][idx] == expected
        query = encode(run.tok, _M2_QUERY.format(k1=target) + tail)
        labels = encode(run.tok, expected)
        assert len(prefix) == prefix_length and prefix_length + len(query) + max(16, len(labels)) <= context
        meta.update(source_tokens_taken_from_start=prefix_length - len(header),
                    needle_pages=pages, needle_token_spans=spans, target_key=target, target_page=pages[idx],
                    assigned_keys=assignment["keys"], assigned_values=assignment["values"])
        return meta, prefix, query, labels, expected

    for label, task, context, n in (("niah_4k", "niah", 4096, 32),
                                   ("niah_16k", "niah", 16384, 16),
                                   ("pg19_16k", "pg19", 16384, 16)):
        part = "B" if task == "niah" else "A"
        rows = []
        for record in run.cfg["samples"][part]["Dev/Val"]:
            sample = take_sample(task, record["id"], record["start_token"], context)
            if sample is None:
                if context == 4096:
                    raise ValueError(f"locked NIAH 4K source is too short: {record['id']}")
                continue
            rows.append(sample)
        assert len(rows) <= n
        if len(rows) < n:
            for doc in extra:
                if doc in consumed:
                    continue
                sample = take_sample(task, doc, 0, context)
                if sample is not None:
                    rows.append(sample)
                    consumed.add(doc)
                if len(rows) == n:
                    break
        if len(rows) != n:
            raise ValueError(f"{label}: found {len(rows)}/{n} eligible PG19 train books in {books_dir}")
        assert len({row[0]["id"] for row in rows}) == n
        results[label] = rows
    return results


def _m2_grade(line, expected):
    number = re.search(r"(?<![0-9])[0-9]{7}(?![0-9])", line)
    return {"Exact_Match": int(number is not None and number.group() == expected),
            "Clean_EM": int(line == expected)}


def _m2_cache(fp):
    return DynamicCache(list(fp))


def _m2_variant(fp, state):
    """Build one layout at a time. A 16K Llama cache is approximately 2 GiB."""
    if state is None:
        return fp
    length = fp[0][0].shape[-2]
    assert length % 128 == 0 and length // 128 in (30, 126)
    result = []
    for layer, pair in enumerate(fp):
        kvs = []
        for kv, original in enumerate(pair):
            assert original.dtype == torch.bfloat16 and original.shape[0] == 1
            heads = original.shape[1]
            slot_start = (2 * layer + kv) * heads
            codes = state[slot_start:slot_start + heads]
            assert len(codes) == heads and set(codes) <= {0, 1, 2, 3}
            target = original.clone()
            pages = original[0].reshape(heads, length // 128, 128, 128)
            dest = target[0].view_as(pages)
            for code in set(codes):
                idx = [i for i, c in enumerate(codes) if c == code]
                dest[idx, 1:-1] = frozen.quantize(pages[idx, 1:-1], e05.STATES[code], kv)
            # Both protected pages remain the actual BF16 prefill bytes.
            assert torch.equal(dest[:, 0], pages[:, 0]) and torch.equal(dest[:, -1], pages[:, -1])
            kvs.append(target)
        result.append(tuple(kvs))
    return result


def _m2_lprobs(model, raw, prefix_logit, query, labels, device):
    ids = torch.tensor([query + labels[:-1]], dtype=torch.long, device=device)
    kv = _m2_cache(raw)
    hidden = model.model(input_ids=ids, past_key_values=kv, use_cache=True).last_hidden_state
    e05.check_cache(kv)
    assert kv.get_seq_length() == raw[0][0].shape[-2] + ids.shape[-1]
    if query:
        logits = model.lm_head(hidden[:, len(query) - 1:])[0].float()
    else:
        logits = torch.cat((prefix_logit, model.lm_head(hidden)[0].float()))
    assert logits.shape[0] == len(labels)
    return logits.log_softmax(-1)


def _m2_decode(run, raw, query):
    cache = _m2_cache(raw)
    ids = torch.tensor([query], device=run.model.device)
    output = []
    for _ in range(16):
        hidden = run.model.model(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state
        logits = run.model.lm_head(hidden[:, -1:])
        assert logits.isfinite().all()
        ids = logits.argmax(-1)
        token = ids.item()
        if token in frozen.EOS:
            break
        output.append(token)
        if "\n" in run.tok.decode(output, skip_special_tokens=True):
            break
    e05.check_cache(cache)
    return run.tok.decode(output, skip_special_tokens=True).partition("\n")[0].removesuffix("\r")


def _m2_summarize(rows):
    values = [r["KLD"] for r in rows]
    stats = dict(mean=statistics.fmean(values), median=statistics.median(values),
                 std=statistics.pstdev(values), max=max(values))
    summary = dict(n=len(rows), KLD=stats)
    if "PPL" in rows[0]:
        ppls = [r["PPL"] for r in rows]
        summary["PPL"] = dict(mean=statistics.fmean(ppls), median=statistics.median(ppls))
    else:
        for metric in ("Exact_Match", "Clean_EM"):
            summary[metric] = statistics.fmean(r[metric] for r in rows)
    return summary


@torch.inference_mode()
def _m2_eval(run, label, dataset, policies, log, include_bands=False):
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    folder = Path(run.work) / ("exp07-module2-" + run.arch) / label
    folder.mkdir(parents=True, exist_ok=True)
    rows = {name: [] for name in policies}
    bands = {name: [] for name in _M2_BANDS} if include_bands else {}
    dev = run.model.device
    by_state = {k: "BF16" if state is None else "".join(map(str, state)) for k, state in policies.items()}
    for meta, prefix, query, labels, expected in dataset:
        file = folder / (Path(meta["id"]).stem + ".json")
        stored = json.loads(file.read_text()) if file.is_file() else {}
        if stored.get("id") != meta["id"]:
            stored = dict(id=meta["id"], results={}, bands={})
        table = stored["results"]
        band_state = by_state.get("Refined_b@3.000")
        needed = [k for k, h in by_state.items() if h not in table or (
            k == "Refined_b@3.000" and include_bands and h not in stored["bands"])]
        if needed:
            ids = torch.tensor([prefix], device=dev)
            pre = run.model.model(input_ids=ids, use_cache=True)
            e05.check_cache(pre.past_key_values)
            fp = tuple((l.keys, l.values) for l in pre.past_key_values.layers)
            assert all(l.shape[-2:] == (len(prefix), 128) for pair in fp for l in pair)
            prefix_logit = run.model.lm_head(pre.last_hidden_state[:, -1]).float()
            del pre
            ref = _m2_lprobs(run.model, fp, prefix_logit, query, labels, dev)
            assert ref.isfinite().all()
            prob = ref.exp()
            for k in needed:
                h = by_state[k]
                raw = _m2_variant(fp, policies[k])
                if h not in table:
                    logp = ref if policies[k] is None else _m2_lprobs(run.model, raw, prefix_logit, query, labels, dev)
                    kl = (prob * (ref - logp)).sum(-1).mean().item()
                    assert math.isfinite(kl) and (policies[k] is not None or kl == 0.)
                    row = dict(KLD=kl)
                    if expected is None:
                        target = torch.tensor(labels, device=dev)[:, None]
                        row["PPL"] = math.exp(-logp.gather(1, target).mean().item())
                        assert math.isfinite(row["PPL"])
                    else:
                        line = _m2_decode(run, raw, query)
                        row.update(_m2_grade(line, expected))
                        if policies[k] is None and not row["Exact_Match"]:
                            row["first_line"] = line
                    table[h] = row
                    del logp
                if include_bands and k == "Refined_b@3.000" and h not in stored["bands"]:
                    restored = {}
                    # Rebuild one layer-pair slice at a time, sharing all other BF16 storage.
                    for name, (first, last) in _M2_BANDS.items():
                        cut = slice(first * 128, (last + 1) * 128)
                        for base, quant in zip(fp, raw):
                            for b, q in zip(base, quant):
                                q[:, :, cut].copy_(b[:, :, cut])
                        logp = _m2_lprobs(run.model, raw, prefix_logit, query, labels, dev)
                        kl = (prob * (ref - logp)).sum(-1).mean().item()
                        assert math.isfinite(kl)
                        restored[name] = kl
                        del logp
                        if name != "back":
                            # Undo this intervention before testing the next band.
                            for layer, (base, quant) in enumerate(zip(fp, raw)):
                                for kv, (b, q) in enumerate(zip(base, quant)):
                                    heads = b.shape[1]
                                    codes = policies[k][(2*layer+kv)*heads:(2*layer+kv+1)*heads]
                                    dest = q[0, :, cut].unflatten(1, (last - first + 1, 128))
                                    src = b[0, :, cut].unflatten(1, (last - first + 1, 128))
                                    for code in set(codes):
                                        idx = [i for i, c in enumerate(codes) if c == code]
                                        dest[idx] = frozen.quantize(src[idx], e05.STATES[code], kv)
                    stored["bands"][h] = restored
                del raw
                e05.write(file, stored)
            del ref, prob, fp, prefix_logit
        for k, h in by_state.items():
            rows[k].append(table[h])
            if k == "BF16" and "first_line" in table[h]:
                log("niah_bf16_failure", arch=run.arch, task=label, id=meta["id"], first_line=table[h]["first_line"])
        if include_bands:
            for name in bands:
                bands[name].append(table[band_state]["KLD"] - stored["bands"][band_state][name])
    log("module2_runtime", arch=run.arch, task=label, seconds=time.monotonic()-t0,
        peak_cuda_bytes=torch.cuda.max_memory_allocated())
    paired = {}
    if label.startswith("niah_"):
        for k, values in rows.items():
            if not k.startswith("Refined_b@"):
                continue
            budget = k.split("@")[1]
            layer = rows["Layer_b@" + budget]
            assert len(values) == len(layer) == len(dataset)
            paired[budget] = {}
            for metric in ("Exact_Match", "Clean_EM"):
                deltas = [x[metric] - y[metric] for x, y in zip(values, layer)]
                paired[budget][metric] = dict(wins=deltas.count(1), ties=deltas.count(0),
                                              losses=deltas.count(-1), mean_diff_pt=100 * statistics.fmean(deltas))
    return {k: _m2_summarize(v) for k, v in rows.items()}, bands, paired


def _m2_gate_metrics(result):
    bf = result["BF16"]["Exact_Match"]
    low = result["2g128"]["Exact_Match"]
    if bf < .9375:
        status = "bf16_below_threshold"
    elif low >= .875:
        status = "no_cliff"
    elif low > .625:
        status = "shallow_cliff"
    else:
        status = "passed"
    return dict(gate_passed=status == "passed", status=status, skip_remaining_luts=bf < .9375 or low >= .875,
                BF16_Exact_Match=bf, uniform_2g128_Exact_Match=low,
                controls={k: result[k] for k in ("BF16", "2g128")})


def _m2_config(datasets):
    return dict(samples={label: [s[0] for s in rows] for label, rows in datasets.items()},
                query=_M2_QUERY, sample_order="locked Dev/Val in archived order then sorted available fresh train IDs shuffled by Random(42)",
                new_passage_start=0, length_eligibility="both tokenizers", new_assignments="per-book SHA256 seed 42/EXP-07/niah/{doc}",
                clean_em="literal first line equals target", exact_match="first bounded seven-digit ASCII run on first line",
                page_placement="1 + round(i*(pool_pages-1)/27), i=0..27",
                max_new_tokens=16, generation_stop=["newline", "EOS"])


def module2(run, states, books_dir, log):
    datasets = _m2_datasets(run, books_dir)
    metrics, gates = {}, {}
    for label, dataset in datasets.items():
        budgets = ("2.625", "3.000", "3.250") if label != "niah_4k" else ("2.375", "2.625", "3.000", "3.250")
        controls = ["BF16", "2g128", "2g32", "K4g128_V2g128"]
        names = controls + [f"{track}@{b}" for b in budgets for track in ("Refined_b", "Layer_b", "Head_b+g")]
        if label.startswith("niah_"):
            length = label.split("_")[-1]
            gate_policies = {k: states[k] for k in ("BF16", "2g128")}
            metrics[label], _, _ = _m2_eval(run, label, dataset, gate_policies, log)
            gates[length] = _m2_gate_metrics(metrics[label])
            log("niah_gate", arch=run.arch, length=length, **gates[length])
            if gates[length]["skip_remaining_luts"]:
                continue
            policies = {k: states[k] for k in names if k not in gate_policies}
            remaining, _, paired = _m2_eval(run, label, dataset, policies, log)
            metrics[label].update(remaining)
            metrics.setdefault("niah_paired_head_minus_layer", {})[label] = paired
        else:
            policies = {k: states[k] for k in names}
            metrics[label], bands, _ = _m2_eval(run, label, dataset, policies, log, include_bands=True)
            reductions = {name: statistics.fmean(values) for name, values in bands.items()}
            low, high = min(reductions.values()), max(reductions.values())
            ratio = high / low if low != 0 else None
            band_result = dict(delta_KLD_band=reductions, max_over_min=ratio,
                               ratio_status="zero_minimum" if low == 0 else "signed" if low < 0 else "positive",
                               pages={k: list(v) for k, v in _M2_BANDS.items()})
            log("position_bands_16k", arch=run.arch, **band_result)
            metrics["position_bands"] = band_result
    metrics["gates"] = gates
    return metrics, _m2_config(datasets)


# EXP-07 downstream tasks. Only development IDs are eligible for prompt construction.

DS_LB_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
DS_GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
DS_EVAL_REV = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
DS_LB = ("hotpotqa", "repobench-p")
DS_SHOT_INSTRUCTION = "Solve each math problem step by step. End your answer with #### followed by the final number."
DS_POLICY_NAMES = ("BF16", "2g128", "2g32", "K4g128_V2g128", "Layer_b@3.000",
                   "Refined_b@2.625", "Refined_b@3.000", "Head_b+g@3.000")


def _ds_chat_ids(tokenizer, messages):
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def _ds_ranges(length, limit=None):
    if limit is None or length <= limit:
        return [[0, length]]
    return [[0, limit // 2], [length - limit // 2, length]]


def _ds_pack(sample_id, tokens, answers, limit=None):
    ranges = _ds_ranges(len(tokens), limit)
    ids = [token for begin, end in ranges for token in tokens[begin:end]]
    n = len(ids)
    pages = n // 128 - 2
    meta = dict(id=sample_id, original_prompt_tokens=len(tokens), retained_ranges=ranges,
                prefix_tokens=n, controllable_pages=pages, controllable_fraction=128 * pages / n)
    return dict(ids=ids, answers=answers, meta=meta)


def _ds_allowed_rows(path, task, permitted):
    id_pattern = re.compile(rb'(?<!\\)"_id"\s*:\s*"([a-f0-9]+)"')
    selected = {}
    with path.open("rb") as stream:
        for line in stream:
            matches = id_pattern.findall(line)
            if len(matches) != 1:
                raise ValueError(f"Unrecognized LongBench ID in {path.name}")
            key = "longbench/" + task + "/" + matches[0].decode("ascii")
            if key in permitted:
                row = json.loads(line)
                assert key not in selected and key.split("/")[-1] == row["_id"]
                selected[key] = row
    assert set(selected) == permitted, (task, len(selected), len(permitted))
    return selected


def prepare_downstream(data_dir, split_root, tokenizers):
    import fuzzywuzzy
    from fuzzywuzzy import fuzz

    assert set(tokenizers) == {"qwen", "llama"}
    data_dir = Path(data_dir)
    train_path = data_dir / "gsm8k-train.jsonl"
    prompt_path = data_dir / "dataset2prompt.json"
    templates = json.loads(prompt_path.read_text(encoding="utf-8"))
    samples = {arch: {} for arch in tokenizers}
    manifest = dict(seed=42, per_task_n=32, gsm8k_demonstrations=list(range(16)),
                    gsm8k_instruction=DS_SHOT_INSTRUCTION,
                    gsm8k_template="native system instruction, sixteen native user/assistant pairs, then user problem",
                    gsm8k_train_revision=DS_GSM_REV, longbench_data_revision=DS_LB_REV,
                    longbench_evaluator_revision=DS_EVAL_REV, longbench_templates={t: templates[t] for t in DS_LB},
                    longbench_eligibility="union of frozen D_cal and D_sel, >=2304 native prompt tokens on both models",
                    sampling="independent random.Random(42).sample for each task; LongBench lexical ID, GSM8K train order",
                    truncation="native templated tokens, concatenate [0,4096) and [L-4096,L) only when L>8192",
                    first_decode="greedy token from full BF16 prompt prefill logits, then decode against the forked cache",
                    gsm8k_stream_window_origin="first generated token after the full prompt",
                    decode_stops="model generation_config.eos_token_id or configured cap",
                    max_new_tokens={"hotpotqa":64, "repobench-p":64, "gsm8k":384},
                    fuzzywuzzy_version=fuzzywuzzy.__version__, fuzzywuzzy_matcher=fuzz.SequenceMatcher.__module__,
                    tasks={})
    for task in DS_LB:
        allowed = set()
        for part in ("D_cal", "D_sel"):
            path = Path(split_root) / "longbench" / task / (part + ".txt")
            ids = path.read_text(encoding="utf-8").splitlines()
            assert all(k.startswith(f"longbench/{task}/") for k in ids) and not allowed.intersection(ids)
            allowed.update(ids)
        data_path = data_dir / (task + ".jsonl")
        rows = _ds_allowed_rows(data_path, task, allowed)
        candidates = {}
        for key in sorted(rows):
            row = rows[key]
            chat = [dict(role="user", content=templates[task].format(**row))]
            packed = {arch: _ds_pack(key, _ds_chat_ids(t, chat), row["answers"], 8192)
                      for arch, t in tokenizers.items()}
            if all(s["meta"]["prefix_tokens"] >= 2304 for s in packed.values()):
                candidates[key] = packed
        if len(candidates) < 32:
            raise ValueError(f"{task} has only {len(candidates)} eligible development IDs")
        chosen = random.Random(42).sample(sorted(candidates), 32)
        for arch in tokenizers:
            samples[arch][task] = [candidates[k][arch] for k in chosen]
        manifest["tasks"][task] = dict(eligible_n=len(candidates), selected_ids=chosen,
                                       remaining_development_n=len(allowed) - len(chosen))

    with train_path.open(encoding="utf-8") as stream:
        train = [json.loads(line) for line in stream]
    assert len(train) == 7473
    examples = train[:16]
    chat = [dict(role="system", content=DS_SHOT_INSTRUCTION)]
    for example in examples:
        chat.extend([dict(role="user", content=example["question"]), dict(role="assistant", content=example["answer"])])
    chosen = random.Random(42).sample(range(16, len(train)), 32)
    manifest["tasks"]["gsm8k"] = dict(selected_indices=chosen, eligible_n=len(train) - 16)
    for arch, tok in tokenizers.items():
        selected = []
        for index in chosen:
            row = train[index]
            ids = _ds_chat_ids(tok, chat + [dict(role="user", content=row["question"])])
            selected.append(_ds_pack(f"gsm8k/train/{index}", ids, [row["answer"]]))
            if len(ids) < 2048:
                raise ValueError(f"Locked GSM8K selection is too short: {arch} train/{index}, {len(ids)} tokens")
        samples[arch]["gsm8k"] = selected
        for task, batch in samples[arch].items():
            metadata = [s["meta"] for s in batch]
            assert len({s["id"] for s in metadata}) == len(metadata) == 32
            assert min(s["controllable_pages"] for s in metadata) >= (14 if task == "gsm8k" else 16)
            manifest["tasks"][task].setdefault("by_model", {})[arch] = metadata
    return samples, manifest


def _ds_score(task, text, answers):
    from fuzzywuzzy import fuzz
    if task == "gsm8k":
        pattern = r"#### (\-?[0-9\.\,]+)"
        gold = re.search(pattern, answers[0])
        assert gold is not None and len(answers) == 1
        pred = re.search(pattern, text)
        return float(pred is not None and pred[1].replace(",", "") == gold[1].replace(",", ""))
    if task == "repobench-p":
        code = next((line for line in text.lstrip("\n").split("\n")
                     if not any(marker in line for marker in ("`", "#", "//"))), "")
        return max(fuzz.ratio(code, answer) for answer in answers) / 100
    assert task == "hotpotqa"

    def tokens(s):
        bare = s.lower().translate(str.maketrans("", "", string.punctuation))
        return re.sub(r"\b(a|an|the)\b", " ", bare).split()

    pred = tokens(text)
    totals = []
    for answer in answers:
        gold = tokens(answer)
        common = sum((Counter(pred) & Counter(gold)).values())
        totals.append(2 * common / (len(pred) + len(gold)) if common else 0.)
    return max(totals)


def _ds_quantize_range(cache_row, lo, hi, codes, kv):
    """cache_row is one [heads,tokens,head_dim] tensor; lo is relative to the chosen segment."""
    import torch
    assert cache_row.dtype == torch.bfloat16 and cache_row.shape[-1] == 128
    assert 0 <= lo < hi <= cache_row.shape[1] and (hi - lo) % 128 == 0
    if codes is None:
        return
    assert len(codes) == cache_row.shape[0] and set(codes) <= {0, 1, 2, 3}
    for code in sorted(set(codes)):
        heads = [index for index, c in enumerate(codes) if c == code]
        source = cache_row[heads, lo:hi].reshape(len(heads), -1, 128, 128)
        result = frozen.quantize(source, e05.STATES[code], kv)
        cache_row[heads, lo:hi] = result.reshape(len(heads), hi - lo, 128)


def _ds_slice_policy(state, layer, kv, heads):
    if state is None:
        return None
    begin = (2 * layer + kv) * heads
    return state[begin:begin + heads]


def _ds_fork_cache(base, states, prefix_len):
    import torch
    from transformers import DynamicCache
    pool_end = (prefix_len // 128 - 1) * 128
    layers = []
    for index, layer in enumerate(base.layers):
        pair = []
        for kv, raw in enumerate((layer.keys, layer.values)):
            batch, heads, seq, dim = raw.shape
            assert (batch, seq, dim) == (1, prefix_len, 128) and raw.dtype == torch.bfloat16
            x = raw.expand(len(states), -1, -1, -1).clone()
            for row, state in enumerate(states):
                _ds_quantize_range(x[row], 128, pool_end, _ds_slice_policy(state, index, kv, heads), kv)
            pair.append(x)
        layers.append(tuple(pair))
    return DynamicCache(layers)


def _ds_seal_generated_page(cache, states, alive, lo):
    hi = lo + 128
    assert cache.get_seq_length() == hi
    for index, layer in enumerate(cache.layers):
        for kv, tensor in enumerate((layer.keys, layer.values)):
            assert tensor.shape[2] == hi
            for row, (state, active) in enumerate(zip(states, alive)):
                if active:
                    codes = _ds_slice_policy(state, index, kv, tensor.shape[1])
                    _ds_quantize_range(tensor[row], lo, hi, codes, kv)


def _ds_decode_batch(model, tok, base, first_logits, states, stream):
    import torch
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
    n, batch = base.get_seq_length(), len(states)
    cache = _ds_fork_cache(base, states, n)
    assert first_logits.shape[:2] == (1, 1)
    logits = first_logits.expand(batch, -1, -1)
    generated = [[] for _ in states]
    sealed = [0] * batch
    active = [True] * batch
    limit = 384 if stream else 64
    finite_winners = torch.ones((), dtype=torch.bool, device=logits.device)
    for step in range(1, limit + 1):
        winning_logits, new = logits.max(-1)
        finite_winners &= winning_logits.isfinite().all()
        for row, token in enumerate(new.flatten().tolist()):
            if active[row]:
                if token in eos:
                    active[row] = False
                else:
                    generated[row].append(token)
        if not any(active):
            break
        if not stream and step == limit:
            break
        out = model.model(input_ids=new, past_key_values=cache, use_cache=True)
        if stream and step % 128 == 0:
            _ds_seal_generated_page(cache, states, active, n + step - 128)
            for row in range(batch):
                if active[row] and states[row] is not None:
                    sealed[row] += 1
        if step < limit:
            logits = model.lm_head(out.last_hidden_state[:, -1:, :])
    assert bool(finite_winners) and all(l.keys.dtype == l.values.dtype == torch.bfloat16 for l in cache.layers)
    for row, state in enumerate(states):
        expected = len(generated[row]) // 128 if stream and state is not None else 0
        assert sealed[row] == expected, (sealed[row], expected, len(generated[row]))
    active_tail = [len(answer) % 128 if stream else len(answer) for answer in generated]
    return [tok.decode(answer, skip_special_tokens=True) for answer in generated], sealed, active_tail


def _ds_sample_scores(model, tok, sample, task, names, policies):
    import torch
    began = time.monotonic()
    input_ids = torch.tensor([sample["ids"]], device=model.device, dtype=torch.long)
    prefill = model.model(input_ids=input_ids, use_cache=True)
    base = prefill.past_key_values
    first_logits = model.lm_head(prefill.last_hidden_state[:, -1:, :])
    del prefill
    scores, closed, active = {}, {}, {}
    for offset in range(0, len(names), 2):
        group = names[offset:offset + 2]
        states = [policies[k] for k in group]
        texts, pages, tails = _ds_decode_batch(model, tok, base, first_logits, states, task == "gsm8k")
        for label, prediction, count, tail in zip(group, texts, pages, tails):
            scores[label] = _ds_score(task, prediction, sample["answers"])
            closed[label] = count
            active[label] = tail
    return dict(id=sample["meta"]["id"], scores=scores, closed=closed, tail=active,
                elapsed_seconds=time.monotonic() - began, peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())


@torch.inference_mode()
def run_downstream(arch, model, tok, samples, policies, log, checkpoint_root):
    result = {}
    for task in (*DS_LB, "gsm8k"):
        dataset = samples[task]
        assert len(dataset) == 32
        names = list(DS_POLICY_NAMES)
        if task == "gsm8k":
            names.append("Refined_b@3.250")
        lengths = [s["meta"]["controllable_fraction"] for s in dataset]
        coverage = dict(mean=statistics.fmean(lengths), min=min(lengths), max=max(lengths),
                        min_controllable_pages=min(s["meta"]["controllable_pages"] for s in dataset))
        if coverage["mean"] < 0.8:
            raise ValueError(f"{arch} {task} mean controllable token fraction is {coverage['mean']}")
        folder = Path(checkpoint_root) / arch / task
        plan = dict(samples=[s["meta"] for s in dataset], policies={k: policies[k] for k in names})
        plan_path = folder / "plan.json"
        if plan_path.exists():
            if frozen.read(plan_path) != plan:
                raise ValueError(f"Downstream checkpoint scope differs from the selected inputs or tables: {folder}")
        else:
            e05.write(plan_path, plan)
        rows = []
        for index, sample in enumerate(dataset):
            path = folder / f"sample-{index:02d}.json"
            if path.exists():
                row = frozen.read(path)
                assert row["id"] == sample["meta"]["id"] and set(row["scores"]) == set(names)
            else:
                row = _ds_sample_scores(model, tok, sample, task, names, policies)
                e05.write(path, row)
            rows.append(row)
        scores = {name: [r["scores"][name] for r in rows] for name in names}
        policy_metrics = {}
        metric = {"hotpotqa": "token_F1", "repobench-p": "Edit_Similarity", "gsm8k": "Exact_Match"}[task]
        for key, values in scores.items():
            assert len(values) == 32 and all(math.isfinite(v) and 0 <= v <= 1 for v in values)
            points = 100 * statistics.fmean(values)
            policy_metrics[key] = dict(metric=metric, n=len(values), score_pt=points, official_score=round(points, 2))
        refined = scores["Refined_b@3.000"]
        comparisons = {}
        for key, values in scores.items():
            differences = [a - b for a, b in zip(refined, values)]
            comparisons[key] = dict(mean_diff_pt=100 * statistics.fmean(differences),
                                    wins=sum(v > 0 for v in differences), ties=differences.count(0.),
                                    losses=sum(v < 0 for v in differences))
        log("downstream_task", arch=arch, task=task, decode_policy_batch=2, pool_fraction=coverage,
            elapsed_seconds=sum(r["elapsed_seconds"] for r in rows),
            peak_cuda_allocated_bytes=max(r["peak_cuda_allocated_bytes"] for r in rows),
            generated_pages_sealed={k:sum(r["closed"][k] for r in rows) for k in names},
            max_final_active_window_tokens=max(r["tail"][k] for r in rows for k in names),
            active_window_dtype="bfloat16")
        result[task] = dict(policies=policy_metrics, controllable_fraction=coverage,
                            **{"paired_vs_Refined_b@3.000": comparisons})
    return result


def _v07_all(values):
    values = list(values)
    if False in values:
        return False
    return True if values and all(v is True for v in values) else None


def _v07_any(values):
    values = list(values)
    if True in values:
        return True
    return False if values and all(v is False for v in values) else None


def _v07_reduction(baseline, candidate):
    return (baseline - candidate) / baseline if baseline > 0 else None


def verdict07(m1, m2, m3):
    """Evaluate registered inequalities on full-precision aggregates; retain undefined decisions."""
    budgets = ("2.625", "3.000", "3.250")
    controls = ("2g32", "K4g128_V2g128")
    per_model = {}
    for arch in ("qwen", "llama"):
        first, second, third = m1[arch], m2[arch], m3[arch]
        dense = second["pg19_16k"]
        pg19, head_vs_layer, four_gains, downstream, drift = {}, {}, {}, {}, {}
        moat_limits, close_gap, score_signs = [], [], []
        observed_go, drift_at_equal_bytes, drift_at_other_budgets = [], [], []
        for b in budgets:
            pg19[b] = {}
            for length, head, layer in (
                ("4k", first[b]["Refined_b"], first[b]["Layer_b"]),
                ("16k", dense["Refined_b@" + b], dense["Layer_b@" + b]),
            ):
                reduction = _v07_reduction(layer["KLD"]["mean"], head["KLD"]["mean"])
                moat = None if reduction is None else reduction >= .15
                gap = None if reduction is None else abs(reduction) < .10
                moat_limits.append(moat)
                close_gap.append(gap)
                pg19[b][length] = dict(refined_kld_reduction_vs_layer=reduction, at_least_15pct=moat,
                                       absolute_kld_gap_below_10pct_of_layer=gap)
            if b in ("3.000", "3.250"):
                head = dense["Refined_b@" + b]
                deltas = {k: dense[k]["KLD"]["mean"] - head["KLD"]["mean"] for k in controls}
                pg19[b]["16k"].update(
                    control_minus_refined_mean_kld=deltas,
                    control_minus_refined_mean_ppl={k: dense[k]["PPL"]["mean"] - head["PPL"]["mean"] for k in controls},
                    refined_minus_bf16_mean_ppl=head["PPL"]["mean"] - dense["BF16"]["PPL"]["mean"],
                    bf16_drop_pt=None)
                observed_go.append(all(delta > 0 for delta in deltas.values()))

        for label in ("niah_4k", "niah_16k"):
            block = second[label]
            gate = second["gates"][label.split("_")[-1]]
            head_vs_layer[label] = {}
            if gate["skip_remaining_luts"]:
                head_vs_layer[label]["status"] = "skipped_" + gate["status"]
                score_signs.append(None)
                if label == "niah_16k":
                    four_gains[label] = None
                    observed_go.append(None)
                continue
            for b in (("2.375", *budgets) if label == "niah_4k" else budgets):
                head, layer = block["Refined_b@" + b], block["Layer_b@" + b]
                diffs = {key: 100 * (head[key] - layer[key]) for key in ("Exact_Match", "Clean_EM")}
                head_vs_layer[label][b] = dict(head_minus_layer_pt=diffs)
                score_signs.append(diffs["Exact_Match"] >= 0)
                if label == "niah_16k" and b in ("3.000", "3.250"):
                    drop = 100 * (block["BF16"]["Exact_Match"] - head["Exact_Match"])
                    deltas = {k: 100 * (head["Exact_Match"] - block[k]["Exact_Match"]) for k in controls}
                    head_vs_layer[label][b].update(bf16_em_drop_pt=drop, drop_at_most_3pt=drop <= 3,
                                                    refined_minus_control_em_pt=deltas)
                    observed_go.extend((drop <= 3, all(v > 0 for v in deltas.values())))
            if label == "niah_16k":
                four_gains[label] = 100 * (block["Head_b+g@3.000"]["Exact_Match"] -
                                           block["Refined_b@3.000"]["Exact_Match"])

        for task in ("hotpotqa", "repobench-p", "gsm8k"):
            scores = {k: v["score_pt"] for k, v in third[task]["policies"].items()}
            head_vs_layer[task] = {"3.000": dict(head_minus_layer_pt=scores["Refined_b@3.000"] - scores["Layer_b@3.000"])}
            score_signs.append(head_vs_layer[task]["3.000"]["head_minus_layer_pt"] >= 0)
            four_gains[task] = scores["Head_b+g@3.000"] - scores["Refined_b@3.000"]
            downstream[task], drift[task] = {}, {}
            for b in budgets:
                name = "Refined_b@" + b
                if name not in scores:
                    downstream[task][b] = {"status": "not_scheduled"}
                    continue
                head = scores[name]
                drop = scores["BF16"] - head
                deltas = {k: head - scores[k] for k in (*controls, "Layer_b@3.000")}
                downstream[task][b] = dict(bf16_drop_pt=drop, drop_at_most_3pt=drop <= 3,
                                           refined_minus_control_pt=deltas)
                signal = drop > 5 and min(deltas["2g32"], deltas["Layer_b@3.000"]) < 0
                drift[task][b] = signal
                if b == "3.000":
                    drift_at_equal_bytes.append(signal)
                else:
                    drift_at_other_budgets.append(signal)
                if b in ("3.000", "3.250"):
                    observed_go.extend((drop <= 3, all(deltas[k] > 0 for k in controls)))

        ref3, joint3 = dense["Refined_b@3.000"], dense["Head_b+g@3.000"]
        four_kld = _v07_reduction(ref3["KLD"]["mean"], joint3["KLD"]["mean"])
        kld_limit = None if four_kld is None else four_kld < .10
        gains_under_2 = {k: None if v is None else v < 2.0 for k, v in four_gains.items()}
        ratio = second["position_bands"]["max_over_min"]
        band_signal = None if ratio is None else ratio > 2.5
        # Identical observed scores satisfy literal parity. Other nonzero differences
        # have no registered equivalence margin, nor is an aggregation scope specified.
        parity_deltas = [v["head_minus_layer_pt"]["Exact_Match"] for label in ("niah_4k", "niah_16k")
                         for b, v in head_vs_layer[label].items() if b in budgets]
        parity_deltas.extend(head_vs_layer[task]["3.000"]["head_minus_layer_pt"]
                             for task in ("hotpotqa", "repobench-p", "gsm8k"))
        equal_observations = [value == 0 for value in parity_deltas]
        if any(g["skip_remaining_luts"] for g in second["gates"].values()):
            equal_observations.append(None)
        all_equal = _v07_all(equal_observations)
        if _v07_any(close_gap) is False:
            catchup = False
        elif _v07_all(close_gap) is True and all_equal:
            catchup = True
        else:
            catchup = None
        # 3.000 is the specified equal-byte four-way test. Unequal-byte-only triggers
        # are reported separately because the drift clause does not state its budget.
        drift_signal = True if any(drift_at_equal_bytes) else None if any(drift_at_other_budgets) else False
        gates = {k: second["gates"][k]["gate_passed"] for k in ("4k", "16k")}
        per_model[arch] = dict(
            niah_gates=gates, pg19_head_vs_layer=pg19, task_head_vs_layer=head_vs_layer,
            moat_dense_all_cells_ge_15pct=_v07_all(moat_limits),
            task_head_observed_means_never_lower=_v07_all(score_signs),
            task_head_significantly_better=None,
            four_state_score_gain_pt_at_3bpe=four_gains,
            four_state_score_gain_below_2pt=gains_under_2,
            four_state_16k_kld_reduction_at_3bpe=four_kld,
            four_state_16k_kld_reduction_below_10pct=kld_limit,
            two_state_all_numeric_limits=_v07_all([kld_limit, *gains_under_2.values()]),
            downstream_refined=downstream, go_observed_scored_cells_pass=_v07_all(observed_go),
            pivot_position_ratio=ratio, pivot_position=band_signal,
            pivot_downstream_drift_by_budget=drift, pivot_downstream_drift=drift_signal,
            pivot_drift_at_unequal_bytes=any(drift_at_other_budgets),
            layer_exact_parity_all_tested_scores=all_equal, pivot_layer_catchup=catchup)

    results = list(per_model.values())
    gates_pass = all(all(r["niah_gates"].values()) for r in results)
    moat_kld = _v07_all(r["moat_dense_all_cells_ge_15pct"] for r in results)
    two_state = _v07_all(r["two_state_all_numeric_limits"] for r in results)
    never_lower = _v07_all(r["task_head_observed_means_never_lower"] for r in results)
    moat = _v07_all([moat_kld, never_lower, None])  # The significance test was not registered.
    observed = _v07_all(r["go_observed_scored_cells_pass"] for r in results)
    go = _v07_all([moat, two_state, observed, None])  # No points scale for PG-19.
    pivot = _v07_any(r[k] for r in results for k in ("pivot_position", "pivot_downstream_drift", "pivot_layer_catchup"))
    if pivot is True:
        decision = "Pivot"
    elif go is True:
        decision = "Go"
    elif go is False and pivot is False:
        decision = "Go_criteria_failed"
    else:
        decision = "unadjudicated"
    return dict(
        decision=decision, by_arch=per_model, all_niah_gates_pass=gates_pass,
        moat_pg19_numeric=moat_kld, moat=moat, two_state_all_registered_numeric_limits=two_state,
        go_scored_conditions=observed, go=go, pivot=pivot,
        interpretation=[
            "Null denotes an undefined or unresolved criterion. No significance test, alpha, or task equivalence margin was registered.",
            "Scores use signed gains of the four-state table over Refined_b. Positive values favor four states.",
            "PG-19 has KLD and PPL, with no registered points conversion. The 16K NIAH Exact Match comparison is in percentage points.",
            "The LongBench grid measures Refined_b at 3.000 but does not schedule 3.250. KLD comparisons use Qwen Layer_b ceil where applicable.",
            "Task superiority uses observed signed score differences. Relative KLD changes use the comparison baseline as denominator."
        ])


ARCH07 = ("qwen", "llama")
METRIC_KEYS07 = ("module_1_4k_refined_and_layer", "module_2_16k_and_1key_niah", "module_3_downstream_tasks")
def inputs07():
    base = ROOT07 / "EXP-06_bg_equal_byte_verdict" / "out"
    cfg, specs, _ = e03.load_inputs(prior.EXP02)
    return frozen.read(base / "luts.json"), frozen.read(base / "metrics.json"), cfg, specs


def config07(work, cfg):
    static = dict(experiment=NAME07, seed=42, weights_frozen=True, dtype="bfloat16",
        attention="sdpa", test_split_touched=False, page_tokens=128,
        models={a:dict(model=prior.NAMES[a], path=str(prior.PATHS[a]), shape=prior.SHAPES[a],
                       head_slots=math.prod(prior.SHAPES[a]), layer_slots=2*prior.SHAPES[a][0]) for a in ARCH07},
        format_codes={str(c): dict(bits=b, group=g, bytes_per_head_page=4608 + 512*e05.UNITS[c])
                      for c,(b,g) in enumerate(e05.STATES)},
        quantization="K channel-wise / V token-wise, FP32 min/max affine, minimum scale 1e-8, ties-to-even, BF16 reconstruction, 32 bits metadata/group, 512 B alignment",
        budgets=M1_BUDGETS, page_protection="BF16 page 0 and [(floor(L/128)-1)*128,L); controllable full pages 1..P-2",
        dense_LM=dict(prefix_4k=3840,prefix_16k=16128,suffix=256,controllable_pages=[28,124]),
        refinement=dict(rounds=1, swaps="pure b 1-for-1", min_relative_gain=.005, min_LOO_strict=0,
            min_improved_cal_samples=10, recipient_min_improved=10, min_recipient_mean_gain_strict=0,
            fail_tabu=2, consecutive_fail_stop=5, head_limits=[10,20], layer_limits=[6,12],
            queue="positive predicted net gain descending, then donor and receiver indices; each pair submitted once",
            clean_layer_stages=[4.250,3.625,3.250,3.000,2.625,2.375],
            layer_branch="next clean stage uses unrefined ceil/exact LUT; floor forks from same clean ranking",
            validation="Qwen ceil for all primary comparisons, archive noninteger floor separately"),
        gates=dict(bf16_min=.9375, uniform_2g128_pass_max=.625, uniform_2g128_skip_min=.875,
                   scope="individual model and length; shallow cliffs keep the complete policy grid"),
        decoding=dict(greedy=True, niah_cap=16, longbench_cap=64, gsm8k_cap=384,
                      gsm8k_full_generated_page_closure=128, short_task_decode_dtype="bfloat16"),
        preregistration=dict(head_layer_min_KLD_reduction=.15, four_state_KLD_gain_limit=.10,
              four_state_task_gain_limit_pt=2., bf16_gap_go_max_pt=3., band_ratio_pivot_above=2.5,
              downstream_loss_pivot_above_pt=5., layer_parity_KLD_gap_strict=.10),
        runtime_target_seconds=10800, gpu="NVIDIA GeForce RTX 4090",
        historical_pg19_dev={p:cfg["samples"]["A"][p] for p in (e05.CAL,e05.VAL)},
        pg19_new_candidates="PG-19 train, >=65536 bytes, exclude 192 frozen books, sort eligible names, Random(42).sample(...,32)")
    return static


def policies07(arch, tables, old):
    states = {k:e05.uniform(arch, e05.GRID[k]) for k in ("BF16","2g128","2g32","K4g128_V2g128")}
    for b in map(e05.key, M1_BUDGETS):
        for name, lut in (("Refined_b",tables["Refined_b"][b]),("Layer_b",tables["Layer_b"][b]),
                          ("Head_b+g",old["models"][prior.NAMES[arch]]["Head_b+g"][b])):
            if name != "Layer_b":
                e05.verify_budget(lut, float(b))
            states[f"{name}@{b}"] = lut
    keys = ("2g32","Refined_b@3.000","Layer_b@3.000","Head_b+g@3.000")
    assert all(sum(4608+512*e05.UNITS[c] for c in states[k]) == len(states[k])*6144 for k in keys)
    return states


def prepare07(work, cfg, specs):
    data = work / "data"
    tok = {a:AutoTokenizer.from_pretrained(prior.PATHS[a], local_files_only=True) for a in ARCH07}
    ds, downstream_config = prepare_downstream(data, data / "splits", tok)
    prepared = {"downstream":downstream_config, "module2":{}}
    for a in ARCH07:
        ctx = SimpleNamespace(arch=a, tok=tok[a], source_tok=tok["qwen"], cfg=cfg, specs=specs)
        datasets = _m2_datasets(ctx, data / "pg19")
        prepared["module2"][a] = _m2_config(datasets)
        e05.write(work / "private" / f"inputs-{a}.json", dict(sets=datasets, downstream=ds[a]))
    for key, rows in prepared["module2"]["qwen"]["samples"].items():
        other = prepared["module2"]["llama"]["samples"][key]
        assert [(v["id"], v["source_character_start"]) for v in rows] == [(v["id"],v["source_character_start"]) for v in other]
    e05.write(work / "private" / "prepared.json", prepared)
    return prepared


def read_prep07(work, cfg, specs):
    path = work / "private" / "prepared.json"
    return frozen.read(path) if path.is_file() else prepare07(work, cfg, specs)


def compact_config07(config, work, metrics):
    """Return the archive view of the effective config; leave private replay inputs intact."""
    if "pg19_4k_samples" in config:
        return config
    work = Path(work)
    keep = ("experiment", "seed", "weights_frozen", "dtype", "attention", "test_split_touched", "page_tokens",
            "models", "format_codes", "quantization", "budgets", "page_protection", "dense_LM", "refinement",
            "gates", "decoding", "preregistration", "gpu")
    out = {k: config[k] for k in keep if k in config}
    env = config.get("environment", {})
    out["environment"] = {k: env[k] for k in ("torch", "transformers", "cuda", "cpu_threads") if k in env}
    data = work / "data"
    exp06 = ROOT07 / "EXP-06_bg_equal_byte_verdict" / "out"
    out["input_paths"] = dict(
        exp06_luts=str(exp06 / "luts.json"), exp06_metrics=str(exp06 / "metrics.json"),
        exp02_config=str(prior.EXP02 / "config.yaml"), frozen_pg19_books=str(prior.SOURCE / "books"),
        additional_pg19_books=str(data / "pg19"), gsm8k_train=str(data / "gsm8k-train.jsonl"),
        longbench_prompts=str(data / "dataset2prompt.json"),
        longbench={t: dict(data=str(data / (t + ".jsonl")),
                           allowed_id_lists=[str(data / "splits" / "longbench" / t / (p + ".txt"))
                                             for p in ("D_cal", "D_sel")]) for t in DS_LB})
    llama_4k = config.get("task_A_4k_coordinates", {}).get("llama", {})
    out["pg19_4k_samples"] = {}
    for split, samples in config["historical_pg19_dev"].items():
        records = []
        for row in samples:
            record = dict(id=row["id"], qwen_start_token=row["start_token"])
            offset = llama_4k.get(split, {}).get(row["id"], {}).get("source_character")
            if offset is not None:
                record["llama_start_character"] = offset
            records.append(record)
        out["pg19_4k_samples"][split] = records

    both = config["module2"]
    m2 = both["qwen"]
    out["module2"] = {k: m2[k] for k in ("query", "sample_order", "new_passage_start", "length_eligibility",
                                          "new_assignments", "clean_em", "exact_match", "page_placement",
                                          "generation_stop")}
    out["module2"]["samples"] = {}
    for task, qrows in m2["samples"].items():
        lrows = {r["id"]: r for r in both["llama"]["samples"][task]}
        first = qrows[0]
        setup = dict(prefix_tokens=first["prefix_length"])
        setup["source_tokens_from_start"] = {
            arch: both[arch]["samples"][task][0]["source_tokens_taken_from_start"] for arch in ARCH07}
        if "needle_pages" in first:
            setup["needle_pages"] = first["needle_pages"]
        else:
            setup["suffix_tokens"] = first["suffix_length"]
        records = []
        for q in qrows:
            record = dict(id=q["id"], source_qwen_start_token=q["source_qwen_start_token"],
                          source_character_start=q["source_character_start"])
            if "target_page" in q:
                page = q["target_page"]
                pos = q["needle_pages"].index(page)
                record.update(target_page=page, target_token_spans={
                    "qwen": q["needle_token_spans"][pos], "llama": lrows[q["id"]]["needle_token_spans"][pos]})
            records.append(record)
        setup["rows"] = records
        setup["policies"] = {a: list(metrics[METRIC_KEYS07[1]][a][task]) for a in ARCH07}
        out["module2"]["samples"][task] = setup

    ds = config["downstream"]
    out["downstream"] = {k: ds[k] for k in (
        "gsm8k_demonstrations", "gsm8k_instruction", "gsm8k_template", "gsm8k_train_revision",
        "longbench_data_revision", "longbench_evaluator_revision", "longbench_eligibility", "sampling",
        "truncation", "first_decode", "gsm8k_stream_window_origin", "decode_stops", "fuzzywuzzy_version",
        "fuzzywuzzy_matcher")}
    out["downstream"]["tasks"] = {}
    for task, selection in ds["tasks"].items():
        policies = list(metrics[METRIC_KEYS07[2]]["qwen"][task]["policies"])
        setup = dict(policies=policies)
        if task == "gsm8k":
            setup.update(train_indices=selection["selected_indices"], truncation="none")
        else:
            lrows = {r["id"]: r for r in selection["by_model"]["llama"]}
            setup["rows"] = [dict(id=q["id"], retained_token_ranges={
                "qwen": q["retained_ranges"], "llama": lrows[q["id"]]["retained_ranges"]})
                for q in selection["by_model"]["qwen"]]
        out["downstream"]["tasks"][task] = setup
    return out


def archive07(work, config, metrics, tables, events):
    out = work / "out"
    for name, doc in (("config.yaml",compact_config07(config, work, metrics)),("metrics.json",metrics),("luts.json",tables)):
        e05.write(out / name, doc)
    (out / "diag.log").write_bytes(events.read_bytes())


@torch.inference_mode()
def execute07(args):
    work = args.work.resolve()
    private = work / "private"
    private.mkdir(parents=True, exist_ok=True)
    lut, old, cfg, specs = inputs07()
    config = config07(work, cfg)
    data = read_prep07(work, cfg, specs)
    config.update(module2=data["module2"], downstream=data["downstream"])
    if args.stage == "prepare":
        print("CPU input preparation complete", flush=True)
        return 0
    events = private / "diag.jsonl"
    def log(event, **fields):
        entry = json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False)
        with events.open("a", encoding="utf-8") as stream:
            stream.write(entry + "\n")
        if event in {"niah_gate","self_check","module_finish","module_start"}:
            print(event, fields.get("arch", ""), fields.get("module", fields.get("length", "")), flush=True)

    start = time.monotonic()
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == config["gpu"]
    config["environment"] = dict(torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), total_bytes=torch.cuda.get_device_properties(0).total_memory,
        slurm_job=os.environ.get("SLURM_JOB_ID"), node=os.environ.get("SLURMD_NODENAME"),
        visible_device=os.environ.get("CUDA_VISIBLE_DEVICES"), cpu_threads=torch.get_num_threads())
    random.seed(42)
    torch.manual_seed(42)
    metrics = {k:{} for k in METRIC_KEYS07}
    tables = {"models":{}}
    def new_run(a):
        run = e05.Run(SimpleNamespace(work=private, arch=a, task="A"))
        assert run.model.config._attn_implementation == "sdpa" and all(not p.requires_grad for p in run.model.parameters())
        inp = frozen.read(private / f"inputs-{a}.json")
        run.prepared_sets07 = inp["sets"]
        return run, inp["downstream"]

    # Completed module shards allow a scheduler interruption to resume independently.
    for a in ARCH07:
        run, samples = new_run(a)
        m1, m2, m3 = METRIC_KEYS07
        for m in METRIC_KEYS07:
            shard = private / f"{a}-{m}.json"
            if shard.is_file():
                payload = frozen.read(shard)
            else:
                log("module_start", arch=a, module=m)
                torch.cuda.reset_peak_memory_stats()
                began = time.monotonic()
                if m == m1:
                    result, table, diag = run_module_1(run, lut, old)
                    coordinates = diag.pop("task_A_4k_coordinates")
                    payload = dict(result=result, table=table, coordinates=coordinates)
                    log("solver_diagnostics", arch=a, **diag)
                elif m == m2:
                    result, _ = module2(run, states, work / "data/pg19", log)
                    payload = dict(result=result)
                else:
                    result = run_downstream(a, run.model, run.tok, samples, states, log, run.folder / "downstream")
                    payload = dict(result=result)
                log("module_finish", arch=a, module=m, **frozen.runtime(began))
                e05.write(shard, payload)
            metrics[m][a] = payload["result"]
            if m == m1:
                tables["models"][a] = payload["table"]
                states = policies07(a, payload["table"], lut)
                config.setdefault("task_A_4k_coordinates", {})[a] = payload["coordinates"]
        del run, samples
        gc.collect()
        torch.cuda.empty_cache()
    metrics["verdict_summary"] = verdict07(*(metrics[k] for k in METRIC_KEYS07))
    log("self_check", passed=True, split_precision_finiteness_and_protected_pages=True,
        cached_replay_abs_error_lt_1e_6=True, lut_bytes_and_calibration_monotonicity=True,
        controllable_page_coverage=True, elapsed_seconds=time.monotonic()-start)
    archive07(work, config, metrics, tables, events)
    return 0


if __name__ == "__main__":
    parser07 = argparse.ArgumentParser(description=__doc__)
    parser07.add_argument("--work", type=Path, default=ROOT07 / NAME07)
    parser07.add_argument("--stage", choices=("prepare","all"), required=True)
    options07 = parser07.parse_args()
    try:
        code07 = execute07(options07)
    except Exception as exc:
        error_dir = options07.work / "private"
        error_dir.mkdir(parents=True, exist_ok=True)
        with (error_dir / "diag.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(dict(event="self_check", passed=False, stage=options07.stage,
                                         error_type=type(exc).__name__, detail=str(exc))) + "\n")
        raise
    raise SystemExit(code07)
