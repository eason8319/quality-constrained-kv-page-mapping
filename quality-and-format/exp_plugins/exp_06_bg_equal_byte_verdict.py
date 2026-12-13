"""EXP-06. Exact calibration forwards for top-down and byte-budgeted head trades."""
import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time

import torch

# Archived cluster plugins are siblings of each experiment's working directory.
WORKSPACE = Path.home() / "workspace"
for directory in ("EXP-02_clean_gate0", "EXP-03_head_diag_and_topdown_bg",
                  "EXP-04_uniform_bg_and_solver_diag", "EXP-05_forward_head_bg_frontier"):
    sys.path.append(str(WORKSPACE / directory))

import exp_02_clean_gate0 as frozen
import exp_04_uniform_bg_and_solver_diag as prior
import exp_05_forward_head_bg_frontier as e05

NAME = "EXP-06_bg_equal_byte_verdict"
CAL, VAL, UNITS = e05.CAL, e05.VAL, e05.UNITS
BUDGETS = (2.375, 2.625, 3.000, 3.250, 3.625)
TRACKS = {"TD_b": (0, 3), "TD_joint": (0, 1, 2, 3)}
key = e05.key
write = e05.write
read = frozen.read


def clean_anchor(run):
    tag = "round0"
    original_sample = run.sample

    def with_geometry(meta):
        sample, fp = original_sample(meta)
        write(run.folder / "geometry" / Path(meta["id"]).with_suffix(".json").name,
              dict(id=meta["id"], eta=sample_eta(fp), offset=sample["source_character"]))
        return sample, fp

    run.sample = with_geometry
    try:
        pairs = [(slot, code) for slot in range(run.n) for code in (0, 1, 2)]
        result = run.scan(tag, [3] * run.n, pairs, audit=True)
    finally:
        run.sample = original_sample
    assert result["tested_pairs"] == 3 * run.n and result["cache_max_abs_error"] < 1e-6


def frozen_inputs():
    paths = {f: WORKSPACE / e05.NAME / "out" / f for f in ("metrics.json", "luts.json")}
    hashes = {"metrics.json": "4fa7382ca020f2e5967d2eba6c95974d7808be101b742f87d808bf5a44bdbde0",
              "luts.json": "878ec68b630899ca5c2caec30d389051e9d669b9487b1e94963d49af42c45e68"}
    assert all(prior.digest(path) == hashes[f] for f, path in paths.items())
    return paths, hashes


def sample_eta(fp):
    """Reduce one fresh BF16 prefill. Output follows flattened layer/KV/head order."""
    layers, kv_count, heads, pages, tokens, channels = fp.shape
    assert fp.dtype == torch.bfloat16 and (kv_count, pages, tokens, channels) == (2, 30, 128, 128)
    means = torch.empty((2, layers, 2, heads), dtype=torch.float64, device=fp.device)
    for layer in range(layers):
        for kv in (0, 1):
            pool = fp[layer, kv, :, 1:29]
            if kv == 0:
                pool = pool.transpose(-1, -2)
            pool = pool.float()
            parent_range = (pool.amax(-1) - pool.amin(-1)).clamp_min(1e-8).unsqueeze(-1)
            for i, group in enumerate((64, 32)):
                children = pool.unflatten(-1, (128 // group, group))
                child_range = children.amax(-1) - children.amin(-1)
                means[i, layer, kv] = (child_range / parent_range).mean((1, 2, 3), dtype=torch.float64)
    assert torch.isfinite(means).all() and (means >= 0).all() and (means <= 1).all()
    return means.reshape(2, -1).tolist()


def _geo_midranks(values):
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        for index in order[start:end]:
            ranks[index] = (start + end - 1) / 2
        start = end
    return ranks


def _geo_spearman(left, right):
    pairs = [(x, y) for x, y in zip(left, right) if x is not None and y is not None]
    rho = None
    if len(pairs) >= 2:
        x, y = map(_geo_midranks, zip(*pairs))
        if min(x) != max(x) and min(y) != max(y):
            rho = statistics.correlation(x, y)
    return dict(n=len(pairs), rho=rho)


def geometry_summary(arch, eta_samples, round0, head_bg):
    layers, _, heads = prior.SHAPES[arch]
    n = layers * 2 * heads
    assert len(eta_samples) == 16 and all(len(sample) == 2 and
               all(len(channel) == n for channel in sample) for sample in eta_samples)
    columns = {f"eta_{g}": list(map(statistics.fmean, zip(*(s[index] for s in eta_samples))))
               for index, g in enumerate((64, 32))}
    assert len(round0["pairs"]) == len(round0["gains"]) == 3 * n
    losses = {tuple(pair): -gain for pair, gain in zip(round0["pairs"], round0["gains"])}
    for target, g in enumerate((128, 64, 32)):
        columns[f"delta_L_4_to_2g{g}"] = [losses[slot, target] for slot in range(n)]
    base = columns["delta_L_4_to_2g128"]
    for g in (64, 32):
        columns[f"r_{g}"] = [loss / ref if ref > 1e-7 else None
                              for loss, ref in zip(columns[f"delta_L_4_to_2g{g}"], base)]
    assert all(v is None or math.isfinite(v) for col in columns.values() for v in col)
    correlation = {}
    for kv, name in enumerate(("K", "V")):
        idx = [slot for slot in range(n) if slot // heads % 2 == kv]
        correlation[name] = {}
        for a, b in (("eta_64", "r_64"), ("eta_32", "r_32"), ("delta_L_4_to_2g128", "eta_64")):
            correlation[name][a + "__" + b] = _geo_spearman([columns[a][s] for s in idx],
                                                           [columns[b][s] for s in idx])

    roles = {"kept_4g128": {3}, "shrunk_g_2g64_or_2g32": {1, 2}, "kept_2g128": {0}}
    depth_names = ("shallow", "middle", "deep")
    depth_of_layer = [depth_names[3 * layer // layers] for layer in range(layers)]
    by_budget = {}
    for budget in ("2.375", "2.625", "3.250"):
        state = head_bg[budget]
        assert len(state) == n and set(state) <= {0, 1, 2, 3}
        by_role = {}
        for name, codes in roles.items():
            idx = [slot for slot, code in enumerate(state) if code in codes]
            row = {"count": len(idx)}
            for field in ("eta_64", "eta_32", "delta_L_4_to_2g128", "r_64"):
                values = [columns[field][s] for s in idx if columns[field][s] is not None]
                row[field] = dict(n=len(values), mean=statistics.fmean(values) if values else None,
                                  median=statistics.median(values) if values else None)
            if name != "kept_2g128":
                counts = {depth: {"K": 0, "V": 0} for depth in depth_names}
                for slot in idx:
                    depth = depth_of_layer[slot // (2 * heads)]
                    counts[depth][("K", "V")[slot // heads % 2]] += 1
                row["layer_band_by_KV"] = counts
            by_role[name] = row
        by_budget[budget] = by_role
    return dict(slot_profile=columns, spearman_by_KV=correlation, role_summary=by_budget,
                layer_bands_zero_based={k: [i for i, band in enumerate(depth_of_layer) if band == k]
                                        for k in depth_names})


@torch.inference_mode()
def module4_qwen(run, task_a_luts):
    assert run.arch == "qwen"
    tracks = ("Best_b", "Head_b+g", "TD_joint")
    budgets = ("2.375", "2.625", "3.000", "3.250")
    states = {(track, b): tuple(task_a_luts[track][b]) for track in tracks for b in budgets}
    rows = {state: [] for state in states.values()}
    for meta in run.cfg["samples"]["B"][VAL]:
        sample, fp = e05.prepare(run.model, run.tok, run.source_tok, run.arch, "B", meta, run.specs)
        variants = e05.bank(fp)
        del fp
        for state in rows:
            kv = e05.mixed(variants, state, run.arch)
            rows[state].append(e05.measure(run.model, run.tok, sample, kv))
            del kv
        del sample, variants
    ids = run.cfg["splits"]["B"][VAL]
    by_state = {}
    for state, values in rows.items():
        metrics = prior.summarize(values, "B", ids)
        by_state[state] = {k: metrics[k] for k in ("Ordered_EM", "Needle_Recall", "KLD")}
    return {track: {b: by_state[states[track, b]] for b in budgets} for track in tracks}


TWO_KEY_QUERY = ("\nRetrieve the 7-digit secret codes for {k1} and {k2} in that exact order. "
                 "Output ONLY the two 7-digit numbers separated by a single space on one line.")


def _llama_two_key_sample(run, meta):
    prefix, _, _, four, _, _ = prior.make_sample_ids(run.tok, run.source_tok, "llama", "B", meta, run.specs)
    spec = run.specs[meta["id"]]
    assert len(four) == len(spec["targets"]) == 4 and four == spec["expected"]
    expected = four[:2]
    text = TWO_KEY_QUERY.format(k1=spec["targets"][0], k2=spec["targets"][1])
    query = run.tok.encode(text + prior.template_parts(run.tok)[1], add_special_tokens=False)
    labels = run.tok.encode(" ".join(expected), add_special_tokens=False)
    assert len(prefix) == 3840 and len(prefix) + len(query) + max(32, len(labels)) <= 4096
    def tokens(seq):
        return torch.tensor([seq], device=run.model.device, dtype=torch.long)

    out = run.model.model(input_ids=tokens(prefix), use_cache=True)
    e05.check_cache(out.past_key_values)
    fp = torch.stack([torch.stack((l.keys[0], l.values[0])) for l in out.past_key_values.layers])
    fp = fp.reshape(*prior.SHAPES["llama"], 30, 128, 128)
    del out
    sample = dict(id=meta["id"], query_len=len(query), query=tokens(query), teacher=tokens(query + labels[:-1]),
                  labels=tokens(labels)[0], expected=expected)
    sample["ref"] = e05.full(run.model, sample, fp)
    assert sample["ref"].shape[0] == len(labels) and sample["ref"].isfinite().all()
    sample["prob"] = sample["ref"].exp()
    return sample, fp


def _llama_two_key_decode(run, sample, fp):
    cache, ids, answer = e05.cache(fp), sample["query"], []
    for _ in range(32):
        hidden = run.model.model(input_ids=ids, past_key_values=cache, use_cache=True).last_hidden_state[:, -1:]
        logits = run.model.lm_head(hidden)
        assert logits.isfinite().all()
        ids = logits.argmax(-1)
        token = ids.item()
        if token in frozen.EOS:
            break
        answer.append(token)
        if "\n" in run.tok.decode(answer, skip_special_tokens=True):
            break
    e05.check_cache(cache)
    line = run.tok.decode(answer, skip_special_tokens=True).partition("\n")[0]
    expected = sample["expected"]
    grade = frozen.grade(line, expected)
    recall = sum(value in grade["extracted"] for value in expected) / len(expected)
    return dict(Ordered_EM=grade["Ordered_EM"], Needle_Recall=recall, first_line=line)


@torch.inference_mode()
def module4_llama(run):
    assert run.arch == "llama"
    rows = {"BF16": [], "2g128": []}
    for meta in run.cfg["samples"]["B"][VAL]:
        sample, fp = _llama_two_key_sample(run, meta)
        for label in rows:
            if label == "BF16":
                kv, logp = fp, sample["ref"]
            else:
                kv = prior.variant(fp, ((2, 128), (2, 128)))
                logp = e05.full(run.model, sample, kv)
            kl = e05.divergence(logp, sample)
            assert math.isfinite(kl) and (label != "BF16" or kl == 0)
            rows[label].append(dict(id=meta["id"], KLD=kl, **_llama_two_key_decode(run, sample, kv)))
            del kv, logp
        del sample, fp
    metrics = {}
    for label, values in rows.items():
        agg = prior.summarize(values, "B", run.cfg["splits"]["B"][VAL])
        metrics[label] = {k: agg[k] for k in ("Ordered_EM", "Needle_Recall", "KLD")}
    metrics["passed"] = metrics["BF16"]["Ordered_EM"] >= .9375 and metrics["2g128"]["Ordered_EM"] <= .625
    failures = {row["id"]: row["first_line"] for row in rows["BF16"] if not row["Ordered_EM"]}
    return metrics, failures


def td_pairs(state, allowed):
    return [(slot, target) for slot, current in enumerate(state)
            for target in allowed if target < current]


def swap_pairs(state):
    return [(slot, target) for slot, current in enumerate(state)
            for target in ((0, 1, 2) if current == 3 else (1, 2))
            if current == 3 or target > current]


def _scan_gains(anchor, scan, pairs):
    import math

    if "state" in scan:
        assert scan["state"] == anchor
    gains = {tuple(pair): gain for pair, gain in zip(scan["pairs"], scan["gains"], strict=True)}
    assert len(gains) == len(scan["pairs"])
    assert all(pair in gains and math.isfinite(gains[pair]) for pair in pairs)
    return gains


def _loss_hull(points):
    """Lower convex envelope of (increasing saved units, signed loss, state)."""
    hull = []
    for point in points:
        while len(hull) >= 2:
            x0, y0, _ = hull[-2]
            x1, y1, _ = hull[-1]
            x2, y2, _ = point
            if (y1 - y0) * (x2 - x1) < (y2 - y1) * (x1 - x0):
                break
            hull.pop()
        hull.append(point)
    return hull


def _exp06_cost(state):
    return sum(UNITS[code] for code in state)


def _exp06_cap(budget, state):
    return int((budget - 2.25) * 4 * len(state))


def td_step(anchor, allowed, budget, scan):
    state = list(anchor)
    needed = td_pairs(state, allowed)
    gains = _scan_gains(state, scan, needed)
    segments = []
    for slot, start in enumerate(anchor):
        points = [(0, 0.0, start)]
        for target in sorted((c for c in allowed if c < start), reverse=True):
            points.append((UNITS[start] - UNITS[target], -gains[slot, target], target))
        hull = _loss_hull(points)
        for (x0, y0, source), (x1, y1, target) in zip(hull, hull[1:]):
            segments.append(((y1 - y0) / (x1 - x0), slot, source, target, x1 - x0))
    segments.sort()

    remaining = _exp06_cost(state) - _exp06_cap(budget, state)
    max_gap = 0.005 * 4 * len(state)
    while remaining > 0:
        exact_side = None
        undershoot = None
        for segment in segments:
            _, slot, source, target, saved = segment
            if state[slot] != source:
                continue
            if saved <= remaining:
                exact_side = segment
                break
            if undershoot is None and saved <= remaining + max_gap:
                undershoot = segment
        move = exact_side or undershoot
        if move is None:
            # An intermediate state pruned from a convex hull can fit the final gap.
            direct = []
            for slot, current in enumerate(state):
                current_loss = 0.0 if current == anchor[slot] else -gains[slot, current]
                for target in allowed:
                    if target >= current:
                        continue
                    saved = UNITS[current] - UNITS[target]
                    if remaining <= saved <= remaining + max_gap:
                        delta = -gains[slot, target] - current_loss
                        direct.append((delta / saved, slot, current, target, saved))
            if not direct:
                raise ValueError(f"no permitted downgrade at budget {budget}, remaining {remaining}")
            move = min(direct)
        _, slot, _, target, saved = move
        state[slot] = target
        remaining -= saved
    assert 0 <= -remaining <= max_gap
    return state


def _upgrade_segments(anchor, gains):
    # A lower hull over negative gains is the upper concave gain envelope.
    ordered = []
    for slot, start in enumerate(anchor):
        points = [(0, 0.0, start)]
        for target in (1, 2):
            if target <= start:
                continue
            gain = gains[slot, target]
            if gain > -points[-1][1]:
                points.append((UNITS[target] - UNITS[start], -gain, target))
        hull = _loss_hull(points)
        for (x0, y0, source), (x1, y1, target) in zip(hull, hull[1:]):
            gain = y0 - y1
            ordered.append((-gain / (x1 - x0), slot, source, target, gain, x1 - x0))
    return sorted(ordered)


def swap_search(best_state, budget, best_cal_kld, scan_fn, verify_fn):
    """scan_fn(round, state, pairs); verify_fn(round, check, full_candidate)."""
    import math

    state = list(best_state)
    cap = _exp06_cap(budget, state)
    max_gap = 0.005 * 4 * len(state)
    cost_now = _exp06_cost(state)
    assert 0 <= cap - cost_now <= max_gap and math.isfinite(best_cal_kld)
    cal_now = best_cal_kld
    rounds = []
    for round_id in (1, 2):
        cal_start = cal_now
        anchor = state.copy()
        pairs = swap_pairs(anchor)
        scan = scan_fn(round_id, anchor, pairs)
        gains = _scan_gains(anchor, scan, pairs)
        receivers = _upgrade_segments(anchor, gains)
        donors = []
        for slot, target in pairs:
            if anchor[slot] == 3:
                freed = UNITS[3] - UNITS[target]
                loss = -gains[slot, target]
                donors.append((loss / freed, slot, target, loss, freed))

        locked = set()
        deals = []
        checks = 0
        for _, donor, low, loss, freed in sorted(donors):
            if donor in locked:
                continue
            available = freed + cap - cost_now
            candidate = state.copy()
            candidate[donor] = low
            upgraded = {}
            benefit = 0.0
            for _, slot, source, high, gain, units in receivers:
                if slot == donor or slot in locked or candidate[slot] != source or units > available:
                    continue
                candidate[slot] = high
                upgraded[slot] = high
                benefit += gain
                available -= units
                if not available:
                    break
            if not upgraded or available > max_gap or benefit <= loss:
                continue
            new_cost = _exp06_cost(candidate)
            assert 0 <= cap - new_cost == available <= max_gap
            checks += 1
            cal_new = verify_fn(round_id, checks, candidate)
            assert math.isfinite(cal_new)
            if cal_new < cal_now:
                deals.append(dict(verification=checks, donor=[donor, 3, low],
                                  recipients=[[s, state[s], t] for s, t in upgraded.items()],
                                  released_units=freed, predicted_donor_loss=loss,
                                  predicted_recipient_gain=benefit, cost_units_before=cost_now,
                                  cost_units_after=new_cost, cal_kld_before=cal_now, cal_kld_after=cal_new))
                state, cal_now, cost_now = candidate, cal_new, new_cost
                locked.add(donor)
                locked.update(upgraded)
            if len(deals) == 16 or checks == 32:
                break
        rounds.append(dict(round=round_id, tested_pairs=len(pairs), accepted_trades=len(deals),
                           joint_verifications=checks, cal_kld_before=cal_start,
                           cal_kld_after=cal_now, deals=deals))
        if round_id == 1 and not (deals and cal_now < best_cal_kld * 0.95):
            break
    assert cal_now <= best_cal_kld and 0 <= cap - _exp06_cost(state) <= max_gap
    return state, cal_now, rounds


class ForwardRun(e05.Run):
    """Task A works on the two locked Dev splits. CPU banks live only within a job."""

    def __init__(self, args):
        super().__init__(args)
        self.keep_cal_bank = False
        self._cal_bank = {}

    @staticmethod
    def _sample_to(sample, device):
        return {k: v.to(device) if torch.is_tensor(v) else v for k, v in sample.items()}

    def _inputs(self, meta, part):
        keep = part == CAL and self.keep_cal_bank
        if keep and meta["id"] in self._cal_bank:
            sample, bank = self._cal_bank[meta["id"]]
            return self._sample_to(sample, "cuda"), bank
        sample, fp = self.sample(meta)
        assert sample["id"] == meta["id"] and sample["expected"] is None
        assert sample["labels"].numel() == 256 and tuple(sample["teacher"].shape) == (1, 255)
        bank = e05.bank(fp)
        if keep:
            bank = [v.cpu() for v in bank]
            self._cal_bank[meta["id"]] = self._sample_to(sample, "cpu"), bank
        return sample, bank

    @torch.inference_mode()
    def evaluate(self, label, part, states):
        if self.task != "A":
            return super().evaluate(label, part, states)
        assert part in (CAL, VAL) and states
        states = {k: list(v) for k, v in states.items()}
        assert all(len(v) == self.n and set(v) <= {0, 1, 2, 3} for v in states.values())
        path = self.folder / (label + ".json")
        if path.exists():
            result = frozen.read(path)
            assert result["states"] == states and result["split"] == part
            return result
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        rows = {k: [] for k in states}
        offsets = {}
        for meta in self.cfg["samples"][self.task][part]:
            s, variants = self._inputs(meta, part)
            if s["source_character"] is not None:
                offsets[s["id"]] = s["source_character"]
            seen = {}
            for name, state in states.items():
                fingerprint = tuple(state)
                if fingerprint not in seen:
                    # CPU-resident banks transfer just the selected state to GPU.
                    x = e05.mixed(variants, state, self.arch).to("cuda")
                    seen[fingerprint] = e05.measure(self.model, self.tok, s, x)
                    del x
                rows[name].append(seen[fingerprint])
            del s, variants
        ids = self.cfg["splits"][self.task][part]
        metrics = {k: dict(**prior.summarize(r, self.task, ids), **e05.describe(states[k], self.arch))
                   for k, r in rows.items()}
        result = dict(states=states, metrics=metrics, rows=rows, split=part, offsets=offsets,
                      runtime=frozen.runtime(start), env=frozen.environment(),
                      template=prior.template_parts(self.tok))
        e05.write(path, result)
        return result


def top_down(run, track):
    state = [3] * run.n
    states, stages = {}, {}
    allowed = TRACKS[track]
    anchor_bpe = 4.250
    for index, budget in enumerate(reversed(BUDGETS)):
        pairs = td_pairs(state, allowed)
        scan = (read(run.folder / "round0.json") if index == 0 else
                run.scan(f"{track}-anchor-{key(anchor_bpe)}", state, pairs))
        chosen = td_step(state, allowed, budget, scan)
        assert all(y <= x for x, y in zip(state, chosen)) and set(chosen) <= set(allowed)
        assert 0 <= e05.capacity(budget, run.n) - e05.cost(chosen) <= 0.005 * 4 * run.n
        stages[key(budget)] = dict(anchor_bpe=anchor_bpe, actual_anchor_bpe=e05.describe(state, run.arch)["actual_bpe"],
                                   cal_kld_at_anchor=scan["cal_kld"], target_bpe=budget,
                                   actual_bpe=e05.describe(chosen, run.arch)["actual_bpe"],
                                   selected_cost_units=e05.cost(chosen), single_moves=len(pairs),
                                   shared_round0=(index == 0))
        states[key(budget)] = state = chosen
        anchor_bpe = budget
    write(run.folder / (track + ".json"), dict(states=states, stages=stages))


def describe_relative(base, other):
    return {metric: {stat: (base[metric][stat] - other[metric][stat]) / base[metric][stat]
                     for stat in ("mean", "median")}
            for metric in ("KLD", "PPL")}


def paired_validation(best_state, other_state, before, after, first, last):
    assert len(before) == len(after) == 16
    assert [r["id"] for r in before] == [r["id"] for r in after]
    base = [r["KLD"] for r in before]
    trial = [r["KLD"] for r in after]
    loo = [1 - math.fsum(trial[:i] + trial[i+1:]) / math.fsum(base[:i] + base[i+1:]) for i in range(16)]
    relative = describe_relative(first, last)["KLD"]
    return dict(mean_reduction_fraction=relative["mean"], median_reduction_fraction=relative["median"],
                improved_sample_count=sum(a > b for a, b in zip(base, trial)),
                min_leave_one_out_mean_reduction_fraction=min(loo),
                equal_bytes=e05.cost(best_state) == e05.cost(other_state),
                controlled_bytes_Best_b=28 * sum(4608 + 512 * UNITS[c] for c in best_state),
                controlled_bytes_Head_bg=28 * sum(4608 + 512 * UNITS[c] for c in other_state))


def point(run, budget):
    b = key(budget)
    run.keep_cal_bank = True
    paths, _ = frozen_inputs()
    module = "module_1_qwen" if run.arch == "qwen" else "module_4_llama"
    archived = read(paths["metrics.json"])[module]["A"]
    tables = read(paths["luts.json"])[module]["A"]
    states = {track: read(run.folder / (track + ".json"))["states"][b] for track in TRACKS}
    eligible = run.arch == "qwen" or budget <= 2.625
    for track, old in (("BU_joint", "Head_joint"), ("BU_b", "Head_b")):
        state = tables[old][b]
        assert all(archived[old][b][k] == v for k, v in e05.describe(state, run.arch).items())
        if track == "BU_b" and not eligible:
            assert archived[old][b]["actual_bpe"] < budget - 0.005
            continue
        assert 0 <= budget - archived[old][b]["actual_bpe"] <= 0.005
        states[track] = state
    initial = run.evaluate("initial-cal-" + b, CAL, states)
    cal = initial["metrics"]
    td_loss = cal["TD_b"]["KLD"]["mean"]
    bu_loss = cal["BU_b"]["KLD"]["mean"] if eligible else None
    source = "BU_b" if eligible and bu_loss < td_loss else "TD_b"
    best = states[source]
    best_loss = cal[source]["KLD"]["mean"]
    selection = dict(source=source, TD_b_cal_kld=td_loss, BU_b_cal_kld=bu_loss,
                     BU_b_eligible=eligible, BU_b_actual_bpe=archived["Head_b"][b]["actual_bpe"])

    def scan(round_number, anchor, pairs):
        data = run.scan(f"swap-{b}-r{round_number}-scan", anchor, pairs)
        return data

    def verify(round_number, index, candidate):
        check = run.evaluate(f"swap-{b}-r{round_number}-verify{index:02}", CAL, {"candidate": candidate})
        return check["metrics"]["candidate"]["KLD"]["mean"]

    final, final_loss, rounds = swap_search(best, budget, best_loss, scan, verify)
    kept = {t: states[t] for t in TRACKS}
    kept.update({"Best_b": best, "Head_b+g": final})
    cal_after = (cal[source] if final == best else
                 run.evaluate("final-cal-" + b, CAL, {"Head_b+g": final})["metrics"]["Head_b+g"])
    assert final_loss == cal_after["KLD"]["mean"] <= best_loss
    val = run.evaluate("final-val-" + b, VAL, kept)
    metrics = val["metrics"]
    m1 = {t: {CAL: cal[t], VAL: metrics[t]} for t in TRACKS}
    m1["Best_b"] = {CAL: cal[source], VAL: metrics["Best_b"]}
    for track, old in (("BU_b", "Head_b"), ("BU_joint", "Head_joint")):
        m1[track] = {CAL: cal.get(track), VAL: archived[old][b], "eligible": track in cal}
    if source == "BU_b":
        for metric in ("KLD", "PPL"):
            assert all(math.isclose(x, metrics["Best_b"][metric][k], rel_tol=2e-5, abs_tol=1e-6)
                       for k, x in archived["Head_b"][b][metric].items())
    base = m1["Best_b"]
    after = {CAL: cal_after, VAL: metrics["Head_b+g"]}
    m1["TD_joint"]["relative_reduction_vs_Best_b"] = {
        split: describe_relative(base[split], m1["TD_joint"][split]) for split in (CAL, VAL)}
    paired = paired_validation(best, final, val["rows"]["Best_b"], val["rows"]["Head_b+g"],
                               base[VAL], after[VAL])
    m2 = dict(before=base, after=after, round_count=len(rounds),
              accepted_trades=sum(r["accepted_trades"] for r in rounds),
              joint_verifications=sum(r["joint_verifications"] for r in rounds),
              rounds=[{k:v for k,v in r.items() if k != "deals"} for r in rounds],
              relative_reduction_vs_Best_b={split: describe_relative(base[split], after[split]) for split in (CAL, VAL)},
              paired_val=paired)
    write(run.folder / f"point-{b}.json", dict(budget=budget, states=kept, module1=m1, module2=m2,
          paired=paired, selection=selection, rounds=rounds, environment=val["env"],
          offsets={CAL: initial["offsets"], VAL: val["offsets"]}))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", type=Path, default=WORKSPACE / NAME)
    parser.add_argument("--arch", choices=("qwen", "llama"))
    parser.add_argument("--stage", choices=("root", "gate", "td", "point", "transfer", "merge"), required=True)
    parser.add_argument("--track", choices=tuple(TRACKS))
    parser.add_argument("--budget", type=float, choices=BUDGETS)
    args = parser.parse_args()
    args.task = "A"
    frozen_inputs()
    if args.stage == "merge":
        return merge(args.work)
    assert args.arch
    run = ForwardRun(args)
    if args.stage == "root":
        clean_anchor(run)
    elif args.stage == "td":
        top_down(run, args.track)
    elif args.stage == "point":
        point(run, args.budget)
    elif args.stage == "gate":
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        metrics, failures = module4_llama(run)
        write(run.folder / "gate.json", dict(metrics=metrics, failures=failures,
              runtime=frozen.runtime(start), environment=frozen.environment()))
    else:
        assert run.arch == "qwen"
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        luts = {t: {key(b): read(run.folder / f"point-{key(b)}.json")["states"][t]
                    for b in BUDGETS[:4]} for t in ("Best_b", "Head_b+g", "TD_joint")}
        metrics = module4_qwen(run, luts)
        write(run.folder / "transfer.json", dict(metrics=metrics, runtime=frozen.runtime(start),
              environment=frozen.environment()))


def adjudicate(paired_by_arch):
    """Apply pointwise efficacy and the grid-wide collapse rule separately."""
    ticks = [key(b) for b in BUDGETS]
    arches = ("qwen", "llama")
    assert set(paired_by_arch) == set(arches)
    assert all(set(paired_by_arch[a]) == set(ticks) for a in arches)
    hits = {a: [] for a in arches}
    below_five, shared, intervals = [], [], []
    contiguous = []
    all_equal = True
    for tick in ticks:
        small_both = True
        for arch in arches:
            row = paired_by_arch[arch][tick]
            equal = row["equal_bytes"]
            mean = row["mean_reduction_fraction"]
            median = row["median_reduction_fraction"]
            loo = row["min_leave_one_out_mean_reduction_fraction"]
            assert isinstance(equal, bool) and 0 <= row["improved_sample_count"] <= 16
            assert all(value is None or math.isfinite(value) for value in (mean, median, loo))
            all_equal = all_equal and equal and None not in (mean, median, loo)
            small_both = small_both and equal and mean is not None and mean < 0.05
            if (equal and mean is not None and mean >= 0.10 and median is not None and median > 0
                    and loo is not None and loo > 0):
                hits[arch].append(tick)
        if small_both:
            below_five.append(tick)
        if all(tick in hits[a] for a in arches):
            shared.append(tick)
            contiguous.append(tick)
        else:
            if len(contiguous) >= 2:
                intervals.append(contiguous)
            contiguous = []
    if len(contiguous) >= 2:
        intervals.append(contiguous)
    majority = 2 * len(below_five) > len(ticks)
    narrow = all_equal and sum(map(len, hits.values())) == 1
    if majority or narrow:
        status = "two_state_collapse"
    elif intervals:
        status = "effective_on_observed_consecutive_budgets"
    elif shared:
        status = "effective_at_observed_budget_points"
    else:
        status = "inconclusive"
    return dict(status=status, effective_budget_points_by_model=hits, dual_model_effective_points=shared,
                observed_consecutive_effective_budgets=intervals, both_models_below_five_percent=below_five,
                majority_low_gain=majority, isolated_single_model_point=narrow,
                all_model_points_equal_byte_and_defined=all_equal)


def effective_config(work, environments, offsets):
    import hashlib

    cfg, needles, source = prior.prev.load_inputs(prior.EXP02)
    config02 = prior.EXP02 / "config.yaml"
    config04 = prior.ROOT / prior.NAME / "out/config.yaml"
    hash02, hash04 = prior.digest(config02), prior.digest(config04)
    assert hash02 == "a50a784e6c586f33164efea26f661aea76cce79a5d6e1c44e4e6bb0691fbdb85"
    assert hash04 == "28df1cc76e7bf1633bf517e3b5bd87d16f9d447293ac63b95a93c098e16dfbec"
    paths05, hashes05 = frozen_inputs()
    previous = read(config04)
    assert cfg["samples"] == previous["samples"] and previous["test_split_touched"] is False
    assert cfg["seed"] == previous["seed"] == 42 and source == prior.SOURCE
    assert previous["llama_revision"] == prior.LLAMA_REV
    assert previous["qwen_source_manifest_sha256"] == prior.digest(source / "model-manifest.json")
    for arch, p in prior.PATHS.items():
        model = previous["models"][prior.NAMES[arch]]
        assert model["weight_index_sha256"] == prior.digest(p / "model.safetensors.index.json")
        assert model["tokenizer_config_sha256"] == prior.digest(p / "tokenizer_config.json")
        assert tuple(model["shape"]) == prior.SHAPES[arch] and model["head_dim"] == 128
    book_hashes = {m["id"]: prior.digest(source / "books" / Path(m["id"]).name)
                   for task, part in (("A", CAL), ("A", VAL), ("B", VAL))
                   for m in cfg["samples"][task][part]}
    # Digest of the same 48 raw PG-19 source SHA256s in the frozen EXP-01 manifest.
    book_digest = hashlib.sha256(json.dumps(book_hashes, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert book_digest == "4ddf234bdbcfe2a5dc5ce1c1762954756ae18204085407c5614fc5f96ecde274"
    offsets = {t: dict(parts) for t, parts in offsets.items()}
    if VAL not in offsets.get("B", {}):
        offsets.setdefault("B", {})[VAL] = previous["llama_source_character_offsets"]["B"]
    for t in ("A", "B"):
        assert offsets[t][VAL] == previous["llama_source_character_offsets"][t]
    assert set(offsets["A"][CAL]) == set(cfg["splits"]["A"][CAL])
    assert all(isinstance(x, int) and x >= 0 for x in offsets["A"][CAL].values())
    splits = {t: {p: cfg["splits"][t][p] for p in (CAL, VAL)} for t in ("A", "B")}
    assert splits == previous["splits"]
    assert set(environments) == {"qwen-A", "qwen-B", "llama-A", "llama-B"}
    for part in (CAL, VAL):
        for doc in cfg["samples"]["B"][part]:
            spec = needles[doc["id"]]
            assert len(set(spec["keys"])) == len(set(spec["values"])) == 28
            assert spec["needle_pages"] == doc["needle_pages"] == [spec["keys"].index(k) + 1 for k in spec["targets"]]
            assert spec["expected"] == [spec["values"][i-1] for i in doc["needle_pages"]]
    inherited = ("seed", "weights_frozen", "attention", "test_split_touched", "models",
                 "qwen_source_manifest_sha256", "llama_revision", "context_max", "prefix", "page_tokens",
                 "protected", "controllable_pages", "controllable_tokens", "samples", "native_template_parts")
    config = {k: previous[k] for k in inherited}
    state_bytes = (4608, 5120, 6144, 8704)
    formats = []
    for code, ((bits, group), size, units) in enumerate(zip(e05.STATES, state_bytes, UNITS, strict=True)):
        payload = 128**2 * bits // 8
        metadata = 128**2 // group * 4
        assert ((payload + metadata + 511) // 512) * 512 == size and (size - state_bytes[0]) == 512 * units
        formats.append(dict(code=code, bits=bits, group=group, payload_bytes=payload, metadata_bytes=metadata,
                            page_slot_bytes=size, padding_bytes=size-payload-metadata, cost_units=units))
    return dict(**config, experiment=NAME, dtype="bfloat16", reconstruction_dtype="bfloat16",
                protected_dtype="bfloat16", reference_dtype="bfloat16",
                batch_size=1, environment=environments, data_source=previous["data_source"], splits=splits,
                source_book_sha256=book_hashes, llama_source_character_offsets=offsets,
                needle_assignments=needles, needle_array_order="keys and values use pages 1..28 in order",
                inputs=dict(exp02_config_sha256=hash02, exp04_config_sha256=hash04,
                            exp05={f: dict(path=str(p), sha256=hashes05[f]) for f, p in paths05.items()},
                            plugin_sha256=prior.digest(Path(__file__))),
                artifacts=["config.yaml", "metrics.json", "luts.json", "diag.log"],
                slot_order=["layer", "K/V", "KV head"], state_encoding=[prior.fmt(c) for c in e05.STATES],
                formats=formats, quantizer=dict(K="channel-wise on 128 page tokens", V="token-wise on 128 head channels",
                    arithmetic="FP32 affine min/max, BF16 reconstruction", minimum_scale=1e-8, rounding="ties_to_even",
                    metadata_bits_per_group=32, page_slot_alignment_bytes=512, padding="zero",
                    bpe_denominator="quantizable pool elements only"),
                task_A={**previous["task_A"], "reference": "teacher-forced KL(BF16 || candidate), full vocabulary",
                        "suffix_tokens": 256, "calibration": CAL, "evaluation": VAL},
                task_B={**previous["task_B"], "calibration": None, "evaluation": VAL,
                        "Qwen_transfer": dict(budgets_bpe=BUDGETS[:4], task_A_tables=["Best_b","Head_b+g","TD_joint"]),
                        "Llama_probe": dict(query=TWO_KEY_QUERY, target_positions=[1, 2], max_new_tokens=32,
                            decoding="greedy, stop at first newline or model EOS", states=["BF16", "2g128"],
                            Needle_Recall="fraction of the two expected values among extracted digit runs",
                            min_BF16_Ordered_EM=0.9375, max_2g128_Ordered_EM=0.625)},
                allocation=dict(budgets_bpe=BUDGETS, anchors_bpe=[4.25, *reversed(BUDGETS)], tracks=TRACKS,
                    slot_state_cost_units=UNITS, cap="int((target_bpe - 2.25) * 4 * N_slots)",
                    max_unspent_bpe=0.005, actual_bpe="2.25 + sum(cost_units) / (4 * N_slots)",
                    clean_round0="one shared scan of 3 lower states per slot and model on Dev/Cal",
                    solver="signed single-slot losses, lower convex hull, ascending marginal loss per unit saved",
                    fit="prefer predecessor-matched non-overshooting moves; allow in-tolerance overshoot, then direct fallback",
                    best_b="lower true Dev/Cal mean KLD of eligible BU_b and TD_b; TD_b on ties",
                    llama_BU_b_ineligible=["3.000", "3.250", "3.625"], early_saturated_BU_ineligible=True),
                local_search=dict(donors="4g128 to codes 0,1,2 in ascending signed loss per released unit",
                    recipients="unlocked non-4-bit slots, only strictly positive gains to codes 1,2",
                    packing="decreasing concave-envelope gain/unit, allow chained transitions, spend released units and remaining slack",
                    predicted_gate="recipient gains strictly exceed donor loss and LUT is within budget tolerance",
                    acceptance="strict decrease in joint full forward mean KLD on all 16 Dev/Cal samples",
                    accepted_slots_locked="until end of round", max_accepted_per_round=16,
                    max_joint_verifications_per_round=32, second_round_if_cal_relative_reduction_exceeds=0.05, max_rounds=2),
                geometry=dict(cal_samples=16, pool_pages=[1,28], groups=[64,32], min_parent_range=1e-8,
                    residual_ratio_minimum_base_loss_exclusive=1e-7, role_budgets=[2.375,2.625,3.25],
                    depth_band="floor(3 * zero_based_layer / layers)", rank_correlation="Spearman average ranks"),
                verdict=dict(task="A", split=VAL, reference="Best_b", candidate="Head_b+g", exact_actual_bytes=True,
                    reduction="(baseline - candidate) / baseline", min_mean_reduction=0.10,
                    median_reduction_strictly_positive=True, min_leave_one_out_mean_reduction_exclusive=0.0,
                    majority_rule="at least 3 of 5 budgets have equal-byte mean reduction < 0.05 in both models",
                    narrow_rule="exactly 1 of all 10 comparable model-budget points meets the model-specific benefit criteria",
                    intervals="at least two consecutive sampled dual-model effective budgets; no interpolation",
                    status="grid-wide collapse rules coexist with any explicitly reported local effective points"),
                cache_check=dict(random_seed=42, pairs_per_model=3, samples_per_pair=16, max_abs_error_exclusive=1e-6),
                defaults=["Stable ties use flat slot, then state; select TD_b on equal calibration KLD.",
                          "Split depth by floor(3 * zero-based layer / layers); Spearman uses averaged ranks; undefined ratios or correlations are null.",
                          "A positive leave-one-out mean gain for all 16 omissions supports the non-single-sample check.",
                          "Majority and narrow-point decisions use the five locked budgets and exact realized pool bytes."])


def _check_a_row(arch, state, row, ids):
    assert all(row[k] == v for k, v in e05.describe(state, arch).items())
    assert {"mean", "median", "std", "max"} <= row["KLD"].keys()
    assert {"mean", "median"} <= row["PPL"].keys()
    assert row["KLD"]["std"] >= 0 and min(row["PPL"].values()) > 0
    assert row["max_sample_id"] in ids and row["KLD"]["max"] == row["max_kld"]


def _check_deals(rounds, best, final, budget, before, after):
    state = best.copy()
    prev_cal = before
    assert 1 <= len(rounds) <= 2
    for i, stage in enumerate(rounds, 1):
        assert stage["round"] == i and stage["accepted_trades"] == len(stage["deals"]) <= 16
        assert len(stage["deals"]) <= stage["joint_verifications"] <= 32
        locked = set()
        prev_check = 0
        assert math.isclose(stage["cal_kld_before"], prev_cal, abs_tol=1e-6)
        prev_cal = stage["cal_kld_before"]
        for deal in stage["deals"]:
            assert prev_check < deal["verification"] <= stage["joint_verifications"]
            prev_check = deal["verification"]
            assert deal["cost_units_before"] == e05.cost(state)
            assert deal["predicted_recipient_gain"] > deal["predicted_donor_loss"]
            assert deal["cal_kld_before"] == prev_cal and deal["cal_kld_after"] < prev_cal
            slot, old, low = deal["donor"]
            assert 0 <= slot < len(state) and state[slot] == old == 3 and low in (0, 1, 2)
            assert slot not in locked and deal["released_units"] == UNITS[3] - UNITS[low]
            locked.add(slot)
            state[slot] = low
            assert deal["recipients"]
            for slot, old, high in deal["recipients"]:
                assert 0 <= slot < len(state) and slot not in locked and state[slot] == old < high <= 2
                locked.add(slot)
                state[slot] = high
            assert deal["cost_units_after"] == e05.cost(state)
            e05.verify_budget(state, budget)
            prev_cal = deal["cal_kld_after"]
        assert stage["cal_kld_after"] == prev_cal
    r1 = rounds[0]
    assert (len(rounds) == 2) == bool(r1["deals"] and r1["cal_kld_after"] < 0.95 * r1["cal_kld_before"])
    assert state == final and math.isclose(prev_cal, after, abs_tol=1e-6)
    assert after <= before


def merge(work):
    import tempfile

    paths, _ = frozen_inputs()
    historical_luts = read(paths["luts.json"])
    frozen_cfg, _, _ = prior.prev.load_inputs(prior.EXP02)
    previous = read(prior.ROOT / prior.NAME / "out/config.yaml")
    offsets = {"B": {VAL: previous["llama_source_character_offsets"]["B"]}}
    names = ("module_1_topdown_and_bestb", "module_2_swap_1forN", "module_3_geometry",
             "module_4_taskB_and_llama2k")
    metrics = {module: {} for module in names}
    diag = dict(topdown={}, best_b_selection={}, trades={}, runtime={})
    models, environments, paired_by_arch, cache_audits = {}, {}, {}, {}
    ticks = [key(b) for b in BUDGETS]
    tracks = ("TD_b", "TD_joint", "Best_b", "Head_b+g")

    for arch, old_module in (("qwen", "module_1_qwen"), ("llama", "module_4_llama")):
        name = prior.NAMES[arch]
        folder = work / (arch + "-A")
        n = math.prod(prior.SHAPES[arch])
        scan = read(folder / "round0.json")
        assert scan["state"] == [3] * n and scan["tested_pairs"] == 3 * n
        audited = set(map(tuple, scan["audited_pairs"]))
        assert len(audited) == 3 and audited <= set(map(tuple, scan["pairs"]))
        assert 0 <= scan["cache_max_abs_error"] < 1e-6
        cache_audits[name] = dict(pairs=scan["audited_pairs"], max_abs_error=scan["cache_max_abs_error"])
        cal_ids = frozen_cfg["splits"]["A"][CAL]
        geo_rows = [read(folder / "geometry" / (Path(doc).stem + ".json")) for doc in cal_ids]
        assert len(cal_ids) == 16 and [r["id"] for r in geo_rows] == cal_ids
        top = {track: read(folder / (track + ".json")) for track in TRACKS}
        assert all(set(doc["states"]) == set(doc["stages"]) == set(ticks) for doc in top.values())
        diag["topdown"][name] = {track: doc["stages"] for track, doc in top.items()}
        diag["best_b_selection"][name], diag["trades"][name] = {}, {}
        states = {track: {} for track in tracks}
        models[name] = states
        paired_by_arch[arch] = {}
        metrics[names[0]][name], metrics[names[1]][name] = {}, {}
        for budget, b in zip(BUDGETS, ticks):
            point = read(folder / ("point-" + b + ".json"))
            assert float(point["budget"]) == budget and set(point["states"]) == set(tracks)
            for track in tracks:
                lut = point["states"][track]
                assert len(lut) == n and all(type(c) is int for c in lut)
                assert set(lut) <= ({0, 3} if track in ("TD_b", "Best_b") else {0, 1, 2, 3})
                e05.verify_budget(lut, budget)
                states[track][b] = lut
            m1, m2, sel = point["module1"], point["module2"], point["selection"]
            for track, doc in top.items():
                assert states[track][b] == doc["states"][b]
                diag["topdown"][name][track][b]["resultant_cal_kld"] = m1[track][CAL]["KLD"]["mean"]
            old = historical_luts[old_module]["A"]
            assert sel["source"] in ("BU_b", "TD_b")
            assert sel["TD_b_cal_kld"] == m1["TD_b"][CAL]["KLD"]["mean"]
            assert sel["BU_b_actual_bpe"] == e05.describe(old["Head_b"][b], arch)["actual_bpe"]
            if sel["BU_b_eligible"]:
                assert sel["BU_b_cal_kld"] == m1["BU_b"][CAL]["KLD"]["mean"]
                expected_source = "BU_b" if sel["BU_b_cal_kld"] < sel["TD_b_cal_kld"] else "TD_b"
                assert sel["source"] == expected_source
            else:
                assert sel["source"] == "TD_b" and sel["BU_b_cal_kld"] is None and m1["BU_b"][CAL] is None
            if arch == "llama" and budget >= 3:
                assert sel["source"] == "TD_b" and not sel["BU_b_eligible"]
            best = states["Best_b"][b]
            assert best == (old["Head_b"][b] if sel["source"] == "BU_b" else states["TD_b"][b])
            for part in (CAL, VAL):
                ids = frozen_cfg["splits"]["A"][part]
                for track in ("TD_b", "TD_joint", "Best_b"):
                    _check_a_row(arch, states[track][b], m1[track][part], ids)
                for track, origin in (("BU_b", "Head_b"), ("BU_joint", "Head_joint")):
                    if m1[track][part] is not None:
                        _check_a_row(arch, old[origin][b], m1[track][part], ids)
                _check_a_row(arch, best, m2["before"][part], ids)
                _check_a_row(arch, states["Head_b+g"][b], m2["after"][part], ids)
            before = m1["Best_b"][CAL]["KLD"]["mean"]
            assert math.isclose(before, sel[sel["source"] + "_cal_kld"], abs_tol=1e-6)
            assert math.isclose(m2["before"][CAL]["KLD"]["mean"], before, abs_tol=1e-6)
            after = m2["after"][CAL]["KLD"]["mean"]
            _check_deals(point["rounds"], best, states["Head_b+g"][b], budget, before, after)
            assert after <= m2["before"][CAL]["KLD"]["mean"]
            paired = point["paired"]
            assert paired["equal_bytes"] == (e05.cost(best) == e05.cost(states["Head_b+g"][b]))
            assert 0 <= paired["improved_sample_count"] <= 16
            paired_by_arch[arch][b] = paired
            metrics[names[0]][name][b], metrics[names[1]][name][b] = m1, m2
            diag["best_b_selection"][name][b] = sel
            diag["trades"][name][b] = point["rounds"]
            env_key = arch + "-A"
            environments.setdefault(env_key, point["environment"])
            if arch == "llama":
                coords = point["offsets"]
                if "A" in offsets:
                    assert coords == offsets["A"]
                else:
                    offsets["A"] = coords
                assert coords[CAL] == {r["id"]: r["offset"] for r in geo_rows}
                assert coords[VAL] == previous["llama_source_character_offsets"]["A"]
                assert all(set(coords[p]) == set(frozen_cfg["splits"]["A"][p]) for p in (CAL, VAL))
        metrics[names[2]][name] = geometry_summary(arch, [r["eta"] for r in geo_rows], scan, states["Head_b+g"])
        task_b = read(folder / ("transfer.json" if arch == "qwen" else "gate.json"))
        bm = task_b["metrics"]
        if arch == "qwen":
            assert set(bm) == {"TD_joint", "Best_b", "Head_b+g"}
            assert all(set(table) == set(ticks[:4]) for table in bm.values())
            b_rows = [row for table in bm.values() for row in table.values()]
        else:
            assert bm["passed"] == (bm["BF16"]["Ordered_EM"] >= .9375 and bm["2g128"]["Ordered_EM"] <= .625)
            assert all(x == 0. for x in bm["BF16"]["KLD"].values())
            failed = task_b["failures"]
            assert len(failed) == 16 * (1 - bm["BF16"]["Ordered_EM"])
            assert set(failed) <= set(frozen_cfg["splits"]["B"][VAL])
            assert all(isinstance(line, str) and "\n" not in line for line in failed.values())
            diag["llama_2key_BF16_failed_first_lines"] = failed
            b_rows = [bm["BF16"], bm["2g128"]]
        assert all(0 <= row["Ordered_EM"] <= row["Needle_Recall"] <= 1 and
                   {"mean", "median"} <= row["KLD"].keys() for row in b_rows)
        metrics[names[3]][name] = bm
        environments[arch + "-B"] = task_b["environment"]
        for path in sorted(folder.glob("*.json")):
            runtime = read(path).get("runtime")
            if runtime is not None:
                assert runtime["runtime_seconds"] >= 0 and runtime["peak_vram_allocated_bytes"] > 0
                diag["runtime"][arch + "/" + path.stem] = runtime

    metrics[names[1]]["preregistered_verdict"] = adjudicate(paired_by_arch)
    config = effective_config(work, environments, offsets)
    assert config["test_split_touched"] is False and config["dtype"] == "bfloat16"
    assert config["protected_dtype"] == "bfloat16"
    diag["self_check"] = dict(status="passed", test_split_touched=False, dtype="bfloat16", all_finite=True,
                              protected_BF16=True, cache_checks=cache_audits, LUT_budgets_verified=True,
                              cal_monotonic_at_all_10_points=True)
    lut_file = dict(encoding=config["state_encoding"], slot_order=config["slot_order"], models=models)
    files = {"config.yaml": config, "metrics.json": metrics, "luts.json": lut_file, "diag.log": diag}
    # JSON is also valid YAML. Validate every number before publishing any member.
    for value in files.values():
        json.dumps(value, allow_nan=False)
    out = work / "out"
    with tempfile.TemporaryDirectory(prefix=".merge-", dir=work) as staging:
        stage = Path(staging) / "out"
        stage.mkdir()
        for filename, data in files.items():
            if filename == "luts.json":
                write(stage / filename, data)
            else:
                frozen.dump(stage / filename, data)
        if out.exists():
            assert {p.name for p in out.iterdir()} <= set(files)
            for filename in files:
                (stage / filename).replace(out / filename)
        else:
            stage.rename(out)
    print("self-check passed", flush=True)

if __name__ == "__main__":
    main()
