"""EXP-12 B3. Freeze once, then evaluate the frozen Test suite on the Part B GPU."""

import gc
import hashlib
import json
import math
import random
import re
import shlex
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from statistics import fmean

import exp_11_quality as q11


MODELS = ("qwen", "llama", "mistral", "qwen3", "qwen25_14b")
TASKS = ("hotpotqa", "2wikimqa")
BUDGETS = ("2.625", "3.000")


def _write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def _sources():
    e10 = q11._baseline()
    paths = [Path(p).resolve() for p in (
        __file__, q11.__file__, e10.__file__, e10.e08.__file__,
        e10.e08.e07.__file__, e10.e08.e05.__file__)]
    return {str(p): p.read_text(encoding="utf-8") for p in paths}


def _longbench_ids(path, task):
    pattern = re.compile(rb'(?<!\\)"_id"\s*:\s*"([a-f0-9]+)"')
    keys = []
    with Path(path).open("rb") as src:
        for line in src:
            matches = pattern.findall(line)
            if len(matches) != 1:
                raise ValueError("Unrecognized LongBench identifier")
            keys.append(f"longbench/{task}/" + matches[0].decode("ascii"))
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate {task} identifier in frozen LongBench corpus")
    return keys


def prospective_hotpot_ids(cfg07, cfg08):
    """Freeze the full ID complement of both historical HotpotQA development candidate lists."""
    task = "hotpotqa"
    source = cfg07["input_paths"]["longbench"][task]
    revision = cfg08["module_c"]["data_revision"]
    if revision != cfg07["downstream"]["longbench_data_revision"] or not re.fullmatch("[a-f0-9]{40}", revision):
        raise ValueError("Historical LongBench data revisions disagree")
    keys = set(_longbench_ids(cfg08["module_c"]["tasks"][task]["data_path"], task))
    parts = {Path(p).stem:Path(p).read_text(encoding="utf-8").splitlines()
             for p in source["allowed_id_lists"]}
    if set(parts) != {"D_cal","D_sel"} or any(len(ids) != 40 for ids in parts.values()):
        raise ValueError("Expected both historical HotpotQA candidate manifests with 40 IDs each")
    used = set(parts["D_cal"]) | set(parts["D_sel"])
    if len(used) != 80 or not used <= keys:
        raise ValueError("Expected 80 distinct historical candidates in the frozen HotpotQA corpus")
    return dict(historical_partitions=parts, historical_read_ids=sorted(used),
                remaining_ids=sorted(keys-used))


def prospective_wiki_ids(cfg08):
    """Reconstruct EXP-08 payload access from identifier bytes only. No split is written."""
    record = cfg08["module_c"]["tasks"]["2wikimqa"]
    if record["selected_from"] != "new Dev/Val":
        raise ValueError("Expected EXP-08's full-pool 2WikiMQA sampling rule")
    accepted = [r["id"] for r in record["rows"]]
    keys = _longbench_ids(record["data_path"], "2wikimqa")
    if len(set(accepted)) != 32 or len(accepted) != 32:
        raise ValueError("Ambiguous historical 2WikiMQA ID list")
    order = sorted(keys)
    random.Random(42).shuffle(order)
    end = order.index(accepted[-1]) + 1
    visited = order[:end]
    kept = set(accepted)
    if [key for key in visited if key in kept] != accepted:
        raise ValueError("EXP-08 2WikiMQA eligibility scan does not reproduce all 32 IDs in order")
    return dict(historical_read_ids=visited, remaining_ids=sorted(order[end:]),
                historical_accepted_order=accepted)


@contextmanager
def _exclusive(work):
    import fcntl
    store = Path(work) / "private" / "b3-final"
    store.mkdir(parents=True, exist_ok=True)
    with (store / "owner.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield store


def _test_split(cfg02, cfg07, cfg08, cfg11, dev_ids, test_files, previous_reads):
    groups = cfg02["splits"]
    cal = {r["id"] for rows in cfg11["D_cal"].values() for r in rows}
    cal.update(key for part in groups.values() for key in part["Dev/Cal"])
    dev = {key for part in groups.values() for key in part["Dev/Val"]} | set(dev_ids)
    pools = {"pg19": list(groups["A"]["Test"]), "uuid": list(groups["B"]["Test"])}
    recovered = {"hotpotqa":prospective_hotpot_ids(cfg07, cfg08), "2wikimqa":prospective_wiki_ids(cfg08)}
    upstream_lb = {"hotpotqa":recovered["hotpotqa"]["historical_partitions"]}
    origins = {}
    for cfg in cfg11["effective"].values():
        dev.update(row["id"] for row in cfg["aligned_32k"])
        dev.update(cfg["split"]["pg19_frozen_ids"])
        dev.update(cfg["split"]["uuid_ids"])
        for ids in cfg["split"]["longbench_ids"].values():
            dev.update(ids)
    for task in TASKS:
        history = recovered[task]["historical_read_ids"]
        if task in previous_reads and set(previous_reads[task]) != set(history):
            raise ValueError(f"{task}: supplied history differs from frozen development manifests")
        dev.update(history)
        file = Path(test_files[task])
        if file.name == "hotpotqa-original-D_test.txt":
            raise ValueError("Expected the newly constructed EXP-12 HotpotQA holdout")
        ids = file.read_text(encoding="utf-8").splitlines()
        if sorted(ids) != recovered[task]["remaining_ids"]:
            raise ValueError(f"{task}: Test IDs differ from the newly constructed EXP-12 holdout")
        origins[task] = dict(origin="EXP-12 prospective holdout", original_D_test=False,
                             data_revision=cfg08["module_c"]["data_revision"],
                             excluded_historical_count=len(history), remaining_count=len(ids))
        pools[task] = ids
    test_ids = {key for ids in pools.values() for key in ids}
    overlaps = {"cal_test": sorted(cal & test_ids), "dev_test": sorted(dev & test_ids),
                "cal_dev": sorted(cal & dev)}
    if any(overlaps.values()):
        raise ValueError(f"Historical split overlap: {overlaps}")
    for task, ids in pools.items():
        if len(set(ids)) != len(ids) or len(ids) < (32 if task in TASKS else 16):
            raise ValueError(f"Insufficient unique Test candidates for {task}")
        if task in TASKS:
            ids.sort()
            random.Random(42).shuffle(ids)
    return dict(D_cal=sorted(cal), Dev_Val=sorted(dev), D_test=sorted(test_ids),
                pairwise_overlap=overlaps, upstream_longbench_splits=upstream_lb,
                longbench_test_origins=origins,
                longbench_development_role="EXP-07/08 accessed D_cal union D_sel as a Dev pool; "
                                           "EXP-12 NLGN D_cal uses PG-19 books",
                ordered_candidates=pools)


def w4_against_w1(slots, pages, k1):
    target = q11.page_bytes(slots, pages, 1, k1)
    minimum = q11.page_bytes(slots, pages, 4, 0) if pages >= 5 else None
    if minimum is None or minimum > target:
        return dict(feasible=False, anchor_bytes=target, min_w4_bytes=minimum, k=None,
                    min_excess_bytes=None if minimum is None else minimum-target,
                    physical_total_bytes=None, residual_bytes=None, residual_fraction=None, exact_equal=None)
    k4 = min(slots, (target - minimum) // (4096 * (pages - 5))) if pages > 5 else 0
    used = q11.page_bytes(slots, pages, 4, k4)
    residual = target - used
    return dict(feasible=True, anchor_bytes=target, physical_total_bytes=used, k=k4,
                residual_bytes=residual, residual_fraction=residual/target, exact_equal=(residual == 0),
                min_w4_bytes=minimum, min_excess_bytes=0)


def _policy_matrix(arch, cfg, scores, old, pages):
    layers, _, heads = cfg["shape"]
    slots = 2 * heads * layers
    if len(scores) != slots or not all(math.isfinite(x) for x in scores):
        raise ValueError(f"{arch}: incomplete frozen NLGN scores")
    policies = {}
    def add(name, state, w=1, rotation=None):
        policies[name] = dict(w=w, state=state, rotation=rotation, k_axis="channel",
                              fmt="BF16_32b", sink=True)
    add("BF16", None)
    add("Uniform_2g128", [0] * slots)
    add("Uniform_4g128", [3] * slots)
    add("KIVI_2g32_sink", [2] * slots)
    add("QuaRot_2g32", [2] * slots, rotation="2g32")
    ledger = {}
    for budget in BUDGETS:
        k1 = round((float(budget) - 2.25) * slots / 2)
        w4 = w4_against_w1(slots, pages, k1)
        layout = q11.physical_maps(scores, layers, heads, k1)
        for name in ("Unconstrained", "Shared_PA", "Layer_Balanced"):
            add(f"{name}@{budget}", list(layout[name]))
        groups = sorted(range(0, slots, heads), key=lambda i: (-sum(scores[i:i+heads]), i))
        selected = set(groups[:math.ceil(k1 / heads)])
        add(f"Layer_b@{budget}", [3 if i-i%heads in selected else 0 for i in range(slots)])
        if w4["feasible"]:
            add(f"Unconstrained_iso_W4@{budget}", list(q11._rank(scores, w4["k"])), w=4)
        if arch != "qwen25_14b":
            bv = old[budget]["Budget_Verify"]
            if len(bv) != slots or set(bv) - {0, 3} or bv.count(3) != k1:
                raise ValueError(f"{arch}/@{budget}: invalid EXP-11 Budget_Verify")
            add(f"Budget_Verify@{budget}", bv)
        layer_k = heads * len(selected)
        ledger[budget] = dict(W1=dict(k=k1, physical_total_bytes=w4["anchor_bytes"]), W4=w4,
                              Layer_b=dict(k=layer_k, actual_bpe=2.25 + 2*layer_k/slots,
                                  actual_controlled_page_bytes=4608*slots + 4096*layer_k,
                                  physical_total_bytes=q11.page_bytes(slots, pages, 1, layer_k),
                                  strict_equal_bytes=(layer_k == k1)))
    totals = {}
    for name, p in policies.items():
        if name == "BF16":
            totals[name] = pages*slots*32768
        elif name in ("KIVI_2g32_sink", "QuaRot_2g32"):
            totals[name] = slots*(2*32768 + (pages-2)*6144)
        else:
            totals[name] = q11.page_bytes(slots, pages, p["w"], p["state"].count(3))
    ledger["actual_bytes"] = totals
    return policies, ledger


def freeze_test(work, cfg02, cfg07, cfg08, cfg10, cfg11, model_configs, nlgn_scores, exp11_luts,
                *, dev_ids, longbench_test_manifests, historical_longbench_ids=None, pg_roots=None,
                pg_source_base="https://storage.googleapis.com/deepmind-gutenberg"):
    """Accept manifests and calibration scores only. No Test examples are opened here."""
    with _exclusive(work) as store:
        lock = store / "protocol.json"
        sets = _test_split(cfg02, cfg07, cfg08, cfg11, dev_ids, longbench_test_manifests,
                           historical_longbench_ids or {})
        models = {}
        for arch in MODELS:
            cfg = model_configs[arch]
            if not re.fullmatch("[a-f0-9]{40}", cfg["revision"]):
                raise ValueError(f"{arch}: a pinned HF commit is required before Test")
            old = exp11_luts["models"].get(arch, {})
            scores = list(nlgn_scores[arch])
            # PG-19 lengths are known without inspecting any Test payload.
            for pages in (30, 126):
                _policy_matrix(arch, cfg, scores, old, pages)
            reference = "qwen" if arch in ("qwen3", "qwen25_14b") else arch
            pages = (None if arch == "mistral" else
                     cfg10["Dev_Val"][reference]["uuid_niah"]["niah_16k"]["pages"])
            models[arch] = dict(config=cfg, NLGN_Unverified=scores, Budget_Verify=old,
                                uuid_pages=pages)
        paths = cfg07["input_paths"]
        roots = pg_roots or [paths["frozen_pg19_books"], paths["additional_pg19_books"]]
        tasks = cfg08["module_c"]["tasks"]
        sources = _sources()
        protocol = dict(seed=42, dtype="torch.bfloat16", attention="sdpa", page_tokens=128,
                        test_only_final_eval=True, models=models, splits=sets, pg_roots=list(map(str, roots)),
                        d_cal_coordinates={a:cfg11["D_cal"]["qwen" if a == "qwen25_14b" else a][:4]
                                           for a in MODELS}, calibration="NLGN_Unverified_R4_first_four",
                        pg_lengths=[4096,16384], target_tokens=256, prefix_uuid=16128,
                        cap=dict(uuid=48, hotpotqa=64, **{"2wikimqa":64}), min_lb_tokens=2304,
                        selection="PG/UUID archived A/B Test order; LongBench shuffled sorted Test IDs "
                                  "(seed 42); first jointly length-eligible cohort",
                        window="EXP-01 Qwen per-book 42/A or B/document seed, historical 4K/3840 "
                               "draw; EXP-07 16K native offset fallback to zero across models",
                        pg_source_base=pg_source_base, test_preparation_node="node7",
                        templates={t:cfg08["module_c"]["templates"][t] for t in TASKS},
                        longbench_paths={t:tasks[t]["data_path"] for t in TASKS}, evaluator_sources=sources)
        if lock.exists():
            if q11._read(lock) != protocol:
                raise ValueError("A different Test protocol has already been frozen")
        else:
            _write(lock, protocol)
        return lock


def _book_text(key, protocol, store):
    if not re.fullmatch(r"train/[0-9]+\.txt", key):
        raise ValueError(f"Invalid PG-19 Test ID {key}")
    cache = store / "books"
    roots = [Path(p) for p in protocol["pg_roots"]] + [cache]
    try:
        return q11._text(dict(id=key), roots)
    except FileNotFoundError:
        cache.mkdir(exist_ok=True)
        target = cache / Path(key).name
        tmp = target.with_suffix(".part")
        url = protocol["pg_source_base"].rstrip("/") + "/" + key
        subprocess.run(["curl", "-fLsS", "--retry", "3", "--connect-timeout", "15",
                        "--max-time", "120", "-o", str(tmp), url], check=True)
        source = tmp.read_bytes().decode("utf-8")
        tmp.replace(target)
        return source


def _window(text, task, key, tokenizers):
    qwen = tokenizers["qwen"](text, add_special_tokens=False, return_offsets_mapping=True)
    token_ids = qwen["input_ids"]
    if len(token_ids) < 16384:
        return None
    letter, old_len = ("A", 4096) if task == "pg19" else ("B", 3840)
    seed = int(hashlib.sha256(f"42/{letter}/{key}".encode()).hexdigest(), 16)
    old_start = random.Random(seed).randrange(len(token_ids) - old_len + 1)
    for start in dict.fromkeys((old_start, 0)):
        char = qwen["offset_mapping"][start][0]
        if len(token_ids) - start < 16384:
            continue
        by_arch = {"qwen": token_ids[start:start+16384]}
        for a, tok in tokenizers.items():
            if a != "qwen":
                native = tok.encode(text[char:], add_special_tokens=False)[:16384]
                if len(native) < 16384:
                    break
                by_arch[a] = native
        if len(by_arch) == len(tokenizers):
            return by_arch, dict(id=key, source_qwen_start_token=start, source_character_start=char)
    return None


def _prepare(protocol, store):
    from transformers import AutoTokenizer
    tokenizers = {a: AutoTokenizer.from_pretrained(m["config"]["path"], local_files_only=True)
                  for a, m in protocol["models"].items()}
    pools = protocol["splits"]["ordered_candidates"]
    data = {a: {t: [] for t in ("pg19", "uuid", *TASKS)} for a in MODELS}
    ids_used, windows = {}, {}
    for task in ("pg19", "uuid"):
        arches = [a for a in MODELS if task != "uuid" or protocol["models"][a]["uuid_pages"]]
        ids_used[task], windows[task] = [], []
        for key in pools[task]:
            text = _book_text(key, protocol, store)
            window = _window(text, task, key, {a:tokenizers[a] for a in arches})
            if window is None:
                continue
            by_arch, coordinate = window
            for a in arches:
                tok = tokenizers[a]
                ids = by_arch[a]
                sample = dict(ids=ids, meta=coordinate)
                if task == "uuid":
                    marker = "EXP04_USER_CONTENT_MARKER"
                    head, trailer = q11._render(a, tok, marker).split(marker)
                    header = tok.encode(head, add_special_tokens=False)
                    need = protocol["prefix_uuid"] - len(header)
                    sample = q11._uuid(tok, dict(id=key), header + ids[:need], trailer,
                                       protocol["models"][a]["uuid_pages"])
                data[a][task].append(sample)
            ids_used[task].append(key)
            windows[task].append(coordinate)
            if len(ids_used[task]) == 16:
                break
        if len(ids_used[task]) != 16:
            raise ValueError(f"Frozen {task} Test manifest has fewer than 16 jointly eligible books")
    for task in TASKS:
        ids_used[task] = []
        raw = q11._baseline().e08.e07._ds_allowed_rows(
            Path(protocol["longbench_paths"][task]), task, set(pools[task]))
        for key in pools[task]:
            chosen = {a: q11._longbench(a, tok, key, raw[key], protocol["templates"][task])
                      for a, tok in tokenizers.items()}
            if min(len(s["ids"]) for s in chosen.values()) < protocol["min_lb_tokens"]:
                continue
            ids_used[task].append(key)
            for a in MODELS:
                data[a][task].append(chosen[a])
            if len(ids_used[task]) == 32:
                break
        if len(ids_used[task]) != 32:
            raise ValueError(f"{task}: frozen Test manifest has fewer than 32 eligible samples")
    leakage = sum(s["meta"]["question_start_token"] < s["meta"]["stage1_end"]
                  for suites in data.values() for t in ("uuid", *TASKS) for s in suites[t])
    if leakage:
        raise ValueError(f"{leakage} questions entered stage 1")
    return dict(data=data, ids=ids_used, windows=windows, question_in_stage1_count=leakage)


def prepare_frozen_cohort(store):
    """CPU-only entry point on the shared filesystem, after the formal B3 start."""
    import fcntl
    store = Path(store)
    protocol = q11._read(store / "protocol.json")
    started = q11._read(store / "test-started.json")
    if (not protocol["test_only_final_eval"] or not started["test_split_touched"] or
            not started["test_only_final_eval"] or _sources() != protocol["evaluator_sources"]):
        raise RuntimeError("B3 protocol and final Test entry must be frozen before fetching books")
    with (store / "cohort.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        path = store / "cohort.json"
        if not path.exists():
            _write(path, _prepare(protocol, store))


def _submit_cohort(store, node):
    # The GPU allocation's Python import paths include the separately deployed frozen modules.
    code = (f"import sys; sys.path[:] = {sys.path!r}; from exp_12_test import prepare_frozen_cohort; "
            f"prepare_frozen_cohort({str(store.resolve())!r})")
    subprocess.run(["sbatch", "--wait", "--parsable", "--partition=gpu", f"--nodelist={node}",
                    "--ntasks=1", "--cpus-per-task=2", "--mem=8G", "--time=00:20:00",
                    "--job-name=EXP12-B3-cohort", f"--output={store.resolve()}/cohort-%j.log",
                    "--wrap=" + shlex.join(["env", "CUDA_VISIBLE_DEVICES=", sys.executable, "-c", code])],
                   check=True)


def _pg(model, sample, n, policies):
    import torch
    e10 = q11._baseline()
    tokens = sample["ids"][-n:]
    suffix = tokens[-256:]
    cache, last = q11._prefill(model, tokens[:-256])
    base = e10.e08.cache_pairs(cache)
    first = model.lm_head(last[:, -1]).float()
    index = torch.tensor(suffix, device=model.device)[:, None]
    ref = e10.e08.e07._m2_lprobs(model, base, first, [], suffix, model.device)
    def ppl(logp):
        return math.exp(-logp.gather(1, index).mean().item())
    prob = ref.exp()
    results = {"BF16": dict(KLD=0., PPL=ppl(ref))}
    for name, policy in policies.items():
        if name == "BF16":
            continue
        end = n - 256 - 128 * policy["w"]
        raw = e10.format_cache10(base, policy, end)
        logp = e10.e08.e07._m2_lprobs(model, raw, first, [], suffix, model.device)
        results[name] = dict(KLD=(prob * (ref - logp)).sum(-1).mean().item(), PPL=ppl(logp))
        del raw, logp
    return results


def _decode(model, tok, sample, task, policies, cap):
    import torch
    from transformers import DynamicCache
    e10 = q11._baseline()
    end = sample["meta"]["stage1_end"]
    cache, _ = q11._prefill(model, sample["ids"][:end])
    base = e10.e08.cache_pairs(cache)
    tail = torch.tensor([sample["ids"][end:]], device=model.device)
    def score(live, count):
        hidden = model.model(input_ids=tail.expand(count, -1), past_key_values=live,
                             use_cache=True).last_hidden_state
        first = model.lm_head(hidden[:, -1:])
        del hidden
        texts = e10.e08.greedy08(model, tok, live, first, cap, task == "uuid")
        if task == "uuid":
            return [e10.e08._b_score08(pred, sample["expected"]) for pred in texts]
        return [dict(token_F1=e10.e08.e07._ds_score("hotpotqa", pred, sample["answers"])) for pred in texts]

    result = {}
    for name in ("BF16", "KIVI_2g32_sink", "QuaRot_2g32"):
        policy = policies[name]
        live = DynamicCache(e10.format_cache10(base, policy, end - 128*policy["w"]))
        result[name] = score(live, 1)[0]
        del live
    del base
    bank = q11._WireBank(cache, end)
    aliases = {n:(p["w"], tuple(p["state"])) for n, p in policies.items() if n not in result}
    variants = list(dict.fromkeys(aliases.values()))
    measured = {}
    cfg = model.config
    row_bytes = (cfg.num_hidden_layers+2)*cfg.num_key_value_heads*2*128*2*(len(sample["ids"])+cap)
    available = 45 * 2**30 - torch.cuda.memory_allocated(model.device)
    width = max(1, min(8, int(available // row_bytes)))
    start = 0
    while start < len(variants):
        batch = variants[start:start+width]
        try:
            values = score(bank.restore_many(batch), len(batch))
        except torch.cuda.OutOfMemoryError:
            if len(batch) == 1:
                raise
        else:
            measured.update(zip(batch, values))
            start += len(batch)
            continue
        gc.collect()
        torch.cuda.empty_cache()
        width = max(1, len(batch)//2)
    result.update({n:measured[k] for n,k in aliases.items()})
    return result


def _summary(task, rows, ledgers):
    point = "KLD" if task.startswith("pg19") else ("Exact_Match" if task == "uuid" else "token_F1")
    names = {name for r in rows for name in r["values"]} | {f"Unconstrained_iso_W4@{b}" for b in BUDGETS}
    means = {}
    for name in sorted(names):
        cells = [r["values"][name] for r in rows if name in r["values"]]
        means[name] = {k:fmean(c[k] for c in cells) for k in cells[0]} if cells else {}
        means[name].update(n_feasible=len(cells), n_total=len(rows))
    high_is_good = point != "KLD"
    by_anchor, window_pairs = {}, {}
    for budget in BUDGETS:
        candidate_name = f"Unconstrained@{budget}"
        w4 = f"Unconstrained_iso_W4@{budget}"
        feasible = [r for r in rows if w4 in r["values"]]
        exact = [r for r in feasible if ledgers[str(r["prefix_pages"])][budget]["W4"]["exact_equal"]]
        scopes = window_pairs[budget] = dict(n_feasible=len(feasible), n_total=len(rows))
        for scope, matched in (("common_capacity", feasible), ("exact_bytes", exact)):
            summary = scopes[scope] = dict(n=len(matched), metric=point, W1_mean=None, W4_mean=None,
                                           W1_outcome=None)
            if matched:
                mean1 = fmean(r["values"][candidate_name][point] for r in matched)
                mean4 = fmean(r["values"][w4][point] for r in matched)
                gain = (mean1-mean4) if high_is_good else (mean4-mean1)
                summary.update(W1_mean=mean1, W4_mean=mean4,
                               W1_outcome="tie" if gain == 0 else ("win" if gain > 0 else "loss"))
        comparisons = {}
        for name in sorted(names):
            matched = [r for r in rows if name in r["values"]]
            comparison = comparisons[name] = dict(n_feasible=len(matched), n_total=len(rows))
            if not matched:
                comparison.update(status="infeasible")
                continue
            other = fmean(r["values"][name][point] for r in matched)
            candidate = fmean(r["values"][candidate_name][point] for r in matched)
            diff = (candidate - other) if high_is_good else (other - candidate)
            equal = all(ledgers[str(r["prefix_pages"])]["actual_bytes"][name] ==
                        ledgers[str(r["prefix_pages"])]["actual_bytes"][candidate_name] for r in matched)
            outcome = "tie" if diff == 0 else ("win" if diff > 0 else "loss")
            comparison.update(candidate_mean=candidate, comparator_mean=other, equal_physical_bytes=equal,
                              strict_equal_byte_outcome=outcome if equal else None,
                              raw_outcome=outcome, advantage_pt=100*diff if high_is_good else None,
                              relative_KLD_reduction=diff/other if not high_is_good and other else None)
        by_anchor[budget] = comparisons
    if high_is_good:
        cliff = dict(metric=point, drop_pt=100*(means["BF16"][point]-means["Uniform_2g128"][point]))
    else:
        cliff = dict(metric=point, excess_KLD=means["Uniform_2g128"][point]-means["BF16"][point])
    return dict(n=len(rows), raw=rows, means=means, bf16_native=means["BF16"],
                uniform_2g128_cliff=cliff, comparisons=by_anchor, W1_vs_W4_paired=window_pairs)


def run_test(work, load_model, log):
    """On the dedicated B GPU only. Checkpoints resume the very same frozen Test pass."""
    import torch
    with _exclusive(work) as store:
        done = store / "complete.json"
        if done.is_file():
            return q11._read(done)
        protocol = q11._read(store / "protocol.json")
        if _sources() != protocol["evaluator_sources"]:
            raise ValueError("Frozen Test evaluator changed")
        if torch.cuda.device_count() != 1 or "RTX 6000 Ada" not in torch.cuda.get_device_name():
            raise RuntimeError("B3 requires a single visible RTX 6000 Ada GPU")
        torch.manual_seed(protocol["seed"])
        uuid = str(torch.cuda.get_device_properties(0).uuid)
        started = store / "test-started.json"
        if started.exists():
            if q11._read(started)["gpu_uuid"] != uuid:
                raise RuntimeError("Resume B3 on the original physical RTX 6000 Ada")
        else:
            _write(started, dict(test_split_touched=True, test_only_final_eval=True, gpu_uuid=uuid))
        prepared_path = store / "cohort.json"
        if not prepared_path.is_file():
            _submit_cohort(store, protocol["test_preparation_node"])
        cohort = q11._read(prepared_path)
        log("test_split_isolation", question_in_stage1_count=cohort["question_in_stage1_count"],
            pairwise_overlap=protocol["splits"]["pairwise_overlap"])
        results, budgets = {}, {}
        for arch, frozen in protocol["models"].items():
            results[arch], budgets[arch] = {}, {}
            model, tok = load_model(arch, frozen["config"])
            with torch.inference_mode():
                for suite in ("pg19_4096", "pg19_16384", "uuid", *TASKS):
                    pg = suite.startswith("pg19")
                    if suite == "uuid" and arch == "mistral":
                        results[arch][suite] = dict(status="skipped", reason="frozen Mistral UUID exclusion")
                        continue
                    rows = []
                    for idx, sample in enumerate(cohort["data"][arch]["pg19" if pg else suite]):
                        path = store / f"{arch}-{suite}-{idx}.json"
                        n = int(suite.split("_")[1]) if pg else None
                        pages = (n-256)//128 if pg else sample["meta"]["stage1_end"]//128
                        policies, ledger = _policy_matrix(arch, frozen["config"], frozen["NLGN_Unverified"],
                                                          frozen["Budget_Verify"], pages)
                        budgets[arch][str(pages)] = ledger
                        if not path.is_file():
                            if pg:
                                values = _pg(model, sample, n, policies)
                            else:
                                values = _decode(model, tok, sample, suite, policies, protocol["cap"][suite])
                            _write(path, dict(id=sample["meta"]["id"], prefix_pages=pages, values=values))
                        rows.append(q11._read(path))
                    results[arch][suite] = _summary(suite, rows, budgets[arch])
            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
        out = dict(metrics=results, config=dict(test_split_touched=True, test_only_final_eval=True,
                   calibration=protocol["calibration"], d_cal_coordinates=protocol["d_cal_coordinates"],
                   NLGN_Unverified_scores={a:r["NLGN_Unverified"] for a,r in protocol["models"].items()},
                   uuid_needle_pages={a:r["uuid_pages"] for a,r in protocol["models"].items()},
                   templates=protocol["templates"], greedy_caps=protocol["cap"],
                   source_base=protocol["pg_source_base"], test_preparation_node=protocol["test_preparation_node"],
                   gpu_uuid=uuid,
                   split_proof=protocol["splits"], selected_ids=cohort["ids"],
                   question_in_stage1_count=cohort["question_in_stage1_count"], byte_tables=budgets,
                   sampling=protocol["selection"], window=protocol["window"], windows=cohort["windows"],
                   min_joint_longbench_tokens=protocol["min_lb_tokens"]))
        _write(done, out)
        return out
