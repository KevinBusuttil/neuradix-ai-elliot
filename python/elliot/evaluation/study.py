"""Configured corpus studies with balanced sampling and validation learning curves."""

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
import shlex
import statistics
import sys
import time

import torch

from .data import load_corpus
from .engine import finite_json, score_tasks, save_model
from .models import ModelSpec, detach, make_model, parameter_count
from .resources import os_peak_rss, run_worker
from .sampling import (evaluation_windows, fit_unigram, forward_matrix_macs,
                       match_matrix_budget, score_windows, training_matrix_proxy,
                       training_windows, window_identity)


def integer(value, name, low, high):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in {low}..{high}")
    return value


def finite_number(value, name, low, high):
    if type(value) not in (int, float) or not math.isfinite(value) or not low <= value <= high:
        raise ValueError(f"{name} must be finite in {low}..{high}")
    return value


def validate_config(c):
    expected = {"format", "label", "models", "reference_model", "seeds", "budget_kinds",
                "training", "evaluation", "measurement", "limits"}
    if isinstance(c, dict) and c.get("format") == "elliot-study-v2":
        expected.add("curriculum")
    if not isinstance(c, dict) or set(c) != expected or c["format"] not in ("elliot-study-v1", "elliot-study-v2"):
        raise ValueError("expected complete elliot-study-v1/v2 configuration; unknown keys are rejected")
    if "curriculum" in c:
        from .curriculum import validate_curriculum
        validate_curriculum(c["curriculum"])
    if not isinstance(c["label"], str) or not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", c["label"]):
        raise ValueError("invalid study label")
    if not isinstance(c["models"], list) or not 1 <= len(c["models"]) <= 10:
        raise ValueError("provide 1..10 model configurations")
    names = set()
    for model in c["models"]:
        if not isinstance(model, dict) or set(model) != {"name", "spec"}:
            raise ValueError("model needs name and spec")
        name = model["name"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", name) or name in names:
            raise ValueError("invalid or duplicate model name")
        names.add(name)
        if not isinstance(model["spec"], dict):
            raise ValueError("model spec must be an object")
        try:
            ModelSpec(**model["spec"])
        except TypeError as error:
            raise ValueError("unknown model spec fields") from error
    if not isinstance(c["reference_model"], str) or c["reference_model"] not in names:
        raise ValueError("reference_model must name a configured model")
    if not isinstance(c["seeds"], list) or not 1 <= len(c["seeds"]) <= 10:
        raise ValueError("provide 1..10 seeds")
    for seed in c["seeds"]:
        integer(seed, "seed", 0, 2**31 - 1)
    if len(set(c["seeds"])) != len(c["seeds"]):
        raise ValueError("duplicate seed")
    kinds = c["budget_kinds"]
    if (not isinstance(kinds, list) or not kinds or any(k not in ("parameters", "matrix_compute_proxy") for k in kinds)
            or len(set(kinds)) != len(kinds) or len(kinds) * len(names) * len(c["seeds"]) > 100):
        raise ValueError("invalid budget families or more than 100 runs")
    sections = {"training": {"reference_targets", "chunk_targets", "sequence_targets", "learning_rate", "curve_fractions"},
                "evaluation": {"window_targets", "windows_per_document", "warmup_targets", "seed", "task_samples"},
                "measurement": {"prompt_lengths", "generated_bytes", "repeats"},
                "limits": {"worker_seconds", "total_seconds"}}
    for section, keys in sections.items():
        if not isinstance(c[section], dict) or set(c[section]) != keys:
            raise ValueError(f"invalid {section} configuration fields")
    t, e, m, limits = (c[k] for k in ("training", "evaluation", "measurement", "limits"))
    integer(t["reference_targets"], "reference targets", 1, 1000000)
    integer(t["chunk_targets"], "chunk targets", 1, 512)
    integer(t["sequence_targets"], "sequence targets", t["chunk_targets"], 4096)
    finite_number(t["learning_rate"], "learning rate", 1e-6, 0.1)
    fractions = t["curve_fractions"]
    if not isinstance(fractions, list) or not 1 <= len(fractions) <= 8:
        raise ValueError("provide 1..8 curve fractions")
    for fraction in fractions:
        finite_number(fraction, "curve fraction", 0.001, 1)
    if sorted(set(fractions)) != fractions or fractions[-1] != 1:
        raise ValueError("curve fractions must increase and end at 1")
    integer(e["window_targets"], "evaluation window", 1, 512)
    integer(e["windows_per_document"], "evaluation windows", 1, 16)
    integer(e["warmup_targets"], "warmup", 0, 512)
    integer(e["seed"], "evaluation seed", 0, 2**31 - 1)
    integer(e["task_samples"], "task samples", 1, 8)
    if not isinstance(m["prompt_lengths"], list) or not 1 <= len(m["prompt_lengths"]) <= 10:
        raise ValueError("provide 1..10 measurement lengths")
    for length in m["prompt_lengths"]:
        integer(length, "prompt length", 1, 65536)
    if len(set(m["prompt_lengths"])) != len(m["prompt_lengths"]):
        raise ValueError("duplicate measurement length")
    integer(m["generated_bytes"], "generated bytes", 2, 4096)
    integer(m["repeats"], "measurement repeats", 1, 100)
    finite_number(limits["worker_seconds"], "worker seconds", 1, 3600)
    finite_number(limits["total_seconds"], "suite seconds", 1, 7200)
    return c


def eval_plan(corpus, split, config):
    return evaluation_windows(corpus, split, config["window_targets"], config["windows_per_document"],
                              config["warmup_targets"], config["seed"])


def train_study(model, spec, corpus, budget, seed, config, validation, unigram, seconds):
    from .curriculum import answer_loss, score_curriculum, training_spans
    t = config["training"]
    curriculum = config.get("curriculum")
    started = time.monotonic()
    curve = [{"training_targets": 0, "validation": score_windows(model, validation, unigram)}]
    if curriculum:
        curve[0]["curriculum"] = score_curriculum(model, curriculum, "validation")
    validation_seconds = time.monotonic() - started
    optimizer = torch.optim.AdamW(model.parameters(), lr=t["learning_rate"], weight_decay=0)
    marks = sorted({max(1, int(f * budget)) for f in t["curve_fractions"]})
    count = updates = forward_macs = supervised = 0
    total_loss = optimization_seconds = 0.0
    exposure, windows_seen = defaultdict(int), defaultdict(int)
    domain_exposure = defaultdict(int)
    task_exposure, task_answers, task_complete = defaultdict(int), defaultdict(int), defaultdict(int)
    task_ids = set()
    plan_hash = hashlib.sha256()
    model.train()
    spans = (training_spans(corpus, budget, t["sequence_targets"], seed, curriculum) if curriculum else
             training_windows(corpus, budget, t["sequence_targets"], seed))
    for window in spans:
        data, state = window.read(), None
        plan_hash.update(json.dumps(window.identity(), separators=(",", ":")).encode() + b"\n")
        if window.document is not None:
            windows_seen[window.document.identifier] += 1
        else:
            task_ids.add(window.case.identity)
            task_complete[window.case.task] += int(window.complete)
        for offset in range(0, window.targets, t["chunk_targets"]):
            if time.monotonic() - started > seconds:
                raise TimeoutError("study training/validation elapsed-time limit")
            take = min(t["chunk_targets"], window.targets - offset)
            tick = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            logits, state = model(torch.tensor(list(data[offset:offset + take])), state)
            loss, labelled = answer_loss(logits, torch.tensor(list(data[offset + 1:offset + take + 1])),
                                        getattr(window, "supervision_start", 0), offset)
            if loss is not None:
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite study training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
                optimizer.step()
                updates += 1
                total_loss += float(loss.detach()) * labelled
                supervised += labelled
            state = detach(state)
            optimization_seconds += time.monotonic() - tick
            count += take
            if window.document is not None:
                exposure[window.document.identifier] += take
                domain_exposure[window.document.domain] += take
            else:
                task_exposure[window.case.task] += take
                task_answers[window.case.task] += labelled
            forward_macs += forward_matrix_macs(spec, take, offset)
            reached = [mark for mark in marks if mark <= count]
            if reached:
                tick = time.monotonic()
                curve.append({"training_targets": count, "requested_target_marks": reached,
                              "validation": score_windows(model, validation, unigram)})
                if curriculum:
                    curve[-1]["curriculum"] = score_curriculum(model, curriculum, "validation")
                validation_seconds += time.monotonic() - tick
                marks = [mark for mark in marks if mark > count]
    model.eval()
    result = {"training_targets": count, "optimizer_updates": updates,
            "training_loss_nats": total_loss / supervised, "elapsed_seconds": time.monotonic() - started,
            "optimization_step_seconds": optimization_seconds, "validation_seconds": validation_seconds,
            "learning_rate": t["learning_rate"], "optimizer": "AdamW", "weight_decay": 0, "gradient_clip_norm": 1,
            "chunk_targets": t["chunk_targets"], "sequence_targets": t["sequence_targets"],
            "forward_matrix_macs": forward_macs, "training_matrix_mac_proxy": 3 * forward_macs,
            "sample_plan_sha256": plan_hash.hexdigest(), "documents_seen": len(exposure),
            "targets_by_document": dict(sorted(exposure.items())), "targets_by_domain": dict(sorted(domain_exposure.items())),
            "windows_by_document": dict(sorted(windows_seen.items())),
            "checkpoint_selection": "fixed final target budget; validation curves are descriptive; test scored once afterwards",
            "sampling": "one random bounded span per shuffled train document per round; reset per span, detach per chunk",
            "task_training": "none; corpus-only study, synthetic tasks are untrained transfer probes",
            "learning_curve": curve}
    if curriculum:
        result.update({"processed_input_bytes": count, "supervised_targets": supervised,
                       "task_input_bytes": dict(sorted(task_exposure.items())),
                       "task_answer_targets": dict(sorted(task_answers.items())),
                       "completed_task_presentations": dict(sorted(task_complete.items())),
                       "distinct_task_examples_presented": len(task_ids),
                       "task_training": "answer plus newline only; prompt labels masked; gradients truncated at chunk boundaries",
                       "sampling": "reset per corpus span/task; corpus span followed by configured task count; budgets count all prompt inputs",
                       "matrix_proxy_scope": "3x forward matrix work for ALL inputs, including masked prompt chunks; approximate backward cost"})
    return result


def execute_training(model, spec, request):
    config = validate_config(request["study_config"])
    corpus = load_corpus(request["manifest"])
    if corpus.sha256 != request["expected_corpus_sha256"]:
        raise ValueError("study corpus changed between workers")
    budget = integer(request["token_budget"], "training budget", 1, 1000000)
    validation = eval_plan(corpus, "validation", config["evaluation"])
    training = train_study(model, spec, corpus, budget, request["seed"], config, validation,
                           request["unigram"], config["limits"]["worker_seconds"])
    result = {"training": training, "training_peak_rss": os_peak_rss(),
              "training_peak_scope": "worker lifetime through training, including initialization and validation curves; excludes later serialization/test",
              "validation": training["learning_curve"][-1]["validation"]}
    save_model(model, spec, Path(request["checkpoint"]))
    result["test"] = score_windows(model, eval_plan(corpus, "test", config["evaluation"]), request["unigram"])
    if "curriculum" in config:
        from .curriculum import bank_metadata, score_curriculum
        result["curriculum_sha256"] = bank_metadata(config["curriculum"])["sha256"]
        result["task_validation"] = training["learning_curve"][-1]["curriculum"]
        result["tasks"] = score_curriculum(model, config["curriculum"], "test")
        result["task_interpretation"] = "Separate held-out task examples and harder lengths/ranges; trained exposure recorded. Code is a bounded formula exercise."
    else:
        result["tasks"] = score_tasks(model, config["evaluation"]["task_samples"])
        result["task_interpretation"] = "Untrained transfer probes; corpus-only training contains no synthetic task curriculum."
    corpus.verify()
    return result


def make_cases(config, corpus):
    from .curriculum import match_budget, matrix_proxy
    specs = {m["name"]: ModelSpec(**m["spec"]) for m in config["models"]}
    reference = specs[config["reference_model"]]
    counts = {name: parameter_count(make_model(spec)) for name, spec in specs.items()}
    reference_count = counts[config["reference_model"]]
    t, cases = config["training"], []
    curriculum = config.get("curriculum")
    def proxy(spec, targets, seed):
        if curriculum:
            return matrix_proxy(spec, corpus, targets, t["sequence_targets"], seed, curriculum)
        return training_matrix_proxy(spec, corpus, targets, t["sequence_targets"], seed)
    for kind in config["budget_kinds"]:
        for name, spec in specs.items():
            ratio = counts[name] / reference_count
            if kind == "parameters" and abs(ratio - 1) > 0.05:
                raise ValueError(f"{name}: parameter count differs from reference by more than 5%")
            for seed in config["seeds"]:
                reference_proxy = proxy(reference, t["reference_targets"], seed)
                if kind == "parameters":
                    targets = t["reference_targets"]
                elif curriculum:
                    targets = match_budget(spec, corpus, reference_proxy, t["sequence_targets"], seed, curriculum)
                else:
                    targets = match_matrix_budget(spec, corpus, reference_proxy, t["sequence_targets"], seed)
                achieved = proxy(spec, targets, seed)
                cases.append({"run_id": f"{kind}-{name}-seed{seed}", "model_label": name,
                              "seed": seed, "spec": spec.to_dict(), "parameter_count": counts[name],
                              "parameter_match_fraction": ratio,
                              "budget": {"kind": kind, "training_target_budget": targets,
                                         "reference_training_targets": t["reference_targets"],
                                         "reference_parameters": reference_count,
                                         "reference_training_matrix_mac_proxy": reference_proxy,
                                         "planned_training_matrix_mac_proxy": achieved}})
    return cases


def run_study(config_path, manifest, output):
    from .cli import source_identity
    config_path, manifest, output = Path(config_path).resolve(), Path(manifest).resolve(), Path(output).resolve()
    with config_path.open("rb") as handle:
        raw = handle.read(65537)
    if len(raw) > 65536:
        raise ValueError("study configuration exceeds 64 KiB")
    config = validate_config(json.loads(raw))
    if output.exists():
        raise ValueError("study output already exists; choose a fresh directory")
    corpus = load_corpus(manifest)
    if len(corpus.documents) > 128:
        raise ValueError("bounded study supports at most 128 documents")
    domains = [{d.domain for d in corpus.selected(split)} for split in ("train", "validation", "test")]
    if not domains[0] == domains[1] == domains[2]:
        raise ValueError("every corpus domain must occur in every split")
    plans = {split: eval_plan(corpus, split, config["evaluation"]) for split in ("validation", "test")}
    unigram, cases = fit_unigram(corpus), make_cases(config, corpus)
    source = source_identity()
    protocol = {"format": "elliot-study-protocol-v1", "source": source, "config": config,
                "config_sha256": hashlib.sha256(raw).hexdigest(), "corpus": corpus.metadata(), "cases": cases,
                "unigram": unigram, "evaluation_plans": {s: [w.identity() for w in plan] for s, plan in plans.items()},
                "evaluation_plan_hashes": {s: window_identity(plan) for s, plan in plans.items()},
                "compute_definition": "3x forward linear-map plus attention matrix MACs for actual sampled sequence lengths; backward is estimated; excludes norms, nonlinearities, optimizer and history-gradient differences; NOT full FLOPs",
                "command": shlex.join([sys.executable, "-m", "elliot.evaluation", "study", "--config", str(config_path), "--manifest", str(manifest), "--output", str(output)])}
    if "curriculum" in config:
        from .curriculum import bank_metadata
        protocol["format"] = "elliot-curriculum-study-protocol-v1"
        protocol["curriculum"] = bank_metadata(config["curriculum"])
        protocol["training_budget_unit"] = "processed input bytes, including task prompt inputs without loss labels"
        protocol["compute_definition"] += "; masked prompt inputs charged the same 3x proxy; no exact backward accounting"
    output.mkdir(parents=True)
    finite_json(output / "protocol.json", protocol)  # Frozen before any training result.
    protocol_hash = hashlib.sha256((output / "protocol.json").read_bytes()).hexdigest()
    started, records = time.monotonic(), []

    def worker(request):
        remaining = config["limits"]["total_seconds"] - (time.monotonic() - started)
        if remaining <= 0:
            raise TimeoutError("study worker-phase budget exhausted")
        return run_worker(request, min(remaining, config["limits"]["worker_seconds"]))

    for case in cases:
        checkpoint = output / "checkpoints" / (case["run_id"] + ".json")
        record = {**case, "format": "elliot-m1-study-run-v1", "status": "failed", "source": source,
                  "corpus": corpus.metadata(), "protocol_sha256": protocol_hash, "suite_config": config,
                  "command": protocol["command"], "checkpoint": str(checkpoint)}
        if "curriculum" in config:
            record["format"] = "elliot-m1-curriculum-run-v1"
        try:
            record.update(worker({"action": "study_train", "spec": case["spec"], "seed": case["seed"],
                                  "checkpoint": str(checkpoint), "manifest": str(manifest),
                                  "expected_corpus_sha256": corpus.sha256, "study_config": config,
                                  "token_budget": case["budget"]["training_target_budget"], "unigram": unigram}))
            if record["training"]["training_matrix_mac_proxy"] != case["budget"]["planned_training_matrix_mac_proxy"]:
                raise ValueError("observed matrix proxy differs from frozen plan")
            if "curriculum" in config and record["curriculum_sha256"] != protocol["curriculum"]["sha256"]:
                raise ValueError("task banks changed since protocol freeze")
            for split in plans:
                if record[split]["window_plan_sha256"] != protocol["evaluation_plan_hashes"][split]:
                    raise ValueError("evaluation window plan changed")
            record["measurements"] = []
            m = config["measurement"]
            for length in m["prompt_lengths"]:
                measurement = worker({"action": "measure", "checkpoint": str(checkpoint), "prompt_length": length,
                                      "generated_bytes": m["generated_bytes"], "repeats": m["repeats"]})
                if measurement["checkpoint_sha256"] != record["checkpoint_sha256"]:
                    raise ValueError("study checkpoint changed")
                record["measurements"].append(measurement)
        except (OSError, ValueError, RuntimeError) as error:
            record["status"], record["error"] = "failed", f"{type(error).__name__}: {error}"[:3000]
        with (output / "runs.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        records.append(record)
        print(json.dumps({"run_id": case["run_id"], "status": record["status"]}), flush=True)
    report_study(records, output / "report.md")
    success = all(r["status"] == "succeeded" for r in records)
    finite_json(output / "summary.json", {"format": "elliot-study-summary-v1", "status": "succeeded" if success else "failed",
                "runs": len(records), "successful_runs": sum(r["status"] == "succeeded" for r in records),
                "elapsed_seconds": time.monotonic() - started, "protocol_sha256": protocol_hash, "source": source})
    return 0 if success else 1


def report_study(records, path):
    curriculum = any(r.get("format") == "elliot-m1-curriculum-run-v1" for r in records)
    if curriculum and len({r["protocol_sha256"] for r in records}) > 1:
        raise ValueError("curriculum reports cannot pool different frozen protocols or conditions")
    groups = defaultdict(list)
    for row in records:
        if row["status"] == "succeeded":
            groups[(row["budget"]["kind"], row["model_label"])].append(row)
    lines = ["# M1 corpus study", "", "CPU reference models; corpus/domain-specific evidence, not general assistant capability.", "",
             "Matrix compute is a declared proxy, not full FLOPs. Unigram uses all training bytes and is not compute matched.", "",
             "| Budget | Model | Runs/seeds | Domain | Test bits/byte mean ± sample SD | Unigram bits/byte |",
             "| --- | --- | --- | --- | --- | --- |"]
    for (budget, model), rows in sorted(groups.items()):
        for domain in ["ALL", *sorted(rows[0]["test"]["by_domain"])]:
            values = [r["test"] if domain == "ALL" else r["test"]["by_domain"][domain] for r in rows]
            loss = [x["bits_per_byte"] for x in values]
            sd = statistics.stdev(loss) if len(loss) > 1 else 0
            lines.append(f"| {budget} | {model} | {len(rows)}/{len({r['seed'] for r in rows})} | {domain} | {statistics.mean(loss):.4f} ± {sd:.4f} | {statistics.mean(x['unigram_bits_per_byte'] for x in values):.4f} |")
    lines += ["", "One-seed SD=0 is not an uncertainty estimate. All per-document coverage, validation curves, exposures, task probes and raw resource repetitions are in runs.jsonl.", "",
              "| Budget | Model | Initial → final validation bits/byte (means) | Inference peak RSS MiB range | Warm response median ms at longest prompt | Task scores correct/trials |",
              "| --- | --- | --- | --- | --- | --- |"]
    for (budget, model), rows in sorted(groups.items()):
        initial = statistics.mean(r["training"]["learning_curve"][0]["validation"]["bits_per_byte"] for r in rows)
        final = statistics.mean(r["validation"]["bits_per_byte"] for r in rows)
        peaks, times = [], []
        for row in rows:
            longest = max(m["prompt_length"] for m in row["measurements"])
            for m in row["measurements"]:
                available = [p for p in (m["process_peak_rss"]["bytes"], m["supervision"]["sampled_peak_rss_bytes"]) if p is not None]
                if available:
                    peaks.append(max(available) / 2**20)
                if m["prompt_length"] == longest:
                    times.extend(t["full_response_seconds"] * 1000 for t in m["timings"])
        memory = f"{min(peaks):.2f}–{max(peaks):.2f}" if peaks else "unavailable"
        correct = sum(t["correct"] for r in rows for t in r["tasks"])
        total = sum(t["samples"] for r in rows for t in r["tasks"])
        lines.append(f"| {budget} | {model} | {initial:.4f} → {final:.4f} | {memory} | {statistics.median(times):.3f} | {correct}/{total} |")
    lines += ["", ("Task curriculum is configured explicitly; prompt inputs count toward compute/input budgets but only answers/newlines supply task loss. Code uses a restricted arithmetic interpreter, not general Python execution." if curriculum else
                   "Training is corpus-only. Synthetic tasks are untrained transfer probes; examples repeat across seeds/models, so pooled trials are not independent test examples."),
              "Fresh inference child RSS excludes controller and OS file cache. Model execution is warmed; filesystem cache is uncontrolled. Training peaks include validation curves.",
              "Final fixed-budget weights are evaluated once on test data. Validation curves do not select checkpoints or tune hyperparameters.",
              "Document sampling covers all held-out documents with nonoverlapping scored windows and bounded warmup. These are sample estimates, not full-corpus losses.",
              "Exact duplicate documents are rejected; semantic/near-duplicate passages still require corpus review. No target-device fit, coding-agent success or architectural novelty is established.", ""]
    if curriculum:
        lines += ["## Training exposure", "",
                  "| Budget | Model | Mean processed inputs | Mean supervised targets | Mean corpus targets | Mean task-answer targets |",
                  "| --- | --- | --- | --- | --- | --- |"]
        for (budget, model), rows in sorted(groups.items()):
            ts = [r["training"] for r in rows]
            lines.append(f"| {budget} | {model} | {statistics.mean(t['processed_input_bytes'] for t in ts):.1f} | {statistics.mean(t['supervised_targets'] for t in ts):.1f} | {statistics.mean(sum(t['targets_by_document'].values()) for t in ts):.1f} | {statistics.mean(sum(t['task_answer_targets'].values()) for t in ts):.1f} |")
        lines += ["", "## Held-out curriculum tasks", "",
                  "Task cases repeat across seeds/models. Pooled trials are not independent examples. Exact generation and teacher-forced answer loss are separate metrics; no answer-length oracle is used.", "",
                  "| Budget | Model | Task | Regime / difficulty | Correct / trials | Exact / trials | Answer bits/byte mean |",
                  "| --- | --- | --- | --- | --- | --- | --- |"]
        for (budget, model), rows in sorted(groups.items()):
            tasks = defaultdict(list)
            for row in rows:
                for task in row["tasks"]:
                    tasks[(task["task"], task["regime"], task["length"])].append(task)
            for (name, regime, length), values in sorted(tasks.items()):
                trials = sum(v["samples"] for v in values)
                lines.append(f"| {budget} | {model} | {name} | {regime} / {length} | {sum(v['correct'] for v in values)}/{trials} | {sum(v['exact_correct'] for v in values)}/{trials} | {statistics.mean(v['answer_bits_per_byte'] for v in values):.4f} |")
        lines += ["", "Code correctness means passing 8 fixed arithmetic inputs; exact string equality is shown separately. This formula exercise is not a general coding benchmark.",
                  "Language losses remain independently reported by document/domain. The same processed-input budget can provide fewer loss labels and less corpus exposure when task prompts are masked.", ""]
    for row in records:
        if row["status"] != "succeeded":
            lines.append(f"- FAILED {row['run_id']}: {row.get('error', 'unknown')}")
    if records:
        lines += [f"- Source: `{records[0]['source']}`", f"- Protocol SHA-256: `{records[0]['protocol_sha256']}`",
                  f"- Reproduce: `{records[0]['command']}`"]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")
