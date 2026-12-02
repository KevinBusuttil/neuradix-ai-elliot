"""CPU experiment mechanics, token-weighted scoring and non-executable checkpoints."""

import hashlib
import json
import math
from pathlib import Path
import random
import time

import torch
from torch.nn import functional as F

from elliot.checkpoint import load_checkpoint, save_checkpoint
from .data import Corpus, document_chunks, task_examples
from .models import ModelSpec, detach, make_model, parameter_count


def finite_json(path: Path, value):
    text = json.dumps(value, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def checkpoint_identity(path: Path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


def save_model(model, spec, path: Path):
    if spec.family == "elliot":
        save_checkpoint(model, path)
    else:
        finite_json(path, {"format": "elliot-baseline-v1", "spec": spec.to_dict(),
                           "weights": {name: {"shape": list(t.shape),
                                              "data": t.detach().flatten().tolist()}
                                       for name, t in model.state_dict().items()}})


def load_model(path: Path):
    with path.open("rb") as handle:
        raw = handle.read(16 * 1024 * 1024 + 1)
    if len(raw) > 16 * 1024 * 1024:
        raise ValueError("M1 checkpoint exceeds 16 MiB experimental limit")
    document = json.loads(raw)
    if document.get("format") == "elliot-m0-v1":
        model = load_checkpoint(path)
        c = model.config
        if c.vocab_size != 256:
            raise ValueError("M1 byte evaluation requires vocab_size=256")
        return model, ModelSpec(hidden=c.hidden_dim, embedding=c.embedding_dim,
                                depth=c.recurrent_steps, window=c.window_size)
    if document.get("format") != "elliot-baseline-v1":
        raise ValueError("unknown experiment checkpoint")
    spec = ModelSpec(**document["spec"])
    if spec.family == "elliot":
        raise ValueError("Elliot must use its native checkpoint format")
    model = make_model(spec)
    expected = model.state_dict()
    if set(expected) != set(document["weights"]):
        raise ValueError("baseline checkpoint keys differ")
    tensors = {}
    for name, target in expected.items():
        record = document["weights"][name]
        if (not isinstance(record, dict) or set(record) != {"shape", "data"}
                or not isinstance(record["shape"], list)
                or any(type(x) is not int for x in record["shape"])
                or record["shape"] != list(target.shape)
                or not isinstance(record["data"], list) or len(record["data"]) != target.numel()):
            raise ValueError("invalid baseline tensor shape")
        if any(type(x) not in (int, float) or not math.isfinite(x) for x in record["data"]):
            raise ValueError("invalid baseline tensor values")
        tensor = torch.tensor(record["data"], dtype=target.dtype).reshape(target.shape)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("nonfinite baseline tensor")
        tensors[name] = tensor
    model.load_state_dict(tensors)
    return model, spec


def limited_chunks(corpus, split, length, max_targets):
    remaining = max_targets
    for doc in corpus.selected(split):
        for inputs, targets, first in document_chunks(doc, length):
            if remaining <= 0:
                return
            take = min(len(targets), remaining)
            yield inputs[:take], targets[:take], first
            remaining -= take


def summarize_loss(total_nats, targets):
    if targets <= 0 or not math.isfinite(total_nats):
        raise ValueError("loss requires positive target count and finite sum")
    mean = total_nats / targets
    return {"targets": targets, "loss_sum_nats": total_nats,
            "loss_nats_per_byte": mean, "bits_per_byte": mean / math.log(2)}


def language_loss(model, corpus, split, chunk=32, max_targets=512):
    state, total, count = None, 0.0, 0
    model.eval()
    with torch.inference_mode():
        for inputs, targets, first in limited_chunks(corpus, split, chunk, max_targets):
            if first:
                state = None
            # Aggregate one output at a time: evaluation memory does not grow with T.
            for token, target in zip(inputs, targets):
                logits, state = model.step(token, state)
                loss = F.cross_entropy(logits, torch.tensor([target]), reduction="sum")
                total += float(loss)
                count += 1
    return summarize_loss(total, count)


def train_model(model, corpus: Corpus, token_budget: int, chunk: int,
                seed: int, seconds: float, learning_rate=0.003):
    if token_budget < 1 or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("training budgets must be positive")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=0.0)
    examples = []
    for task in ("recall", "copy", "reverse", "arithmetic"):
        length = 8 if task == "recall" else 1 if task == "arithmetic" else 4
        examples.extend(task_examples(task, "train", 4, length, seed=0))
    items = list(corpus.selected("train")) + [e.prompt + e.answer + b"\n" for e in examples]
    rng, started = random.Random(seed), time.monotonic()
    count, updates, total = 0, 0, 0.0
    exposure = {"corpus_targets": 0, "synthetic_task_targets": 0}
    model.train()
    while count < token_budget:
        rng.shuffle(items)
        for item in items:
            if isinstance(item, bytes):
                pairs = ((list(item[i:i + chunk]), list(item[i + 1:i + chunk + 1]), i == 0)
                         for i in range(0, len(item) - 1, chunk))
                category = "synthetic_task_targets"
            else:
                pairs = document_chunks(item, chunk)
                category = "corpus_targets"
            state = None
            for inputs, targets, _ in pairs:
                if time.monotonic() - started > seconds:
                    raise TimeoutError("training elapsed-time budget exhausted")
                take = min(len(targets), token_budget - count)
                if not take:
                    break
                optimizer.zero_grad(set_to_none=True)
                logits, state = model(torch.tensor(inputs[:take]), state)
                loss = F.cross_entropy(logits.reshape(-1, 256), torch.tensor(targets[:take]))
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("nonfinite training loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                state = detach(state)
                total += float(loss.detach()) * take
                count += take
                exposure[category] += take
                updates += 1
            if count == token_budget:
                break
    model.eval()
    return {"training_targets": count, "optimizer_updates": updates,
            "elapsed_seconds": time.monotonic() - started, "exposure": exposure,
            "training_loss_nats": total / count, "seed": seed,
            "optimizer": "AdamW", "learning_rate": learning_rate, "weight_decay": 0.0,
            "chunk_length": chunk, "gradient_clip_norm": 1.0,
            "checkpoint_selection": "fixed budget final weights; no test-based selection",
            "task_training": {"generator_seed": 0, "examples_per_task": 4,
                              "lengths": {"recall": 8, "copy": 4, "reverse": 4, "arithmetic": 1}}}


def generate_answer(model, prompt: bytes, limit=32) -> bytes:
    """Autoregressive answer ending in newline, without teacher forcing."""
    state, result = None, bytearray()
    with torch.inference_mode():
        for token in prompt:
            logits, state = model.step(token, state)
        for _ in range(limit):
            token = int(logits[0].argmax())
            result.append(token)
            if token == 10:
                break
            logits, state = model.step(token, state)
    return bytes(result)


def wilson(successes, count):
    if count < 1 or not 0 <= successes <= count:
        raise ValueError("invalid accuracy count")
    p, z = successes / count, 1.959963984540054
    divisor = 1 + z * z / count
    center = (p + z * z / (2 * count)) / divisor
    radius = z * math.sqrt(p * (1 - p) / count + z * z / (4 * count * count)) / divisor
    return [max(0.0, center - radius), min(1.0, center + radius)]


def score_tasks(model, count=3, generation_limit=32):
    records = []
    model.eval()
    for task in ("recall", "copy", "reverse", "arithmetic"):
        lengths = (8, 48) if task == "recall" else (1, 2) if task == "arithmetic" else (4, 12)
        for index, length in enumerate(lengths):
            examples = task_examples(task, "test", count, length, seed=29)
            success = sum(generate_answer(model, e.prompt, generation_limit) == e.answer + b"\n"
                          for e in examples)
            records.append({"task": task, "regime": "seen_length" if index == 0 else "longer_length",
                            "length": length, "samples": count, "correct": success,
                            "accuracy": success / count, "wilson_95": wilson(success, count),
                            "generation_limit": generation_limit,
                            "examples_sha256": hashlib.sha256(b"\0".join(e.prompt + b"\0" + e.answer for e in examples)).hexdigest(),
                            "empty_answer_accuracy": 0.0,
                            "note": "Exact generated answer plus newline; no answer-length oracle or teacher forcing."})
    return records
