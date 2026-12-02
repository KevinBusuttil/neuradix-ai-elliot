"""Deterministic bounded windows and transparent document/domain coverage."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import random

import torch
from torch.nn import functional as F

from .engine import summarize_loss
from .models import dense_macs_per_token


@dataclass(frozen=True)
class Window:
    document: object
    offset: int
    targets: int
    warmup: int = 0

    def identity(self):
        return [self.document.identifier, self.offset, self.targets, self.warmup]

    def read(self):
        if self.document.path.stat().st_size != self.document.size:
            raise ValueError("document changed while reading window")
        with self.document.path.open("rb") as handle:
            handle.seek(self.offset - self.warmup)
            data = handle.read(self.warmup + self.targets + 1)
        if len(data) != self.warmup + self.targets + 1:
            raise ValueError("short document window")
        return data


def training_windows(corpus, targets, sequence_targets, seed):
    """One random bounded span per shuffled document per round, corpus only.

    Choose offsets using the full span before truncating to the remaining budget,
    so larger target budgets extend the same per-seed input stream.
    """
    if not 1 <= targets <= 1000000 or not 1 <= sequence_targets <= 4096:
        raise ValueError("invalid training window budget")
    documents = list(corpus.selected("train"))
    rng = random.Random(seed)
    remaining = targets
    while remaining:
        rng.shuffle(documents)
        for doc in documents:
            length = min(sequence_targets, doc.size - 1)
            offset = rng.randrange(doc.size - length)
            take = min(length, remaining)
            yield Window(doc, offset, take)
            remaining -= take
            if not remaining:
                return


def evaluation_windows(corpus, split, targets=128, windows=4, warmup=32, seed=29):
    """Nonoverlapping scored spans in evenly divided regions of EVERY document."""
    if split not in ("validation", "test"):
        raise ValueError("evaluation requires a held-out split")
    if not 1 <= targets <= 512 or not 1 <= windows <= 16 or not 0 <= warmup <= 512:
        raise ValueError("invalid evaluation window limits")
    result = []
    for doc in corpus.selected(split):
        available = doc.size - 1
        count = min(windows, max(1, available // targets))
        rng = random.Random(f"{seed}:{doc.sha256}:{split}")
        for index in range(count):
            low, high = index * available // count, (index + 1) * available // count
            length = min(targets, high - low)
            offset = rng.randrange(low, high - length + 1)
            result.append(Window(doc, offset, length, min(offset, warmup)))
    if sum(w.targets + w.warmup for w in result) > 262144:
        raise ValueError("evaluation exceeds 262144 input-byte budget per split")
    return result


def window_identity(windows):
    return hashlib.sha256(json.dumps([w.identity() for w in windows], separators=(",", ":")).encode()).hexdigest()


def forward_matrix_macs(spec, targets, position=0):
    """Linear-map and attention matrix MACs; not all operations or backward work."""
    linear = targets * dense_macs_per_token(spec)
    if spec.family == "gru":
        return linear
    cap = spec.window if spec.family == "elliot" else spec.context
    growing = max(0, min(targets, cap - position))
    history_sum = growing * (2 * position + growing + 1) // 2 + (targets - growing) * cap
    return linear + 2 * spec.hidden * history_sum


def training_matrix_proxy(spec, corpus, targets, sequence_targets, seed):
    return 3 * sum(forward_matrix_macs(spec, w.targets)
                   for w in training_windows(corpus, targets, sequence_targets, seed))


def match_matrix_budget(spec, corpus, reference_proxy, sequence_targets, seed):
    low, high = 0, min(1000000, reference_proxy // (3 * dense_macs_per_token(spec)))
    while low < high:
        middle = (low + high + 1) // 2
        cost = training_matrix_proxy(spec, corpus, middle, sequence_targets, seed)
        if cost <= reference_proxy:
            low = middle
        else:
            high = middle - 1
    if low < 1:
        raise ValueError("compute proxy budget cannot fit one target")
    return low


def fit_unigram(corpus):
    """A Laplace-smoothed byte-frequency reference, fit only on TRAIN documents.

    This cheap reference reads ALL train bytes, unlike budgeted neural training.
    It is not a matched-compute competitor.
    """
    counts = [1] * 256
    for doc in corpus.selected("train"):
        with doc.path.open("rb") as handle:
            while data := handle.read(65536):
                for token, count in Counter(data).items():
                    counts[token] += count
    total = sum(counts)
    return {"counts": counts, "training_bytes": total - 256, "smoothing_alpha": 1,
            "log_probabilities": [math.log(n / total) for n in counts]}


def score_windows(model, windows, unigram):
    if not windows:
        raise ValueError("empty evaluation plan")
    by_document = {}
    previous_mode = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for window in windows:
                data, state = window.read(), None
                row = by_document.setdefault(window.document.identifier,
                    {"id": window.document.identifier, "domain": window.document.domain,
                     "available_targets": window.document.size - 1, "targets": 0,
                     "loss_sum_nats": 0.0, "unigram_loss_sum_nats": 0.0, "windows": 0})
                for index, token in enumerate(data[:-1]):
                    logits, state = model.step(token, state)
                    if index < window.warmup:
                        continue
                    target = data[index + 1]
                    row["loss_sum_nats"] += float(F.cross_entropy(logits, torch.tensor([target]), reduction="sum"))
                    row["unigram_loss_sum_nats"] -= unigram["log_probabilities"][target]
                    row["targets"] += 1
                row["windows"] += 1
    finally:
        model.train(previous_mode)

    def aggregate(rows):
        count = sum(r["targets"] for r in rows)
        result = summarize_loss(sum(r["loss_sum_nats"] for r in rows), count)
        result["unigram_bits_per_byte"] = sum(r["unigram_loss_sum_nats"] for r in rows) / count / math.log(2)
        result["available_targets"] = sum(r["available_targets"] for r in rows)
        result["coverage_fraction"] = count / result["available_targets"]
        result["documents"] = len(rows)
        return result

    rows = list(by_document.values())
    domains = defaultdict(list)
    for row in rows:
        domains[row["domain"]].append(row)
        row["bits_per_byte"] = row["loss_sum_nats"] / row["targets"] / math.log(2)
    return {**aggregate(rows), "by_domain": {name: aggregate(group) for name, group in sorted(domains.items())},
            "by_document": rows, "window_plan_sha256": window_identity(windows),
            "warmup_input_bytes": sum(w.warmup for w in windows),
            "reset_policy": "reset at each sampled window; warmup context is consumed but not scored",
            "uniform_reference_bits_per_byte": 8.0}
