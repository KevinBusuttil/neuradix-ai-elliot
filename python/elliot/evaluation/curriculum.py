"""Bounded task curricula, answer-only supervision and interpreted code exercises.

Generated expressions are parsed and interpreted over a tiny arithmetic grammar.
They are never passed to eval, exec, a shell, or an external Python process.
"""

import ast
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import math
import random

import torch
from torch.nn import functional as F

from .data import assigned_split, task_examples
from .engine import generate_answer, wilson
from .models import dense_macs_per_token
from .sampling import forward_matrix_macs, training_windows


TASKS = ("copy", "reverse", "recall", "arithmetic", "code_affine")
CODE_INPUTS = (-11, -7, -3, 0, 1, 2, 7, 13)


def bounded_int(value, low, high):
    return type(value) is int and low <= value <= high


def validate_curriculum(c):
    keys = {"format", "seed", "train_examples_per_length", "evaluation_examples_per_length",
            "tasks", "task_sequences_per_corpus_window", "generation_limit"}
    if not isinstance(c, dict) or set(c) != keys or c["format"] != "elliot-curriculum-v1":
        raise ValueError("expected complete elliot-curriculum-v1 configuration")
    for key, low, high in (("seed", 0, 2**31 - 1), ("train_examples_per_length", 1, 128),
                           ("evaluation_examples_per_length", 1, 32),
                           ("task_sequences_per_corpus_window", 0, 16), ("generation_limit", 16, 256)):
        if not bounded_int(c[key], low, high):
            raise ValueError(f"invalid curriculum {key}")
    if not isinstance(c["tasks"], list) or not 1 <= len(c["tasks"]) <= len(TASKS):
        raise ValueError("provide 1..5 curriculum tasks")
    names, train_groups, eval_groups = set(), 0, 0
    for task in c["tasks"]:
        if not isinstance(task, dict) or set(task) != {"name", "train_lengths", "extrapolation_lengths"}:
            raise ValueError("invalid task specification")
        name = task["name"]
        if name not in TASKS or name in names:
            raise ValueError("invalid or duplicate curriculum task")
        names.add(name)
        upper = 4 if name == "arithmetic" else 2 if name == "code_affine" else 96
        for field in ("train_lengths", "extrapolation_lengths"):
            values = task[field]
            if (not isinstance(values, list) or not 1 <= len(values) <= 3
                    or any(not bounded_int(x, 1, upper) for x in values)
                    or sorted(set(values)) != values):
                raise ValueError("invalid curriculum difficulty lengths")
        if min(task["extrapolation_lengths"]) <= max(task["train_lengths"]):
            raise ValueError("extrapolation must be harder than every training length")
        if name == "code_affine" and (task["train_lengths"] != [1] or task["extrapolation_lengths"] != [2]):
            raise ValueError("code_affine uses coefficient ranges 1 and 2")
        longest_answer = (max(task["extrapolation_lengths"]) if name in ("copy", "reverse")
                          else 12 if name == "code_affine" else 6)
        if c["generation_limit"] < longest_answer + 1:
            raise ValueError("generation limit cannot hold the longest expected answer")
        train_groups += len(task["train_lengths"])
        eval_groups += len(task["train_lengths"]) + len(task["extrapolation_lengths"])
    if train_groups * c["train_examples_per_length"] + 2 * eval_groups * c["evaluation_examples_per_length"] > 2048:
        raise ValueError("curriculum exceeds 2048 total examples")
    return c


@dataclass(frozen=True)
class TaskCase:
    task: str
    length: int
    regime: str
    prompt: bytes
    answer: bytes
    coefficients: tuple = ()

    @property
    def identity(self):
        return hashlib.sha256(self.prompt + b"\0" + self.answer).hexdigest()


def code_examples(split, count, difficulty, seed):
    """Formula translation with coefficient-pair splits, independent of wording."""
    rng = random.Random(f"code_affine:{split}:{difficulty}:{seed}")
    pairs = ([(a, b) for a in range(1, 10) for b in range(20)] if difficulty == 1 else
             [(a, b) for a in range(10, 100) for b in range(20, 100)])
    rng.shuffle(pairs)
    result = []
    for a, b in pairs:
        if assigned_split(f"code_affine:{a}:{b}", 0) != split:
            continue
        prompt = f"python: multiply x by {a}, then add {b}\nreturn ".encode()
        result.append(TaskCase("code_affine", difficulty, "in_distribution" if difficulty == 1 else "extrapolation",
                               prompt, f"x*{a}+{b}".encode(), (a, b)))
        if len(result) == count:
            return result
    raise ValueError("not enough distinct code coefficient pairs for requested split/count")


@lru_cache(maxsize=8)
def _banks(serialized):
    c = validate_curriculum(json.loads(serialized))
    banks = {}
    for split in ("train", "validation", "test"):
        cases = []
        count = c["train_examples_per_length"] if split == "train" else c["evaluation_examples_per_length"]
        for task in c["tasks"]:
            lengths = [(n, "in_distribution") for n in task["train_lengths"]]
            if split != "train":
                lengths += [(n, "extrapolation") for n in task["extrapolation_lengths"]]
            for length, regime in lengths:
                if task["name"] == "code_affine":
                    cases.extend(code_examples(split, count, length, c["seed"]))
                else:
                    cases.extend(TaskCase(e.task, length, regime, e.prompt, e.answer)
                                 for e in task_examples(task["name"], split, count, length, c["seed"]))
        banks[split] = tuple(cases)
    prompt_sets = [{x.prompt for x in banks[s]} for s in banks]
    if any(prompt_sets[i] & prompt_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("curriculum prompt leakage across splits")
    return banks


def task_banks(c):
    return _banks(json.dumps(c, sort_keys=True))


def bank_metadata(c):
    groups = []
    for split, cases in task_banks(c).items():
        grouped = defaultdict(list)
        for case in cases:
            grouped[(case.task, case.length, case.regime)].append(case)
        for (task, length, regime), examples in grouped.items():
            groups.append({"split": split, "task": task, "length": length, "regime": regime,
                           "examples": len(examples), "sha256": hashlib.sha256(
                               "\n".join(e.identity for e in examples).encode()).hexdigest()})
    return {"format": "elliot-task-bank-v1", "groups": groups,
            "sha256": hashlib.sha256(json.dumps(groups, sort_keys=True).encode()).hexdigest(),
            "source": "project-authored deterministic synthetic generators; no external data",
            "split_rule": "prompt identity for byte tasks; coefficient-pair identity for code; independent of sampling seed",
            "code_check": "bounded arithmetic AST interpreter, 8 fixed inputs; no eval/exec; formula microtask only"}


@dataclass(frozen=True)
class TaskSpan:
    case: TaskCase
    targets: int
    document: object = None

    @property
    def supervision_start(self):
        return len(self.case.prompt) - 1

    def read(self):
        return (self.case.prompt + self.case.answer + b"\n")[:self.targets + 1]

    def identity(self):
        return ["task", self.case.identity, self.targets, self.supervision_start]

    @property
    def complete(self):
        return self.targets == len(self.case.prompt) + len(self.case.answer)


def training_spans(corpus, budget, sequence_targets, seed, c):
    """Prefix-stable stream; ALL prompt inputs count toward the byte/compute budget."""
    if not bounded_int(budget, 1, 1000000):
        raise ValueError("invalid mixed training budget")
    items = list(task_banks(c)["train"])
    rng = random.Random(f"task-order:{seed}:{c['seed']}")
    rng.shuffle(items)
    index, remaining = 0, budget
    for window in training_windows(corpus, 1000000, sequence_targets, seed):
        take = min(remaining, window.targets)
        yield type(window)(window.document, window.offset, take)
        remaining -= take
        if not remaining:
            return
        for _ in range(c["task_sequences_per_corpus_window"]):
            if index == len(items):
                rng.shuffle(items)
                index = 0
            case = items[index]
            index += 1
            take = min(remaining, len(case.prompt) + len(case.answer))
            yield TaskSpan(case, take)
            remaining -= take
            if not remaining:
                return


def matrix_proxy(spec, corpus, budget, sequence_targets, seed, c):
    return 3 * sum(forward_matrix_macs(spec, span.targets)
                   for span in training_spans(corpus, budget, sequence_targets, seed, c))


def match_budget(spec, corpus, reference_proxy, sequence_targets, seed, c):
    low, high = 0, min(1000000, reference_proxy // (3 * dense_macs_per_token(spec)))
    while low < high:
        middle = (low + high + 1) // 2
        if matrix_proxy(spec, corpus, middle, sequence_targets, seed, c) <= reference_proxy:
            low = middle
        else:
            high = middle - 1
    if not low:
        raise ValueError("mixed compute proxy cannot fit one input")
    return low


def answer_loss(logits, targets, supervision_start, offset):
    """Mask prompt labels, retaining causal prompt gradients within this chunk."""
    start = max(0, supervision_start - offset)
    if start >= len(targets):
        return None, 0
    return F.cross_entropy(logits.reshape(-1, 256)[start:], targets[start:]), len(targets) - start


def interpret_expression(source, x):
    if not isinstance(source, bytes) or len(source) > 256 or not source.endswith(b"\n"):
        raise ValueError("expression needs a bounded newline-terminated answer")
    try:
        tree = ast.parse(source[:-1].decode("ascii").strip(), mode="eval")
    except (SyntaxError, UnicodeError, ValueError, RecursionError) as error:
        raise ValueError("invalid arithmetic expression") from error
    if sum(1 for _ in ast.walk(tree)) > 31:
        raise ValueError("expression exceeds node budget")

    def visit(node, depth=0):
        if depth > 8:
            raise ValueError("expression exceeds depth budget")
        if isinstance(node, ast.Name) and node.id == "x":
            value = x
        elif isinstance(node, ast.Constant) and type(node.value) is int and abs(node.value) <= 999:
            value = node.value
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand, depth + 1) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult)):
            left, right = visit(node.left, depth + 1), visit(node.right, depth + 1)
            value = left + right if isinstance(node.op, ast.Add) else left - right if isinstance(node.op, ast.Sub) else left * right
        else:
            raise ValueError("expression outside allowed integer arithmetic grammar")
        if abs(value) > 1000000:
            raise ValueError("arithmetic magnitude limit exceeded")
        return value

    return visit(tree.body)


def functional_correct(case, generated):
    if case.task != "code_affine":
        return None
    a, b = case.coefficients
    try:
        return all(interpret_expression(generated, x) == a * x + b for x in CODE_INPUTS)
    except ValueError:
        return False


def score_curriculum(model, c, split):
    if split not in ("validation", "test"):
        raise ValueError("curriculum scoring requires a held-out split")
    grouped = defaultdict(list)
    previous_mode = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for case in task_banks(c)[split]:
                # Teacher-forced answer loss is diagnostic; generation uses a new state.
                data = case.prompt + case.answer + b"\n"
                total, count, state = 0.0, 0, None
                for index, token in enumerate(data[:-1]):
                    logits, state = model.step(token, state)
                    if index >= len(case.prompt) - 1:
                        total += float(F.cross_entropy(logits, torch.tensor([data[index + 1]])))
                        count += 1
                generated = generate_answer(model, case.prompt, c["generation_limit"])
                exact = generated == case.answer + b"\n"
                functional = functional_correct(case, generated)
                grouped[(case.task, case.length, case.regime)].append({
                    "id": case.identity, "prompt": case.prompt.decode("ascii"),
                    "expected": (case.answer + b"\n").decode("ascii"), "generated_hex": generated.hex(),
                    "exact_correct": exact, "functional_correct": functional,
                    "answer_loss_sum_nats": total, "answer_targets": count})
    finally:
        model.train(previous_mode)
    result = []
    for (task, length, regime), rows in grouped.items():
        correct = sum(r["functional_correct"] if task == "code_affine" else r["exact_correct"] for r in rows)
        count = sum(r["answer_targets"] for r in rows)
        result.append({"task": task, "length": length, "regime": regime, "samples": len(rows),
                       "correct": correct, "accuracy": correct / len(rows), "wilson_95": wilson(correct, len(rows)),
                       "metric": "functional_on_8_inputs" if task == "code_affine" else "exact_answer_with_newline",
                       "exact_correct": sum(r["exact_correct"] for r in rows),
                       "answer_targets": count,
                       "answer_bits_per_byte": sum(r["answer_loss_sum_nats"] for r in rows) / count / math.log(2),
                       "generation_limit": c["generation_limit"], "examples": rows})
    return result
