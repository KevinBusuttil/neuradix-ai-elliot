"""Small CPU-first training routines, with explicit truncated backpropagation."""

import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .model import ElliotConfig, ElliotModel


def _update(model: ElliotModel, optimizer, inputs, targets, state=None):
    optimizer.zero_grad(set_to_none=True)
    logits, state = model(inputs, state)
    loss = F.cross_entropy(logits.reshape(-1, model.config.vocab_size), targets.reshape(-1))
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("nonfinite training loss")
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.detach()), state.detach(), float(norm)


def train_smoke(steps: int = 80, seed: int = 7) -> tuple[ElliotModel, dict]:
    """Learn a repeated artificial byte cycle. This is a mechanics test only."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be positive")
    model = ElliotModel(ElliotConfig(), seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.015, weight_decay=0.0)
    pattern = list(b"abcde ")
    tokens = torch.tensor((pattern * 6)[:33], dtype=torch.long)
    inputs, targets = tokens[:-1], tokens[1:]
    with torch.inference_mode():
        initial = float(F.cross_entropy(model(inputs)[0], targets))
    started = time.perf_counter()
    grad_norm = 0.0
    for _ in range(steps):
        _, _, grad_norm = _update(model, optimizer, inputs, targets)
    model.eval()
    with torch.inference_mode():
        final = float(F.cross_entropy(model(inputs)[0], targets))
    report = {
        "task": "synthetic_cycle_overfit_smoke_only",
        "seed": seed, "optimizer_steps": steps, "training_tokens": steps * inputs.numel(),
        "initial_loss_nats": initial, "final_loss_nats": final,
        "loss_decreased": final < initial, "last_gradient_norm": grad_norm,
        "elapsed_seconds": time.perf_counter() - started,
        "parameter_count": model.config.parameter_count,
        "parameter_tensor_bytes": 4 * model.config.parameter_count,
        "persistent_state_tensor_bytes": model.config.state_bytes_per_sequence,
        "note": "Overfits one synthetic sequence; does not measure held-out language quality or reasoning.",
    }
    if not math.isfinite(final):
        raise RuntimeError("nonfinite final loss")
    return model, report


def train_text(path: str | Path, config: ElliotConfig, steps: int = 200,
               chunk_length: int = 32, learning_rate: float = 0.003,
               seed: int = 7) -> tuple[ElliotModel, dict]:
    """Stream a local byte corpus with state detached after every update.

    State resets at EOF; graph length never exceeds one chunk. This restricts
    the gradient horizon and is not unlimited-context training. The user must
    hold appropriate rights for any supplied corpus.
    """
    path = Path(path)
    if config.vocab_size != 256:
        raise ValueError("text training requires vocab_size=256")
    if type(steps) is not int or steps < 1 or type(chunk_length) is not int or chunk_length < 1:
        raise ValueError("steps and chunk_length must be positive integers")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if path.stat().st_size < 2:
        raise ValueError("text corpus needs at least two bytes")
    model = ElliotModel(config, seed=seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    state = None
    tokens_seen, first_loss, last_loss = 0, None, None
    started = time.perf_counter()
    with path.open("rb") as handle:
        previous = handle.read(1)
        for _ in range(steps):
            tail = handle.read(chunk_length)
            if not tail:
                handle.seek(0)
                previous = handle.read(1)
                tail = handle.read(chunk_length)
                state = None
            data = previous + tail
            previous = data[-1:]
            tokens = torch.tensor(list(data), dtype=torch.long)
            last_loss, state, _ = _update(model, optimizer, tokens[:-1], tokens[1:], state)
            tokens_seen += len(data) - 1
            if first_loss is None:
                first_loss = last_loss
    model.eval()
    return model, {
        "task": "local_byte_language_model_training", "seed": seed,
        "optimizer_steps": steps, "training_tokens": tokens_seen,
        "chunk_length": chunk_length, "first_chunk_loss_nats": first_loss,
        "last_chunk_loss_nats": last_loss,
        "elapsed_seconds": time.perf_counter() - started,
        "parameter_count": config.parameter_count,
        "note": "Chunk training losses are not held-out metrics; gradient state is detached each chunk.",
    }
