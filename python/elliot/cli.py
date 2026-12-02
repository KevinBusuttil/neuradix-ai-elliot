"""A small explicit CLI; checkpoints are newly initialized or locally trained."""

import argparse
import codecs
import json
from pathlib import Path
import sys

import torch

from .checkpoint import load_checkpoint, save_checkpoint
from .model import ElliotConfig, ElliotModel
from .training import train_smoke, train_text


def export_fixture(checkpoint: str | Path, output: str | Path) -> dict:
    """Create tiny random (UNTRAINED) weights and reference inference vectors."""
    config = ElliotConfig(vocab_size=16, embedding_dim=4, hidden_dim=6,
                          window_size=4, recurrent_steps=2)
    model = ElliotModel(config, seed=123).eval()
    save_checkpoint(model, checkpoint)
    tokens = [1, 5, 2, 8, 3, 1, 15, 0, 6, 9, 2, 14, 4]
    cases = []
    with torch.inference_mode():
        for depth in (1, 2, 4):
            state = model.initial_state()
            expected = []
            for token in tokens:
                logits, state = model.step(token, state, recurrent_steps=depth)
                expected.append({"token": token, "logits": logits[0].tolist(),
                                 "state": state.hidden[0].tolist()})
            cases.append({"recurrent_steps": depth, "expected": expected})
    fixture = {"format": "elliot-parity-v1", "checkpoint": Path(checkpoint).name,
               "tokens": tokens, "cases": cases}
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fixture, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return {"checkpoint": str(checkpoint), "fixture": str(output),
            "parameter_count": config.parameter_count, "cases": len(cases),
            "note": "Untrained deterministic conformance fixture; not a useful language model."}


def memory_report(model: ElliotModel) -> dict:
    return {"format": "elliot-m0-v1", "config": model.config.to_dict(),
            "parameter_count": model.config.parameter_count,
            "parameter_tensor_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "persistent_state_tensor_bytes": model.initial_state().tensor_bytes,
            "note": "Float32 tensor payload only; not process RSS, peak loading RAM, training memory, or temporary buffers."}


def generate(checkpoint: str, prompt: str, max_new_tokens: int = 64,
             steps: int | None = None) -> None:
    if max_new_tokens < 0:
        raise ValueError("max-new-tokens must be nonnegative")
    model = load_checkpoint(checkpoint).eval()
    model._steps(steps)
    if model.config.vocab_size != 256:
        raise ValueError("text generation requires vocab_size=256")
    data = prompt.encode("utf-8")
    if not data:
        raise ValueError("prompt must contain at least one UTF-8 byte")
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    sys.stdout.write(prompt)
    sys.stdout.flush()
    with torch.inference_mode():
        state = model.initial_state()
        for token in data:
            logits, state = model.step(token, state, steps)
        for index in range(max_new_tokens):
            token = int(logits[0].argmax())
            sys.stdout.write(decoder.decode(bytes([token])))
            sys.stdout.flush()
            if index + 1 < max_new_tokens:
                logits, state = model.step(token, state, steps)
    sys.stdout.write(decoder.decode(b"", final=True) + "\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Elliot M0 research prototype")
    sub = parser.add_subparsers(dest="command", required=True)
    smoke = sub.add_parser("train-smoke", help="overfit an artificial byte cycle; not a benchmark")
    smoke.add_argument("--output", type=Path, default=Path("artifacts/smoke.json"))
    smoke.add_argument("--steps", type=int, default=80)
    smoke.add_argument("--seed", type=int, default=7)
    smoke.add_argument("--report", type=Path)
    train = sub.add_parser("train-text", help="train from scratch on a local byte corpus")
    train.add_argument("--input", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--config", type=Path)
    train.add_argument("--steps", type=int, default=200)
    train.add_argument("--chunk-length", type=int, default=32)
    train.add_argument("--learning-rate", type=float, default=0.003)
    train.add_argument("--seed", type=int, default=7)
    fixture = sub.add_parser("export-fixture", help="export tiny untrained cross-language reference")
    fixture.add_argument("--checkpoint", type=Path, required=True)
    fixture.add_argument("--output", type=Path, required=True)
    inspect = sub.add_parser("inspect", help="report tensor payload counts (not total RAM)")
    inspect.add_argument("checkpoint")
    gen = sub.add_parser("generate", help="stream greedy byte generation")
    gen.add_argument("checkpoint")
    gen.add_argument("--prompt", required=True)
    gen.add_argument("--max-new-tokens", type=int, default=64)
    gen.add_argument("--steps", type=int)
    args = parser.parse_args(argv)
    # Tiny sequential matrices are slower with a large thread pool.
    torch.set_num_threads(1)
    try:
        if args.command == "train-smoke":
            model, result = train_smoke(args.steps, args.seed)
            save_checkpoint(model, args.output)
            if args.report:
                args.report.parent.mkdir(parents=True, exist_ok=True)
                args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        elif args.command == "train-text":
            config = (ElliotConfig.from_dict(json.loads(args.config.read_text(encoding="utf-8")))
                      if args.config else ElliotConfig())
            model, result = train_text(args.input, config, args.steps, args.chunk_length,
                                       args.learning_rate, args.seed)
            save_checkpoint(model, args.output)
        elif args.command == "export-fixture":
            result = export_fixture(args.checkpoint, args.output)
        elif args.command == "inspect":
            result = memory_report(load_checkpoint(args.checkpoint))
        else:
            generate(args.checkpoint, args.prompt, args.max_new_tokens, args.steps)
            return
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(2, f"elliot: {error}\n")
