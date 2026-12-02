"""Check Rust/Python trajectories against the shared numerical contract.

Default: verify both implementations against the committed, untrained fixture.
--checkpoint: compare the implementations using another exported checkpoint
(for example, the locally trained smoke model). This is a correctness test.
"""

import argparse
import json
import math
from pathlib import Path
import queue
import subprocess
import sys
import threading

import torch

from elliot.checkpoint import load_checkpoint

ROOT = Path(__file__).resolve().parents[1]
ATOL = 1e-5
RTOL = 1e-4


def compare(actual, expected, label):
    if len(actual) != len(expected):
        raise AssertionError(f"{label}: length {len(actual)} != {len(expected)}")
    maximum = 0.0
    for index, (a, e) in enumerate(zip(actual, expected)):
        if not math.isfinite(a) or not math.isfinite(e):
            raise AssertionError(f"{label}[{index}]: nonfinite value")
        error = abs(a - e)
        maximum = max(maximum, error)
        if error > ATOL + RTOL * abs(e):
            raise AssertionError(f"{label}[{index}]: {a} != {e} (error {error})")
    return maximum


def check_interactive_stream(binary, checkpoint, token):
    """One response must arrive while stdin remains open (no EOF dependency)."""
    process = subprocess.Popen([str(binary.resolve()), "infer", str(checkpoint)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.PIPE, text=True, bufsize=1)
    messages = queue.Queue()
    reader = threading.Thread(target=lambda: messages.put(process.stdout.readline()), daemon=True)
    reader.start()
    try:
        process.stdin.write(f"{token}\n")
        process.stdin.flush()
        try:
            line = messages.get(timeout=10)
        except queue.Empty as error:
            raise AssertionError("Rust did not emit a token result before stdin EOF") from error
        record = json.loads(line)
        if record["token"] != token:
            raise AssertionError("interactive stream returned a different token")
        process.stdin.close()
        process.wait(timeout=10)
        if process.returncode:
            raise AssertionError(process.stderr.read())
    finally:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
        reader.join(timeout=1)
        for handle in (process.stdin, process.stdout, process.stderr):
            handle.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, default=ROOT / "fixtures/parity.json")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--rust-binary", type=Path,
                        default=ROOT / ("target/debug/elliot-runtime.exe" if sys.platform == "win32"
                                        else "target/debug/elliot-runtime"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.checkpoint:
        checkpoint = args.checkpoint.resolve()
        model = load_checkpoint(checkpoint).eval()
        tokens = [(i * 11 + 7) % model.config.vocab_size
                  for i in range(2 * model.config.window_size + 3)]
        cases = [{"recurrent_steps": r} for r in (1, 2, 4)]
        mode = "supplied_checkpoint"
    else:
        fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
        if fixture["format"] != "elliot-parity-v1":
            raise ValueError("unsupported fixture version")
        checkpoint = (args.fixture.parent / fixture["checkpoint"]).resolve()
        model = load_checkpoint(checkpoint).eval()
        tokens, cases = fixture["tokens"], fixture["cases"]
        mode = "committed_untrained_fixture"
    if len(tokens) <= model.config.window_size:
        raise ValueError("parity trajectory must exercise window eviction")
    if not args.rust_binary.is_file():
        raise FileNotFoundError("Rust binary missing; run cargo build --workspace first")

    summaries = []
    with torch.inference_mode():
        for case in cases:
            depth = case["recurrent_steps"]
            process = subprocess.run(
                [str(args.rust_binary.resolve()), "infer", str(checkpoint),
                 "--steps", str(depth), *(str(token) for token in tokens)],
                capture_output=True, text=True, check=True, timeout=60)
            rust = [json.loads(line) for line in process.stdout.splitlines() if line.strip()]
            if len(rust) != len(tokens):
                raise AssertionError("Rust output count differs from consumed token count")
            if "expected" in case and len(case["expected"]) != len(tokens):
                raise AssertionError("fixture output count differs from consumed token count")
            state = model.initial_state()
            maximum = 0.0
            for index, token in enumerate(tokens):
                logits, state = model.step(token, state, recurrent_steps=depth)
                expected = {"token": token, "logits": logits[0].tolist(),
                            "state": state.hidden[0].tolist()}
                if rust[index]["token"] != token:
                    raise AssertionError(f"token mismatch at index {index}")
                for field in ("logits", "state"):
                    maximum = max(maximum, compare(
                        rust[index][field], expected[field], f"R={depth}, token={index}, {field}"))
                    if "expected" in case:
                        golden = case["expected"][index]
                        if golden["token"] != token:
                            raise AssertionError("fixture token mismatch")
                        compare(expected[field], golden[field], f"Python fixture {field}")
                        compare(rust[index][field], golden[field], f"Rust fixture {field}")
            summaries.append({"recurrent_steps": depth, "tokens": len(tokens),
                              "maximum_absolute_difference": maximum})
    check_interactive_stream(args.rust_binary, checkpoint, tokens[0])
    print(json.dumps({"status": "passed", "mode": mode, "atol": ATOL, "rtol": RTOL,
                      "cases": summaries, "interactive_stream_before_eof": "passed",
                      "note": "Numerical conformance only; no language or reasoning quality assessment."}, indent=2))


if __name__ == "__main__":
    main()
