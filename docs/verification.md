# M0 verification record

Date: 1 December 2026. Scope: mechanics and trainability of a tiny experimental
model, not language/reasoning quality or a hardware performance benchmark.

## Environment

- Linux x86_64 CPU; Python 3.12.14; PyTorch 2.15.0+cpu.
- Rust/Cargo stable 1.100.1, with the committed Cargo.lock.
- One PyTorch thread for the small reference runs; float32 weights and state.
- No external corpus, pretrained weights or paid training service used.

## Checks

| Check | Result |
| --- | --- |
| Python unittest suite | 12 passed |
| Rust unit tests | 4 passed |
| Rust build and formatting | Passed |
| Shared untrained fixture, R=1/2/4, 13 tokens each | Passed |
| Locally trained checkpoint, R=1/2/4, 35 tokens each | Passed |
| Finite nonzero gradients reach all trainable tensors | Passed |
| Python state payload invariant over 257 tokens | Passed |
| Rust state payload invariant over 1,000 tokens | Passed |
| State reset, independent sessions, causal/streamed/chunked agreement | Passed |
| Strict checkpoint shape/version/value validation and duplicate-key rejection | Passed |

The maximum observed absolute Python/Rust difference across logits and hidden
state was approximately `4.02e-7` for the committed untrained fixture and
`3.79e-6` for the trained checkpoint. All comparisons used `atol=1e-5`,
`rtol=1e-4`. These are observations on this environment, not universal error
bounds. Changing depth at inference was used to check implementation agreement;
this does not show that additional depth improves model quality.

## Training smoke

The default 12,096-parameter model trained for 80 optimizer steps on one repeated
artificial byte sequence, consuming 2,560 synthetic token updates. Loss on that
same sequence fell from approximately **5.772404 to 0.00005540 nats per byte**.
Greedy output after the prompt `abc` followed the trained `abcde ` cycle.

This is deliberate overfitting. It demonstrates a functioning gradient, optimizer,
checkpoint and inference path; it says nothing about held-out language quality,
generalization, useful reasoning, or frontier-model equivalence.

The 48,384-byte weight payload and 4,224-byte per-sequence state payload are
analytical float32 tensor counts. **Process peak RAM, accelerator RAM, throughput
and quality-versus-memory comparisons have not been benchmarked.** Training
retains intermediate activations and is not covered by the fixed-state claim.

## Reproduce

```bash
python -m unittest discover -s python/tests -v
cargo fmt --all -- --check
cargo test --workspace --locked
cargo build --workspace --locked
python scripts/check_parity.py
python -m elliot train-smoke --steps 80 --output artifacts/smoke.json --report artifacts/smoke-report.json
python scripts/check_parity.py --checkpoint artifacts/smoke.json
```

The parity script also requires interactive Rust output to arrive before stdin
closes. GitHub Actions runs the unit suites, shared vectors, and freshly trained
checkpoint parity. Check the actual run status; this local record is not a claim
that any particular hosted run has already passed.

Next: the [M1 evaluation harness](roadmap.md) and its
[experimental controls](evaluation.md).
