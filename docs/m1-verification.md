# M1 verification — 2 December 2026

The M1 engineering harness passed its local correctness and end-to-end gates.
A three-seed miniature comparison completed **30/30 runs**, including 60 fresh
inference workers, in about 180 seconds. This is a mechanics study on authored
fixture data. It does **not** establish useful language/reasoning capability,
an overall efficiency advantage, or achievement of the 8–16 GB deployment goal.

## Reproducible source

- Published implementation: [`73b3f6f`](https://github.com/KevinBusuttil/neuradix-ai-elliot/commit/73b3f6f9d35ff7326211e1a318eea30036d8da94).
- Original clean local experimental commit: `3ccb02c71e19eabfb0e93d540f8f233aa8fd6cca`.
- Both commits have Git tree `618ef8ce1358def87bdf3ffed6546b6f5ac4135e`.
- Recorded worktree SHA-256: `486594028e1c2b84799f0adad13bc889e63d776a22286c46d7286cc07ebfd75b`.

Publication recreated commit metadata; the full source trees were checked to be
identical. Use the published implementation commit to reproduce the experiment.
The original run identity is preserved without rewriting it. This verification
note and the result summary are added in a subsequent documentation commit.

[The small machine-readable summary](results/m1-miniature-2026-12-02.json) retains
all 30 individual scores, seeds, budgets, exposures, checkpoint hashes, task
counts/uncertainty, measurement medians, resource observations, environment and
corpus identity. It also records the original JSONL file hash. Generated
checkpoints and full records remain outside source control; the summary is not a
replacement for every raw timing repetition. Reproduction regenerates those files.

```bash
python -m elliot.evaluation run --profile comparison \
  --output artifacts/m1-comparison --steps 12 --chunk 16 \
  --eval-targets 128 --task-samples 3 --lengths 32 128 \
  --repeats 3 --total-seconds 900
```

This used Python 3.12.16, PyTorch 2.15.0+cpu, Linux x86-64, float32 and one PyTorch
thread on an AMD EPYC 9V74 host. It did not use an accelerator or test a user's
8–16 GB desktop. See [M1 usage](m1-evaluation.md) for installing dependencies,
all commands, manifest format and exact measurement definitions.

## Correctness evidence

| Check | Observed result |
| --- | --- |
| Python suite | 27 tests passed, including original M0 tests and 15 new evaluation regressions |
| Throughput metric refinement | Both affected CLI integration tests passed again after separating post-first-byte throughput; all 30 comparison runs used the final metric code |
| Rust suite and formatting | 4 tests passed; workspace build and rustfmt checks passed |
| Untrained fixture parity | R=1/2/4 passed; maximum absolute difference about 4.02e-7 |
| M0-trained checkpoint parity | R=1/2/4 passed; maximum absolute difference about 3.78e-6 |
| New M1-pipeline checkpoint parity | R=1/2/4 passed; maximum absolute difference about 5.16e-7; interactive output before EOF passed |
| Controlled comparison | All 30 training/scoring runs and 60 fresh inference workers succeeded |
| GitHub Actions | [Implementation commit CI](https://github.com/KevinBusuttil/neuradix-ai-elliot/actions/runs/46953440040) completed successfully |

Parity uses `atol=1e-5`, `rtol=1e-4` and checks logits and recurrent state.
The M1 parity checkpoint was `parameters-elliot-r2-seed7.json`. Elliot's original
model equations, checkpoint code, model-format contract and Rust implementation
have no changes in this milestone. CI also runs an offline five-model M1 smoke
and numerical parity on a newly exported checkpoint.

## Observed miniature results

Each row aggregates seeds 7, 11 and 19. Lower bits/byte is better. Validation and
test each scored only 128 targets, so only a prefix of one tiny fixture document
per split was covered. Parameters are approximately matched at 11,752–12,096;
models differ in state/context capacity. All final weights were selected by a
fixed training budget, with no test-based checkpoint selection or tuning.

The `parameters` family used 192 training targets per model. The
`linear_compute_proxy` family used 224/192/149/378/384 targets for Elliot
R=1/R=2/R=4/GRU/Transformer. It matches only a dense-linear approximation, **not
full training FLOPs or wall time**. Data exposure changes with that proxy budget.

| Budget | Model | Test bits/byte mean ± sample SD | Inference peak RSS MiB range | Warm response median ms |
| --- | --- | --- | --- | --- |
| linear_compute_proxy | elliot-r1 | 7.2926 ± 0.4599 | 225.54–225.67 | 14.672 |
| linear_compute_proxy | elliot-r2 | 7.4930 ± 0.3330 | 225.53–225.66 | 16.536 |
| linear_compute_proxy | elliot-r4 | 7.7951 ± 0.1828 | 225.55–225.64 | 20.044 |
| linear_compute_proxy | gru | 7.1908 ± 0.0169 | 224.64–224.66 | 3.773 |
| linear_compute_proxy | transformer | 7.2600 ± 0.1783 | 229.52–229.60 | 16.035 |
| parameters | elliot-r1 | 7.4761 ± 0.4062 | 225.53–225.73 | 14.970 |
| parameters | elliot-r2 | 7.4930 ± 0.3330 | 225.56–225.72 | 17.107 |
| parameters | elliot-r4 | 7.5259 ± 0.2271 | 225.54–225.62 | 22.659 |
| parameters | gru | 7.7693 ± 0.0392 | 224.62–224.66 | 3.845 |
| parameters | transformer | 7.8587 ± 0.1044 | 229.52–229.61 | 14.931 |

RSS is the larger of the worker OS lifetime high-water and parent-sampled peak,
including Python/PyTorch runtime and checkpoint loading. The ranges cover both
32- and 128-byte prompts. They exclude the controller, OS file cache and unrelated
applications. Warm response timings cover 128 prompt bytes plus eight generated
bytes, exclude startup/loading/terminal rendering, and are medians of nine timing
repetitions per row. They do not measure conversational response time or tail
latency. Training high-water RSS ranged from about 303.36 to 307.17 MiB across runs.

Persistent numeric state was 4,224 bytes for every Elliot depth at both measured
lengths, 80 bytes for the GRU, and 4,992 / 16,384 bytes for the Transformer at the
short/long conditions. This illustrates why tensor state alone cannot stand in
for total process RAM: interpreter/runtime memory dominates this tiny experiment.

All models scored **0/3 exact answers in every task and difficulty condition**:
recall, copying, reversal and addition, at both seen and longer/harder lengths.
That is 0/24 per run and 0/720 across all model-run trials, reusing the same test
cases; it is not 720 independent examples. Each individual 0/3 Wilson 95% interval
extends to about 56%, so these counts do not provide a precise accuracy estimate.
Training exposure was extremely small; parameter-budget runs saw 83/115/145
corpus targets and 109/77/47 synthetic targets for seeds 7/11/19 respectively.

## Interpretation and next gate

The plumbing works, and this result establishes a reproducible baseline. Elliot
had lower mean byte loss in the equal-exposure fixture runs, while the GRU was
faster in this token-wise reference implementation and had lower mean loss under
the approximate-compute budget. Seed variation, differing exposure/context,
minimal training and the repetitive fixture prevent an architectural conclusion.
More recurrent steps did not show a reliable benefit here. No model demonstrated
algorithmic competence under these budgets.

Proceed with a representative, documented corpus and a larger predeclared small
training study, preserving the baselines and reporting all outcomes. Improve
compute accounting and data coverage, then evaluate broader language/coding tasks
and actual target hardware before increasing scale or adopting adaptive depth.
No frontier equivalence, novel-neuron claim, SSD benefit or robotics capability
follows from these measurements. The next research gate remains M1 evidence of a
useful quality/memory/latency trade-off, rather than completion of M2.
