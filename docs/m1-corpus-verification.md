# M1 programming-corpus pilot — 2 December 2026

The configured corpus-study implementation passed its correctness and end-to-end
checks. A pinned CPython documentation/source pilot completed **30/30 runs** and
60 fresh inference workers in **348 seconds**. Elliot learned held-out byte
prediction better than the training-only byte-frequency reference, but this
experiment **does not establish an efficiency advantage**: the GRU had lower
test loss and faster inference under the approximate matrix-compute budget.
M1 remains in progress; this is not a useful coding assistant or a broad-language
capability result.

## Reproducible source and protocol

- Implementation commit: [`cf370aa`](https://github.com/KevinBusuttil/neuradix-ai-elliot/commit/cf370aa7f27e3e49ccf02c1c44b5de4128501822), with a clean worktree when the study began.
- Implementation Git tree: `2a6601de4cc11e6d3bcbec5afc70d82c13b71e1f`.
- Recorded worktree SHA-256: `fe8b8b53790b0cb795f87f6bd0d41c4f5126a33872fd740827488264f0493d88`.
- Frozen protocol SHA-256: `17505278770cc875a350c48e51ce599e00a83d724e414b88224bae83dce222f5`.
- Corpus SHA-256: `391207573c3192cf93aa7847f32cdd132a7739958a484623296f55c4a5c1840e`.

The [machine-readable summary](results/m1-cpython-pilot-v1.json) retains the full
frozen protocol, all 30 individual results, checkpoint hashes, training exposure,
validation learning curves, final document/domain scores, task counts and
uncertainty, raw timing repetitions, memory observations and environment.
It also records the original JSONL hash. Datasets, checkpoints and the full worker
records remain outside Git; reproducing the study regenerates them. This note
and the summary were added after the experiment, without changing its code.

Prepare the selected local source using [the corpus instructions](m1-corpus-studies.md),
then run:

```bash
python -m elliot.evaluation study \
  --config configs/studies/cpython-pilot-v1.json \
  --manifest data/cpython-pilot-v1/manifest.json \
  --output artifacts/cpython-pilot-v1
python scripts/check_parity.py \
  --checkpoint artifacts/cpython-pilot-v1/checkpoints/parameters-elliot-r2-seed7.json
```

The experiment used Python 3.12.16, PyTorch 2.15.0+cpu, Linux x86-64, float32 and
one PyTorch thread on an AMD EPYC 9V74 host. No accelerator was used. This is a
local CPU research measurement, not qualification on a user's 8–16 GB computer.

## Data, coverage and controls

The [pinned recipe](../configs/corpora/cpython-pilot-v1.json) selects 24 complete
files (546,884 bytes) from CPython v3.12.0, commit
`0fb18b02c8ad56299d6a2910be0bab8ad601ef24`. Twelve are tutorial documents and
twelve are Python standard-library sources. Each domain supplies eight training,
two validation and two test documents. Upstream license/copyright notices and
attribution are preserved, and selected source bytes are unchanged. Only the
explicitly selected snapshot was fetched for this experiment; the preparation
command and CI do not download data or execute source files.

This is a narrow programming-domain pilot. Documentation includes raw
reStructuredText markup and code examples; sources include comments/docstrings.
No executable coding tasks or representative general-language data are included.
There were no duplicate complete documents. A limited diagnostic found no exact
whitespace-normalized three-line train/held-out matches of at least 160 bytes,
and none of the exact test-probe prompts in training documents. This is not a
complete near-duplicate or semantic contamination audit.

All runs sampled all **16 training documents**. Parameter-budget runs consumed
8,192 targets, equally split between documentation and source. Training used
256-target sampled spans, resetting between spans, and 32-target gradient chunks.
Validation was measured initially, near one quarter of the budget and at its
end. Checkpoints were selected by the fixed budget; no test-based tuning or
checkpoint selection was performed.

Each held-out split scored 2,048 targets across all four documents, using four
disjoint 128-target windows per document and 32 preceding warmup bytes per window.
Test coverage was **3.77% of available byte-pair targets**, and validation coverage
was 1.72%. The aggregate equally weights the sampled documents/domains, rather
than estimating a whole-corpus byte-weighted loss. Window losses have bounded
preceding context and are not full-document losses.

The byte-frequency reference counts all training bytes with Laplace smoothing
of one. Its test score was **4.8363 bits/byte**, with 5.0168 for documentation and
4.6559 for source; uniform byte prediction gives 8. Its broader data exposure
makes it a diagnostic rather than a matched-data or matched-compute competitor.

## Correctness evidence

| Check | Observed result |
| --- | --- |
| Python suite | 38 tests passed, including 11 new sampling, scoring, budget, preparation and command/report checks |
| Rust suite and formatting | 4 tests passed; workspace build and rustfmt checks passed |
| Committed untrained fixture parity | R=1/2/4 passed; maximum absolute difference about 4.02e-7 |
| Pilot-trained checkpoint parity | R=1/2/4 passed; maximum absolute difference about 2.06e-6; interactive output before EOF passed |
| Configured comparison | 30 training/scoring runs and 60 fresh inference workers succeeded |
| GitHub Actions | [Implementation commit CI](https://github.com/KevinBusuttil/neuradix-ai-elliot/actions/runs/46968891009) passed, including an offline configured study and new-checkpoint parity |

Parity checks logits and recurrent state with `atol=1e-5`, `rtol=1e-4`.
The longer-trained checkpoint was `parameters-elliot-r2-seed7.json`; overriding
depth checks numerical agreement, not whether an untrained depth improves quality.
Elliot's M0 equations, checkpoint contract and Rust implementation are unchanged.

## Observed results

Each row aggregates seeds 7, 11 and 19. Lower bits/byte is better; variation is
sample standard deviation across three training seeds, not a population-wide
confidence interval. Parameter counts are 12,096 for Elliot, 11,752 for GRU and
11,760 for Transformer. Context/state capacities differ.

The `parameters` family shares the same training stream and target budget for
each seed. The `matrix_compute_proxy` family uses each model's longest stream
prefix fitting the reference matrix budget. This proxy includes actual attention
history lengths and estimates training as three times forward matrix MACs. It
excludes nonlinearities, normalization, optimizer work and exact backward costs;
it is **not equal full FLOPs or wall time**. Data exposure varies accordingly.

| Budget | Model | Training targets | Test bits/byte mean ± sample SD | Inference peak RSS MiB range | Warm response median ms |
| --- | --- | --- | --- | --- | --- |
| matrix_compute_proxy | elliot-r1 | 9,455 | 4.6825 ± 0.0624 | 224.63–224.80 | 59.651 |
| matrix_compute_proxy | elliot-r2 | 8,192 | 4.6815 ± 0.0306 | 224.66–224.79 | 66.359 |
| matrix_compute_proxy | elliot-r4 | 6,465 | 4.7445 ± 0.0657 | 224.65–224.72 | 84.400 |
| matrix_compute_proxy | gru | 17,250 | 4.4507 ± 0.0131 | 223.81–223.91 | 14.590 |
| matrix_compute_proxy | transformer | 12,257 | 4.5557 ± 0.0160 | 228.85–228.94 | 58.136 |
| parameters | elliot-r1 | 8,192 | 4.6942 ± 0.0276 | 224.64–224.67 | 54.069 |
| parameters | elliot-r2 | 8,192 | 4.6815 ± 0.0306 | 224.65–224.71 | 65.781 |
| parameters | elliot-r4 | 8,192 | 4.6756 ± 0.0297 | 224.65–224.68 | 80.283 |
| parameters | gru | 8,192 | 4.6939 ± 0.0427 | 223.79–223.95 | 14.362 |
| parameters | transformer | 8,192 | 4.7135 ± 0.0154 | 228.88–229.00 | 58.068 |

RSS is the larger of the worker OS lifetime high-water and parent-sampled peak,
including checkpoint loading and the Python/PyTorch runtime. Ranges cover 128-
and 512-byte prompt conditions. They exclude the parent controller, OS file cache
and other applications. Training high-water RSS ranged from **303.28 to 308.52
MiB**, including initialization and validation curves but measured before later
serialization and test scoring.

Warm response timings cover **512 prompt bytes plus 16 generated bytes**, excluding
startup, loading and terminal rendering. Each row is the median of nine repetitions
(three per seed). These small-output timings are not conversational response
latencies or tail-latency guarantees. All measured inference uses Python reference
models; Rust was checked for numerical parity, not benchmarked here.

Persistent numeric state was 4,224 bytes for every Elliot depth, 80 bytes for GRU
and 16,384 bytes for the Transformer at both measured prompt lengths. Runtime
overhead dominates total RSS at this tiny scale. A smaller state than the
Transformer is not an overall efficiency advantage at equal quality.

Elliot's group-mean validation losses fell from approximately 8.23–8.25 to
4.43–4.54 bits/byte. Every model group's final aggregate test mean was better than
the byte-frequency reference. Per-document and per-domain values, including
exceptions at individual-document level, remain in the JSON summary.

All candidates scored **0/3 exact answers in every transfer-probe condition**:
associative recall, copy, reverse and addition at both shorter and longer/harder
lengths. That is 0/24 per run and 0/720 pooled trials, reusing the same cases.
The individual 0/3 Wilson 95% upper limit is about 56%, so these are imprecise
accuracy estimates. No synthetic-task curriculum was trained in this study;
zero transfer does not isolate a defect in the reasoning mechanism. The retained
`seen_length` label comes from the earlier task suite and does not imply these
examples or task lengths were trained here.

## Interpretation and next gate

This pilot demonstrates learning on held-out real-source byte windows and fixes
the previous experiment's document-coverage weakness. It provides no evidence
that Elliot is more efficient than the comparison models. Equal-parameter/data
loss differences are small relative to seed variation. Under the approximate
matrix budget, the GRU obtained lower loss in both domains and faster responses;
the Transformer also obtained lower loss than Elliot. More recurrent steps have
not earned a demonstrated quality/latency benefit.

The next M1 work should broaden the documented corpus, add a separately evaluated
task curriculum and executable coding tasks, and compare larger/tuned candidates
with comparable tuning effort and improved compute accounting. Keep held-out
test data frozen after model choices; measure any architecture revision against
these baselines before adopting it. Target-computer memory and latency checks
remain necessary once a candidate demonstrates useful capability.

This experiment does not justify advancing to M2 adaptive computation. It makes
no frontier-parity, architectural-novelty, SSD-paging or robotics-capability claim.
