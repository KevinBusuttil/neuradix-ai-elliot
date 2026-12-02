# M1 controlled-evaluation harness

This milestone adds an offline CPU experiment harness around the unchanged M0
Elliot model. It trains Elliot's own weights and conventional small baselines,
scores disjoint held-out bytes and synthetic tasks, and measures inference in
fresh processes. It is research infrastructure, not a useful pretrained assistant
or evidence of superiority. The [project policy](project-policy.md) still governs
general-purpose capability, the 8–16 GB inference goal and optional integrations.
See [the recorded miniature study](m1-verification.md) for local correctness gates
and the first three-seed results, including the negative task results.

## Install and reproduce

Use Python 3.10+ in a virtual environment. Install a CPU PyTorch build first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[evaluation]'
python -m unittest discover -s python/tests -v
python -m elliot.evaluation run --profile smoke --output artifacts/m1-smoke
```

`elliot-eval` is an equivalent installed entry point. Choose a new or empty output
directory; the suite refuses to replace existing results. Without `--manifest`
it creates twelve short authored fixture documents, four per split. This fixture
is repetitive and closely related across documents: it tests plumbing, not
natural-language generalization. No dataset, model or external service is fetched.

A bounded three-seed comparison, with two budget families and five models:

```bash
python -m elliot.evaluation run --profile comparison \
  --output artifacts/m1-comparison --steps 12 --chunk 16 \
  --eval-targets 128 --task-samples 3 --lengths 32 128 \
  --repeats 3 --total-seconds 900
```

The default seeds are 7, 11 and 19; smoke uses 7. `--steps * --chunk` specifies
the reference training target budget, not necessarily optimizer update count.
Document endings and a partial final chunk can add shorter updates. The suite
runs one model at a time; each training/scoring worker and each inference prompt
length runs in its own child process. The default worker timeout is 60 seconds.
The suite time limit covers the worker phase after manifest verification.

Outputs are `runs.jsonl`, `summary.json`, `report.md`, and `checkpoints/`. A failed
worker is recorded as a failed run and causes a nonzero suite exit; successful
earlier records remain available. Worker output is limited to 2 MiB with periodic
checks (a write can overshoot between checks), and request JSON to 64 KiB. Large
experiments require a separate resource plan rather than bypassing these limits.

## Supply local documents

Create an `elliot-corpus-v1` JSON manifest alongside local UTF-8 files. Supply
truthful source and license/permission descriptions for every document:

```json
{
  "format": "elliot-corpus-v1",
  "label": "my-documented-corpus-v1",
  "documents": [
    {"id": "train-001", "path": "train.txt", "split": "train", "source": "describe the source", "license": "record the applicable permission"},
    {"id": "validation-001", "path": "validation.txt", "split": "validation", "source": "describe the source", "license": "record the applicable permission"},
    {"id": "test-001", "path": "test.txt", "split": "test", "source": "describe the source", "license": "record the applicable permission"}
  ]
}
```

```bash
python -m elliot.evaluation run --manifest data/manifest.json \
  --profile comparison --output artifacts/my-corpus-study
```

All entries must specify a split, or none may do so. Without explicit splits,
SHA-256 of document content plus `--split-seed` assigns approximately 80/10/10
percent to train/validation/test. A small corpus may leave a split empty and will
be rejected; supply explicit splits in that case. IDs must be unique. Exact
duplicate content across splits is rejected. Near-duplicate passages, excerpts
and semantic overlap require corpus curation; this harness does not detect them.
The loader records provenance rather than verifying legal rights to the data.

Splitting precedes chunking. Content is streamed in bounded chunks, every
adjacent byte target is scored once, and model state resets between documents.
Manifest metadata is loaded in memory, capped at 8 MiB and 10,000 documents;
each document is capped at 16 MiB. Files must contain at least two valid UTF-8
bytes. Hashes are checked before experiments and again after training/scoring
so changed data cannot silently produce a successful result. Keep data immutable
during a run. Keep datasets and generated checkpoints outside source control.

## Models and budget controls

All models predict the same 256 byte values, train from scratch with next-byte
cross-entropy, use batch size 1 and float32, and execute token by token on CPU.
There is no hyperparameter search. The default AdamW learning rate is 0.003,
weight decay 0, gradient norm clip 1, and truncation length 16. State is detached
between training chunks and reset at document boundaries.

| Model | Dimensions | Parameters | Persistent inference state |
| --- | --- | ---: | --- |
| Elliot R=1/2/4 | D=32, E=16, W=16; shared recurrent weights | 12,096 each | Fixed hidden state plus 16 local key/value entries |
| GRU | E=16, hidden=20; untied output | 11,752 | One hidden vector |
| Transformer | Width 16, one block/head, FF=64, context=128 | 11,760 | Causal key/value cache capped at 128 entries |

The Transformer uses pre-normalization, final LayerNorm, GELU, sinusoidal absolute
positions and no dropout. Absolute positions continue across training chunks.
All three are deliberately small reference implementations, not optimized serving
engines. Their context capacities differ; this is not a context-matched ablation.
Elliot's Python/Rust equations and `elliot-m0-v1` checkpoint are unchanged.
Baselines use a validated, non-executable `elliot-baseline-v1` JSON format and
are Python-only references. M1 checkpoint loading is capped at 16 MiB.

| Budget family | What is controlled | What remains different |
| --- | --- | --- |
| `parameters` | Actual parameters within about 3%; equal training target counts and data order for each seed | Computation and state capacity |
| `linear_compute_proxy` | Training target counts adjusted to the same approximate dense-linear MAC budget | Attention, nonlinearities, norms, optimizer/history-gradient work, wall time and data exposure |

The compute proxy is three times the forward linear-map MAC count per target.
Forward counts are 12,288 / 14,336 / 18,432 for Elliot R=1/2/4, 7,280 for the GRU,
and 7,168 for the Transformer. **These are not full FLOPs or measured compute.**
At 192 reference targets the proxy family trains on 224 / 192 / 149 / 378 / 384
targets respectively; achieved budgets and rounding differences are retained.
The parameter family trains all five on 192. Rounding never exceeds the proxy
budget. Use `--budget-kind` to select one family independently.

## Quality measurements

Language loss is the sum of held-out target cross-entropies divided by the number
of targets actually scored. Bits per byte divides that mean loss by `ln(2)`.
`--eval-targets` caps each split, using sorted document IDs; a small cap can cover
only a prefix of the first document. Increase it and inspect actual coverage for
a real study. Validation and test scores are recorded separately. The checkpoint
is always the final fixed-budget model; test scores do not select checkpoints,
depths or hyperparameters. An 8 bits/byte uniform predictor is a useful scale.

The training mixture includes supplied training documents plus four fixed train
examples each of associative recall, copying, reversal and addition. Training
uses the complete sequence, including prompts; it is not answer-only loss.
Each seed shuffles this mixture. Small budgets may never encounter some items;
records separate corpus and synthetic target exposure. Full training metadata
records the generator seed and difficulty. These tasks are not general reasoning.

Test examples are fixed across model runs, partitioned by a prompt hash
independent of generator seed, and never shared with synthetic train examples.
Each task has a seen-length and a longer/harder condition. Recall uses 8 or 48
distractor characters; copy/reversal use lengths 4 or 12; addition uses one- or
two-digit ranges. Recall's long condition exceeds Elliot's local attention window.
Generated answers must match the complete expected answer plus newline. Greedy
generation has a fixed 32-byte cap, receives only its own predicted continuation,
and is not told the answer length. Records retain counts, Wilson 95% intervals,
test-example hashes and the empty-answer baseline. Tiny counts have very wide
uncertainty; repeated seeds reuse the same test examples and are not extra
independent test examples. No coding, knowledge or robotics competence is tested.

## Resource measurements and their scope

Each inference scenario loads its checkpoint in a fresh child process that has
never trained. It performs an eight-token warmup, resets state for each timing
repeat, and streams a deterministic prompt without retaining inputs or output
trajectories. Generated outputs are bytes, not subword tokens. Prompt lengths
32 and 128 plus eight generated bytes are the default sweep; add longer lengths
with `--lengths` when investigating cache/state behavior.

Records distinguish parameter/buffer/state tensor bytes, model/checkpoint load
time, load high-water RSS, training high-water RSS before checkpoint serialization
and scoring, and full worker lifetime RSS. Parent sampling uses `psutil` (or Linux
`/proc` fallback) every 10 ms and can miss brief peaks; the worker's OS lifetime
high-water mark is recorded separately when available. It includes interpreter,
PyTorch, allocator and native tensors. It excludes the parent controller, unrelated
applications and the OS file cache. Missing metrics are null with a reason.
Accelerator memory is explicitly unavailable because this path is CPU-only.
The controller itself imports PyTorch, so child RSS is not the full experiment's
RAM and does not establish a deployed application budget.

Timings retain prompt processing, first output selection, decode and full response
for each repeat. `generated_bytes_per_second` includes selecting the first byte
from prefill; `steady_state_bytes_per_second` counts the subsequent model steps
only and is null when generating just one byte. Full response excludes process
startup, model loading and terminal rendering. Checkpoint loading is recorded
separately. Model execution is warmed; filesystem cache state is uncontrolled.
Default three-repeat medians do not establish p95/p99 tail latency, cold-cache
performance or real-time deadlines. No SSD paging or runtime optimization is
implemented here. Compare only under the recorded hardware and software conditions.

## Existing checkpoints, reports and parity

```bash
python -m elliot.evaluation score \
  --checkpoint artifacts/m1-smoke/checkpoints/parameters-elliot-r2-seed7.json \
  --manifest artifacts/m1-smoke/fixture/manifest.json \
  --eval-targets 512 --task-samples 3 --output artifacts/score.json
python -m elliot.evaluation measure \
  --checkpoint artifacts/m1-smoke/checkpoints/parameters-elliot-r2-seed7.json \
  --prompt-length 512 --generated-bytes 32 --repeats 5 \
  --output artifacts/measure.json
python -m elliot.evaluation report \
  --records artifacts/m1-smoke/runs.jsonl --output artifacts/report.md
cargo build --workspace --locked
python scripts/check_parity.py \
  --checkpoint artifacts/m1-smoke/checkpoints/parameters-elliot-r2-seed7.json
```

Supplied checkpoints must use compatible formats; their prior training data is
not inferred. The caller must establish that an external checkpoint has not seen
the test data. Report generation needs only saved records and does not retrain.
Run records retain source commit/worktree identity, corpus and checkpoint hashes,
seeds, achieved budgets, environment and raw measurements. Preserve the records
and checkpoint if the exact run needs to be audited; rerunning on another host
will change timings/RSS and may change floating-point results.

## Remaining research gates

M1's executable machinery can be complete while its scientific evidence remains
inconclusive. A representative licensed corpus, broader tasks, larger predeclared
budgets, baseline tuning and better compute accounting are needed to judge
quality/resource trade-offs. Independent near-duplicate data review, context
ablations, optimized-runtime measurements, target desktop tests and coding
benchmarks are subsequent work. Adaptive depth, paged expertise and robotics
integration remain later milestones. No neuron equation or product policy changes
are made by this harness.
