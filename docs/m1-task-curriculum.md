# M1 task curriculum

This increment adds explicit task training to the configured M1 study. The
previous CPython pilot used corpus-only training and reported zero untrained
transfer answers. That result could not distinguish failure to learn a trained
task from failure to transfer to an unfamiliar task format.

The new version trains on a declared mixture of corpus spans and synthetic task
examples, measures language loss separately, and evaluates unseen task examples
both within and beyond the training difficulty range. Elliot's mathematical
model, bounded inference state, exchange format and Rust implementation remain
unchanged. This is M1 research, not a capable assistant or M2 adaptive depth.

## Task definitions and splits

| Task | Training difficulties in the pilot | Held-out extrapolation | Success measure |
| --- | --- | --- | --- |
| Copy | 2 and 4 bytes | 8 bytes | Exact generated answer and newline |
| Reverse | 2 and 4 bytes | 8 bytes | Exact generated answer and newline |
| Associative recall | 8 and 16 distractor bytes | 48 distractor bytes | Exact three-digit value and newline |
| Addition | Up to two-digit operands | Up to three-digit operands | Exact sum and newline |
| Formula translation | `x*a+b`, a=1..9, b=0..19 | a=10..99, b=20..99 | Generated arithmetic expression passes eight input/output checks |

The curriculum uses project-authored deterministic generators. Train, validation
and test partition byte tasks by prompt identity, independently of sampling seed.
Formula tasks partition by the coefficient pair, so changing wording or sampling
cannot move the same formula between splits. Harder lengths/ranges are never
sampled for training. Distinct test examples within the training range are labeled
`in_distribution`; this does not mean they were seen in training.

Each pilot training difficulty contains 16 examples, repeatedly shuffled. Each
held-out difficulty contains eight examples. The protocol records every bank's
count and content hash before training. Validation and test banks are separate.
These are small, artificial tests, not evidence of broad reasoning; repeated
exposure to a small training bank can overfit. Reported per-example predictions
make failures visible. Identical task cases repeat across models/seeds, so pooled
trials are not independent examples.

Formula translation asks, for example, `python: multiply x by 3, then add 5`
followed by `return `. The canonical answer is `x*3+5` plus a newline. A generated
equivalent such as `5+3*x` can pass the functional check despite failing exact
string equality. Both metrics are recorded.

Generated expressions are parsed into a restricted arithmetic AST and interpreted
using `x`, integer constants, unary signs, addition, subtraction and multiplication.
They are never passed to `eval`, `exec`, a shell or a Python subprocess. Calls,
attributes, indexing, imports, division and exponentiation are rejected. Limits
are 256 answer bytes, 31 AST nodes, depth eight, constants of magnitude at most
999 and intermediate magnitude at most 1,000,000. Functional checks use x values
`-11, -7, -3, 0, 1, 2, 7, 13`. Passing is a finite test result, not a proof of
equivalence for all inputs. This formula exercise is **not a general executable
Python benchmark**, repository task, or coding-agent evaluation.

## Training and resource accounting

`elliot-study-v2` retains the v1 study fields and requires a `curriculum` object.
The v1 corpus-only configuration remains supported. `task_sequences_per_corpus_window`
sets how many task sequences follow each bounded corpus window. Zero is a
corpus-only control scored on the same task banks. Tasks are shuffled independently
of corpus sampling; larger budgets extend the same per-seed input stream.

All corpus next-byte labels are trained. Task loss covers **only the answer and
terminating newline**. Prompt bytes are consumed causally but their next-byte
labels are masked. Prompt representations receive answer gradients within each
gradient chunk. State resets between examples/spans and detaches between chunks;
gradients do not cross chunk boundaries. Prompt-only chunks do no optimizer step.
A final partially consumed task is recorded without pretending it was completed.

The budget unit is **processed input bytes**, including every masked prompt byte.
For schema compatibility, `training_targets` and `training_target_budget` retain
their names, but v2 records also expose `processed_input_bytes`,
`supervised_targets`, task input bytes, answer labels, completed presentations and
distinct examples presented. Equal processed-input budgets do not mean equal
loss-label counts, corpus exposure, optimizer updates or full compute.

The matrix proxy counts every input's linear maps and attention history, including
prompts and partial examples. It estimates training as three times forward matrix
MACs even for prompt-only chunks without backward work. This is deliberately
explicit approximate accounting, **not measured FLOPs or an exact backward cost**.
Parameter and matrix-proxy budget families remain separate. Quality, latency and
total memory must be considered together before drawing an efficiency conclusion.

Validation curves report held-out language loss, task answer loss and generated
task accuracy. Teacher-forced answer loss is diagnostic and separate from
autoregressive success. Generation resets state, receives only the prompt, uses
a fixed configured limit (64 bytes in the pilot) and stops on a generated newline.
There is no expected-answer-length oracle. Final checkpoints are selected by the
predeclared input budget; test scores are calculated afterward. No test tuning
or best-checkpoint selection is performed.

## Run the paired pilot

Prepare the pinned corpus using [the corpus instructions](m1-corpus-studies.md).
Then run the two predeclared conditions into fresh output directories:

```bash
python -m elliot.evaluation study \
  --config configs/studies/curriculum-control-v1.json \
  --manifest data/cpython-pilot-v1/manifest.json \
  --output artifacts/curriculum-control-v1
python -m elliot.evaluation study \
  --config configs/studies/curriculum-pilot-v1.json \
  --manifest data/cpython-pilot-v1/manifest.json \
  --output artifacts/curriculum-pilot-v1
python scripts/check_parity.py \
  --checkpoint artifacts/curriculum-pilot-v1/checkpoints/parameters-elliot-r2-seed7.json
```

Both configurations fix 32,768 processed input bytes, seeds 7/11/19 and three
approximately parameter-matched models: Elliot D=64/E=32/R=2, GRU H=58/E=32 and
Transformer D=42/FF=128. Both use 64-byte corpus spans and gradient chunks,
AdamW learning rate 0.003, validation at initialization/half/final budget, and
the same corpus and task evaluation banks. The mixed condition inserts four task
sequences per corpus span; the control inserts zero. These larger reference
models still have only tens of thousands of parameters. This experiment examines
the curriculum trade-off, not all recurrent depths or scaling behavior.

Each condition has nine runs, with 300 seconds maximum per worker and 3,600
seconds for its worker phase. It uses local CPU only; no external compute or
data downloads are provisioned. Standard fresh-process loading, memory and
latency measurements remain in place. Training peaks include task validation
and generated examples; Python runtime overhead dominates these small models.
Neither condition qualifies an 8–16 GB desktop or an onboard robotics deployment.

`runs.jsonl` uses `elliot-m1-curriculum-run-v1` and retains language domain scores,
task predictions, learning curves, exposures, checkpoint hashes and resource
measurements. `protocol.json` freezes the task-bank and corpus identities before
training. Reports show language quality, resources and task scores separately;
reports reject pooling different frozen curriculum protocols/conditions. Compare
the paired reports explicitly rather than aggregating their runs as one treatment.

The bounded `configs/studies/curriculum-smoke.json` uses tiny authored fixture
data in CI. Tests cover prompt/semantic split isolation, masked loss gradients,
prefix-consistent mixtures, compute budgets including prompts, generation versus
teacher forcing, restricted expression semantics and full command/report behavior.
CI checks the larger exported Elliot checkpoint against Rust.

The paired pilot completed all 18 runs. See [the measured comparison](m1-curriculum-verification.md)
for source identities, all individual outcomes and resource limits. The tested
mixture improved answer-prediction loss but generated very few correct task answers
and worsened language loss at the fixed input budget.

## Remaining research gates

This increment adds a trained-task diagnostic, a narrow functional coding check,
and a larger matched comparison. Broader documented language data, stronger
deduplication, richer coding/reasoning tasks, baseline tuning, full compute
accounting and target-device tests remain necessary. The CPython corpus is still
narrow. Any task improvement must be assessed alongside its language-loss and
resource cost; no result by itself establishes general intelligence or novelty.
