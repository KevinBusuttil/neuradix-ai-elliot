# M1 curriculum comparison — 2 December 2026

The new curriculum implementation passed its local and CI checks. The fixed
paired experiment completed **18/18 training/scoring runs** and 36 fresh
inference workers in approximately **8.4 minutes** including orchestration.
The longer-trained Elliot checkpoint also passes Python/Rust numerical parity.

Task-answer prediction improved with explicit supervision, but generated task
success remained very low and held-out language loss worsened for all three
models at the fixed input budget. This is a negative result for the tested
mixture, not a demonstration of useful reasoning, coding or overall efficiency.
M1 remains open.

## Source, data and reproduction

- Published implementation: [`53b9ffb`](https://github.com/KevinBusuttil/neuradix-ai-elliot/commit/53b9ffbd123a5b3b10bbce0077d99a4b41ae837c).
- Git tree: `436aa998c9bdfb075df89f022a3352ba861bf77b`.
- Clean worktree SHA-256 for both conditions: `e0329a0ab6f4dbf0900828ac7f0d1c7f17809426de72176cba7ac91b4ce413d0`.
- Corpus SHA-256: `391207573c3192cf93aa7847f32cdd132a7739958a484623296f55c4a5c1840e`.
- Shared task-bank SHA-256: `bf7f8f480fc992f640dd614b9e02087dac4fda2c5b485af1ae52f161d34b991f`.
- Control protocol SHA-256: `3d40d2c86c024231782a72df3f6277a16bf0e3b8867e8e1c556757e8bdceda9f`.
- Mixed protocol SHA-256: `3ac8edb3714af5003e66d3d78ddec8364a4a0ac81c3a8e2290ed153c7bbf6d7d`.

[The machine-readable summary](results/m1-curriculum-pilot-v1.json) retains both
frozen protocols, all 18 individual outcomes, checkpoint hashes, language/domain
scores, task learning curves, test predictions, exposure, timing repetitions,
memory and environment. Shared example/output dictionaries and labeled array
columns avoid repeating long strings. The full JSONL hashes are recorded;
datasets, checkpoints and full worker records remain outside source control.
This report and summary were added after the experiment.

The [curriculum guide](m1-task-curriculum.md) contains the exact preparation and
run commands. Both conditions used the same pinned 24-file CPython corpus from
the previous pilot, with preserved upstream notices. No new corpus was fetched.
An exact search of all training documents found none of the held-out task prompts;
this is not a semantic/near-duplicate contamination audit. General-language data
remains a gap.

Both configurations were published before training. Each used seeds 7, 11 and 19,
32,768 processed input bytes, 64-byte corpus spans/gradient chunks, AdamW learning
rate 0.003 and fixed final-budget checkpoints. Parameter counts were **39,296** for
Elliot R2, **39,304** for GRU and **40,158** for Transformer. No test-based parameter
tuning or checkpoint selection was performed.

The control inserted no task sequences; the mixed condition inserted four after
each corpus span. Both evaluated the same validation/test banks: 128 training
examples, 104 validation examples and 104 test examples, with eight examples per
held-out difficulty condition. Every mixed run presented all 128 training task
examples, and every run visited all 16 training corpus documents.

Each language split scored 2,048 targets across all four documents; test coverage
was 3.77% of available byte-pair targets. Scores equally weight sampled documents
and domains rather than all corpus bytes. Task prompts and answer labels remain
separate from these language-loss windows.

## Correctness evidence

| Check | Observed result |
| --- | --- |
| Python suite | 48 tests passed, including 10 new curriculum, split, masking, interpreter and command/report checks |
| Rust suite and formatting | 4 tests passed; rustfmt passed |
| Committed untrained fixture parity | R=1/2/4 passed; maximum absolute difference about 4.02e-7 |
| Curriculum-trained larger checkpoint parity | R=1/2/4 passed; maximum absolute difference about 2.78e-6; interactive output before EOF passed |
| Paired experiment | 18/18 runs and 36 fresh inference workers succeeded |
| GitHub Actions | [Implementation CI](https://github.com/KevinBusuttil/neuradix-ai-elliot/actions/runs/46975100856) passed, including the new curriculum and exported-checkpoint check |

The parity checkpoint was `parameters-elliot-r2-seed7.json` from the mixed study.
The check uses `atol=1e-5`, `rtol=1e-4` for logits and recurrent state. Overriding
depth checks numerical agreement; it does not demonstrate useful quality at an
untrained depth. The adopted model equations and Rust code were not changed.

## Measured comparison

Lower language bits/byte is better. Variation is sample standard deviation over
three seeds. Task totals combine different tasks only as a descriptive count:
each model sees the same 104 cases three times, so **312 trials are not 312
independent examples**. See the JSON for each task/difficulty and prediction.

| Training | Model | Test language bits/byte mean ± SD | Correct task trials | Inference peak RSS MiB range | Warm response median ms |
| --- | --- | --- | --- | --- | --- |
| Corpus only | Elliot R2 | 3.9792 ± 0.0049 | 0/312 | 227.26–227.33 | 76.774 |
| Corpus only | GRU | 4.0271 ± 0.0645 | 0/312 | 225.09–225.28 | 16.886 |
| Corpus only | Transformer | 4.2736 ± 0.0114 | 0/312 | 230.12–230.17 | 66.991 |
| Corpus + tasks | Elliot R2 | 4.6350 ± 0.0955 | 1/312 | 227.29–227.31 | 67.261 |
| Corpus + tasks | GRU | 4.3155 ± 0.0526 | 2/312 | 225.07–225.59 | 17.293 |
| Corpus + tasks | Transformer | 4.4912 ± 0.0515 | 0/312 | 230.11–230.27 | 60.382 |

The single Elliot success was recall with 16 distractor bytes at seed 7. The two
GRU successes were two-byte copy and reverse at seed 11. All other conditions,
including every harder extrapolation condition and every formula-code check,
scored zero. Eight examples per difficulty give imprecise accuracy estimates;
these isolated successes do not establish reliable task competence.

Teacher-forced task-answer loss did fall. Elliot's target-weighted mean test
answer loss fell from **6.7686** bits/byte in the control to **4.1097** in the mixed
condition. GRU fell from 7.1633 to 3.6595, and Transformer from 7.6827 to 4.1253.
These are answer-prediction diagnostics with correct earlier answer bytes supplied;
they do not override the poor autoregressive success counts above.

## Exposure and resource limits

Every run processed 32,768 input bytes. Control runs trained on 32,768 corpus
labels. Mixed runs averaged **13,702 corpus labels**, **3,592 task-answer labels**
and **17,294 total supervised labels**; the remaining input bytes were masked task
prompts. The per-seed streams were identical across model families. The language
regression is therefore a mixture/data-allocation result under a fixed input
budget, not an isolated architecture or forgetting diagnosis. Training started
from scratch in both conditions.

This pilot is parameter/input matched, not fully compute matched. The recorded
matrix proxy includes prompt processing but estimates all backward work as three
times forward matrix MACs, including masked prompt chunks with no optimizer
update. Sequence resets, context capacity, label counts and optimizer-update
counts differ between conditions. More controls would be needed to separate
their effects.

Measurements used Python 3.12.16, PyTorch 2.15.0+cpu, float32 and one PyTorch thread
on an AMD EPYC 9V74 Linux x86-64 host. The control worker phase took 265.1 seconds;
the mixed phase took 232.8 seconds. These are bounded research runs on the
available host, not tests of a user's 8–16 GB desktop.

Inference RSS is the greater of the fresh worker's OS high-water and parent-sampled
peak, including loading and Python/PyTorch overhead. Ranges cover both 128- and
512-byte prompts, excluding controller memory and OS file cache. Training
high-water RSS was **304.89–311.49 MiB**, including initialization, task banks and
validation curves, measured before later serialization and test scoring.

Warm response timing covers a fixed **512-byte prompt plus 16 generated bytes**,
excluding startup/loading/rendering. Each table entry is a median of nine timing
repetitions. Prompt bytes follow the harness's fixed synthetic pattern; these are
not task-answer or conversational response latencies. Filesystem cache is
uncontrolled. All measured inference uses Python reference models, with Rust
checked for numerical agreement only.

Persistent numeric state was **8,448 bytes** for Elliot, **232 bytes** for GRU and
**43,008 bytes** for Transformer at both measured prompt lengths. Tensor payload
does not determine total RAM, and these tiny models do not qualify a useful
low-memory assistant. The GRU remains much faster in this reference execution.

## Interpretation and next gate

The implementation now makes trained-task learning distinguishable from
untrained transfer. It also exposes a substantial language-quality trade-off
that a task-only report would miss. The tested mixture did not produce useful
generalization, coding ability or an overall efficiency improvement.

Elliot had the lowest mean language loss in the corpus-only condition, but its
small difference from GRU, three seeds, unmatched full compute and slower
inference do not establish architectural superiority. The mixed result was worse
than both baselines in language loss. There is no basis to advance to adaptive
computation or claim frontier parity from this experiment.

Next M1 work should diagnose the learning bottleneck with training-versus-held-out
task accuracy, validation-selected training settings and controls that separate
corpus exposure from answer-label allocation. Use those diagnostics to motivate
bounded core ablations if necessary. Broader documented language data and richer
coding tasks remain required; changing the architecture should follow a concrete
failure analysis, with the same memory/latency and Python/Rust evidence rules.
