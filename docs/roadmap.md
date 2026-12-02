# Implementation roadmap

This plan preserves the project direction across future development sessions.
The objective is a trainable efficient language-model architecture in Python
and Rust. A hosted-model wrapper, a quantized existing LLM, or tool orchestration
alone does not complete this objective.

## Governing policy

Read [project-policy.md](project-policy.md) before implementing a milestone.
Elliot remains a general-purpose model for language, reasoning and programming.
General-assistant and coding interfaces and an optional Robotics Platform add-on
share the core; both projects remain independently usable. These integrations
need their own evidence and do not replace M1's controlled core evaluation.

## Milestones

| Milestone | Work | Evidence required to advance |
| --- | --- | --- |
| M0: executable foundation | Shared mathematical contract; tiny trainable Python model; Rust forward pass; export; fixed-state inference; parity fixture | Finite gradients; synthetic loss decreases; streaming and chunk agreement; Python/Rust parity; state capacity invariant |
| M1: controlled experiments | Held-out byte-language data; causal Transformer and simple recurrent baselines; R=1/2/4 comparisons; measured memory and latency | Reproducible runs with corpus hashes, seeds, token/compute budgets, hardware, loss, reasoning accuracy, and memory/latency trade-offs |
| M2: adaptive computation | Train/evaluate halting or depth selection; depth curriculum; gradient/checkpointing improvements | Better quality at fixed compute or lower compute at fixed quality, including failures and distribution shifts |
| M3: selective memory | Bounded memory slots, read/write decisions, forgetting policies | Recall and reasoning results beyond W, measured memory, comparisons to simpler baselines and retrieval methods |
| M4: production runtime | Binary tensor format, optimized kernels, profiling, quantization only if measured useful | End-to-end model parity and measured memory/latency on target hardware; loading peaks included |
| M5: optional paged expertise | Expert specialization and routing; SSD cache/prefetch; loading budgets | Useful trained experts and quality/latency/RAM curves including cold-cache and cache-thrashing cases |

M0 checks validate mechanics and trainability. A decreasing loss on a repeated
synthetic string is not a language benchmark or evidence of reasoning ability.
No later milestone is complete merely because its interfaces have been sketched.

## M1 implementation status and next research task

The M1 engineering harness is implemented in `python/elliot/evaluation/`, with
offline CI coverage. [M1 usage](m1-evaluation.md) describes the executable subset
of the requirements below. Elliot's M0 equations, checkpoint contract and Rust
runtime are unchanged. Baselines are Python-only experimental references.
The [first recorded study](m1-verification.md) completed 30 miniature runs but
did not establish a useful architectural advantage or task competence.

[Configured corpus studies](m1-corpus-studies.md) now support balanced bounded
training windows, evaluation across every held-out document, domain scores,
validation learning curves and an attention-aware matrix-compute proxy. A pinned
local recipe selects Python documentation and source for a narrow programming
pilot. This advances M1 experimentation; broader language/coding evidence and full
compute matching remain necessary before judging the architecture or moving to M2.

The [30-run CPython pilot](m1-corpus-verification.md) completed successfully and
showed held-out byte learning. It did not demonstrate an efficiency advantage:
the GRU achieved lower loss and faster inference under the approximate matrix
budget. The result supports continuing controlled M1 research, not declaring the
architecture ready or adding adaptive computation yet.

[Task curriculum studies](m1-task-curriculum.md) now support answer-only synthetic
task training, separate validation/test examples, harder held-out lengths/ranges,
and a bounded formula-translation coding exercise. The paired configurations
compare corpus-only and mixed training with larger parameter-matched candidates,
while retaining language quality and complete prompt-input accounting. Formula
checks do not replace general programming or repository-level evaluation.

The [18-run paired result](m1-curriculum-verification.md) improved teacher-forced
answer prediction but produced only isolated exact answers and worse language
loss with the tested mixture. Diagnose training-versus-held-out task accuracy,
validation-selected optimization and corpus/answer exposure before choosing a
core ablation. This result does not justify M2 or a useful-assistant claim.

The next task is broader documented language data, richer independently evaluated
reasoning/coding tasks, and baseline tuning using predeclared budgets and multiple
seeds. Tiny fixture and narrow pilot runs do not complete
M1's scientific acceptance gate or justify advancing to M2. Full compute matching,
broader language/coding tasks, baseline tuning and target-device measurements
remain open. Preserve these requirements when extending the harness:

1. Add a streaming data loader for explicitly supplied, appropriately licensed
   UTF-8 data. Record provenance and content hashes. Separate train/validation/test
   by source document before chunking; no overlapping text across those splits.
   Keep independent document states separate. Do not download data automatically.
2. Add a small causal Transformer baseline and a simple recurrent baseline using
   the same 256-byte vocabulary and next-token objective. Include Elliot R=1 as
   a direct ablation and train configured depths rather than assuming untrained
   extra iterations help.
3. Train small candidates using separate parameter-matched and compute-matched
   experiment families. Record achieved rather than nominal matching; parameter
   count alone does not match recurrent computation costs.
4. Evaluate held-out loss/bits per byte and synthetic associative recall with
   distractors beyond the local window. Include held-out sequence lengths and
   exact-match targets. These tasks must be separate from the training smoke.
5. Measure wall time, token throughput, state payload, process RSS/peak RSS, and
   accelerator memory when available. Run each memory scenario in a fresh process.
   Record precision, device, software versions, depth, W, B, sequence length,
   reset policy, training tokens, and seeds.
6. Produce machine-readable run records and a short comparison report. Use
   multiple seeds before interpreting small differences. Report regressions and
   inconclusive results; do not manufacture a positive result.

Acceptance: a fresh checkout can reproduce a tiny run for all three model families,
export the Elliot checkpoint, verify Rust parity, and generate comparison records.
The first result may show Elliot is worse; that is useful research evidence.

## Decisions that depend on evidence or owner input

- The initial inference target is now an ordinary computer with 8–16 GB system
  RAM. Local SSD is allowed and only minimal extra delay is acceptable. Exact
  CPU/GPU, available application RAM, OS, concurrency and absolute latency limits
  still need specification and measurement. Training resources are separate.
- Optional robotics deployment adds perception/planning/control memory, power,
  deadlines and offline-operation requirements. A desktop fit is not evidence
  of onboard qualification; follow the policy's integration and validation rules.
- Corpus choice, data license, budget for meaningful training, and target tasks
  remain to be selected before any large training job.
- Python trains the first reference model; Rust initially runs the exact forward
  computation. Training in Rust can be added after the architecture stabilizes.
- Code/weight licensing remains an explicit owner decision. No open-source license
  is assigned by this initial implementation.
- General language capability is the research goal. Domain specialization can be
  evaluated later and should not silently replace it.

See [evaluation.md](evaluation.md) for experimental controls and
[architecture.md](architecture.md) for implemented scope and scientific limits.
