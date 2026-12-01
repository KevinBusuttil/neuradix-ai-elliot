# Neuradix AI Efficient LLM Elliot

This repository is part of the Neuradix AI Efficient LLM Elliot project.

## Project direction

Elliot researches a language-model architecture with explicitly bounded inference
state and a shared recurrent computation core. Python and Rust implement the same
model contract: Python is the training and experimental reference; Rust is the
portable inference implementation. Read `docs/architecture.md`,
`docs/model-format.md`, and `docs/roadmap.md` before changing the model.

- Train Elliot's own weights. Treat existing models as research references or
  evaluation baselines. Preserve the goal of an original architecture experiment.
- Separate implemented behavior, measured results, research hypotheses, and future
  proposals. Never claim GPT-level quality, novelty, or speed without evidence.
- Preserve the bounded-state inference contract. Distinguish tensor payload bytes
  from process RSS, accelerator memory, load-time peaks, and training memory.
- Match Python and Rust using the same exported weights and test fixtures with a
  documented numerical tolerance. Do not expect independently seeded runs to match.
- Advance one measurable milestone at a time. Adaptive halting, learned long-term
  memory, and paged experts are later experiments, not working features of M0.
- Keep datasets, credentials, personal/client data, downloaded models, checkpoints,
  and large generated results out of source control. Tiny synthetic test fixtures
  are permitted when clearly labelled as such.
- Preserve license notices. Do not choose a license for the owner's code or weights
  without an explicit decision.
- For changes to numerical code, run the focused Python/Rust tests and cross-language
  parity check. Report unavailable tooling or unexecuted checks accurately.

The user's current instructions take precedence over this project guidance.
