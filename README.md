# Neuradix AI Elliot

**An experimental language model with bounded inference state and shared recurrent
computation, implemented in Python and Rust.**

Elliot is the Neuradix AI Efficient LLM research project. We are developing and
training the neural model itself. The first milestone, **M0**, is a small runnable
prototype that lets us test the mathematics, training, state handling, and
cross-language agreement before attempting meaningful-scale language learning.

**Current status:** M0 research foundation plus an M1 controlled-evaluation
harness. It can train from scratch, compare small recurrent and Transformer
baselines, and run Elliot's exported weights in both languages. It is not a pretrained assistant, and
no superiority, novel-architecture, or GPT-class capability claim has been proved.

## Project policy

Future implementation follows the [Elliot project policy](docs/project-policy.md):
a general-purpose low-RAM core for everyday use and software programming, with
optional application integrations including the Neuradix Robotics Platform.
The initial inference target is an ordinary 8–16 GB computer, with local SSD
allowed and minimal extra delay. These are research goals, not measured results.

Developers and coding agents must read [AGENTS.md](AGENTS.md) before making
implementation changes. [CLAUDE.md](CLAUDE.md) points to the same instructions.

## The first model

- Factorized byte embeddings with a tied next-token readout.
- A fixed local attention window and a fixed-size recurrent state.
- One gated recurrent core reused for a configurable number of steps per token.
- Python/PyTorch training, streaming inference, and checkpoint export/import.
- Rust CPU reference inference loading the exact same checkpoint.
- Strict checkpoint validation, numerical fixtures, and automated parity checks.

The tiny default has **12,096 parameters**. At float32 that is **48,384 bytes of
weight tensor payload** and **4,224 bytes of persistent state per sequence**.
These are not total RAM measurements: runtime, temporary buffers, loading and
training activations consume additional memory. Extra recurrent steps reuse the
weights and state capacity but increase computation.

Adaptive halting, a learned memory matrix, paged experts, quantization, and
optimized inference kernels are future experiments. The full original concept
is described in the roadmap; M0 establishes a testable subset.

## Quick start: Python

Requires Python 3.10+ and PyTorch. Start in a virtual environment. For a CPU-only
experiment, install PyTorch from its official CPU package index first:

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[evaluation]'
python -m unittest discover -s python/tests -v
python -m elliot train-smoke --steps 80 --output artifacts/smoke.json
python -m elliot inspect artifacts/smoke.json
python -m elliot generate artifacts/smoke.json --prompt abc --max-new-tokens 30
```

The smoke experiment learns a repeated artificial byte cycle. A falling loss
proves that the training path works; it does not demonstrate general language
understanding, reasoning, or held-out accuracy.

To train the prototype on a small local UTF-8 corpus you have permission to use:

```bash
python -m elliot train-text --input corpus.txt --output artifacts/model.json \
  --config configs/m0-tiny.json --steps 200 --chunk-length 32
```

This command streams bytes with truncated backpropagation, detaches state between
chunks, and resets at EOF. It does not create a held-out evaluation or split
independent documents automatically. See M1 before interpreting training losses
as evidence of quality. No external model or dataset is downloaded by Elliot.

## Quick start: Rust and numerical parity

Install the stable Rust toolchain, then run:

```bash
cargo test --workspace --locked
cargo build --workspace --locked
cargo run -p elliot-runtime -- inspect fixtures/tiny-model.json
cargo run -p elliot-runtime -- infer fixtures/tiny-model.json 1 5 2 8 3
python scripts/check_parity.py
python scripts/check_parity.py --checkpoint artifacts/smoke.json
```

`infer` emits one JSON line per token containing its next-token logits and the
new recurrent state. It accepts whitespace-separated token IDs on standard input
when none are supplied as arguments, and `--steps R` overrides recurrent depth.
The same binary can read newly trained checkpoints from Python. Rust training
and optimized serving are later milestones.

The committed fixture contains tiny **untrained** weights and reference
trajectories at depths 1, 2, and 4, including local-window eviction. The parity
script compares every logit and hidden-state value with float32 tolerances;
matching decoded text alone is insufficient.

## Quick start: M1 evaluation

Run the bounded, offline smoke suite for Elliot R=1/2/4, a GRU, and a causal
Transformer. It creates its own tiny authored fixture when no manifest is given:

```bash
python -m elliot.evaluation run --profile smoke --output artifacts/m1-smoke
python scripts/check_parity.py --checkpoint artifacts/m1-smoke/checkpoints/parameters-elliot-r2-seed7.json
```

The output contains checkpoints, machine-readable records and `report.md`.
It measures held-out byte loss, generated task answers, and fresh-process memory
and latency. The fixture establishes mechanics only. Use a documented local
corpus for a meaningful study; no dataset or model is downloaded automatically.
See [M1 usage and limits](docs/m1-evaluation.md) for manifests, a three-seed
comparison, checkpoint scoring, and exact measurement definitions.

For longer studies, use [configured corpus studies](docs/m1-corpus-studies.md).
They add balanced document sampling, per-domain scores, validation learning
curves and a pinned local-data recipe for a narrow Python documentation/code pilot.
The [30-run pilot results](docs/m1-corpus-verification.md) show held-out byte
learning but no demonstrated efficiency advantage; M1 research remains open.

[Task curricula](docs/m1-task-curriculum.md) add answer-only task training,
separate unseen/harder task tests and a restricted arithmetic-code exercise.
Paired corpus-only/mixed configurations retain language evaluation and count
prompt processing in the input and compute budgets.
The [18-run comparison](docs/m1-curriculum-verification.md) found very limited
task success and worse language loss with the tested mixture; reliable reasoning
and an overall efficiency advantage remain unproved.

## Project map

| Location | Purpose |
| --- | --- |
| [docs/project-policy.md](docs/project-policy.md) | Canonical product, resource and integration policy |
| [docs/architecture.md](docs/architecture.md) | Implemented design, memory formulas, limits and future experiments |
| [docs/model-format.md](docs/model-format.md) | Exact equations, weight shapes and versioned checkpoint contract |
| [docs/roadmap.md](docs/roadmap.md) | Milestones and the concrete next development task |
| [docs/evaluation.md](docs/evaluation.md) | Fair baselines, controls and acceptance criteria |
| [docs/m1-evaluation.md](docs/m1-evaluation.md) | Implemented M1 commands, data format and measurement limits |
| [docs/m1-corpus-studies.md](docs/m1-corpus-studies.md) | Configurable longer studies, document coverage and pinned local data |
| [docs/m1-verification.md](docs/m1-verification.md) | Thirty-run miniature study, validation and inconclusive results |
| [docs/m1-corpus-verification.md](docs/m1-corpus-verification.md) | Thirty-run CPython pilot, measured learning and baseline comparison |
| [docs/m1-task-curriculum.md](docs/m1-task-curriculum.md) | Mixed task training, held-out tests and a paired larger-model study |
| [docs/m1-curriculum-verification.md](docs/m1-curriculum-verification.md) | Eighteen-run curriculum comparison, language trade-off and limits |
| [docs/verification.md](docs/verification.md) | Recorded M0 checks and their limits |
| [docs/references.md](docs/references.md) | Primary research and implementation sources |
| [AGENTS.md](AGENTS.md) | Project guidance for future development sessions |
| `python/elliot/` | Differentiable model, training and CLI |
| `crates/elliot-runtime/` | Rust scalar inference and CLI |
| `configs/`, `fixtures/`, `scripts/` | Tiny configuration, shared vectors and parity check |

## Next research step

Diagnose the **M1 curriculum study's** low task accuracy and language trade-off,
with validation-selected training controls and broader documented data. The harness
includes parameter matching and a separate attention-aware matrix-compute proxy;
the latter does not match full FLOPs.
Repeated quality/memory/latency evidence is required before advancing to adaptive
computation or increasing scale. See [the implementation roadmap](docs/roadmap.md).

Existing research already explores recurrent depth, bounded recurrent state and
latent computation. Elliot's value must be demonstrated by experiments. The
repository currently assigns no code or model-weight license; that decision
remains with the owner.
