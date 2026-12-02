# M1 corpus studies

This increment supports longer, configured training studies without changing
Elliot's M0 equations, checkpoint contract or Rust inference. The earlier smoke
suite remains available unchanged. The new `study` command addresses two limits
of that suite: a large document could consume a short training budget, and a
global evaluation cap could score only the first held-out document's prefix.

## What is implemented

- Configurable model dimensions, seeds, training budgets, learning rates,
  validation checkpoints and inference measurement lengths.
- Corpus-only training with one bounded random span per shuffled document per
  round. Each span resets state; gradients are truncated between chunks.
- Fixed evaluation windows spread across **every** validation/test document,
  with bounded preceding context consumed but excluded from loss.
- Separate document and domain losses, actual data exposure/coverage, initial
  validation loss and validation learning curves. Final weights are selected by
  the predeclared training budget, not by validation or test performance.
- A smoothed byte-frequency reference learned only from training documents.
- Parameter matching and a separate matrix-compute proxy including actual
  attention history lengths, document resets and partial final spans.
- A protocol snapshot written before training, finite JSONL records, fresh-process
  inference memory/latency measurements, and reports that retain failed runs.
- Offline corpus preparation from pinned local source files, preserving notices.

Training data and generated checkpoints remain outside Git. No corpus content is
executed. These commands do not make network requests or download models/data.

## Prepare the pinned programming pilot

The recipe selects 24 complete files from CPython **v3.12.0**, commit
`0fb18b02c8ad56299d6a2910be0bab8ad601ef24`: twelve tutorial documentation files
and twelve Python standard-library source files. Each domain has eight train,
two validation and two test documents. Source paths and SHA-256 values are pinned
in [the recipe](../configs/corpora/cpython-pilot-v1.json), before model results.

This is a narrow programming-domain pilot. Documentation is raw reStructuredText,
including code examples and markup; source files retain comments and docstrings.
It is not a representative general-language corpus or executable coding benchmark.
Document splits prevent identical-file leakage; common phrases, examples and
related concepts can remain across documents from the same project.

Python's [published licensing information](https://docs.python.org/3.12/license.html)
covers its software and documentation, with additional terms for some incorporated
components. The recipe preserves upstream `LICENSE`, `Doc/license.rst`,
`Doc/copyright.rst`, existing file notices, source provenance and an attribution/
modification statement. Selected source bytes are unchanged. This does not assign
a license to Elliot's own code or weights.

Obtain that source revision explicitly, or supply an existing matching local
checkout. For example, the following is a **manual** network operation:

```bash
git clone --depth 1 --branch v3.12.0 https://github.com/python/cpython.git data/cpython-source
```

Then prepare locally; all selected hashes must match:

```bash
python -m elliot.evaluation prepare-corpus \
  --recipe configs/corpora/cpython-pilot-v1.json \
  --source-root data/cpython-source --output data/cpython-pilot-v1
```

The output contains the manifest, byte-identical selected documents, preserved
notices, attribution and a preparation receipt. It is published to the requested
directory only after verification. An existing output directory, hash mismatch,
path escape or source symlink outside the supplied root is rejected. Preparation
limits are 128 documents, 16 notices, 16 MiB per file and 32 MiB total copied data.
The optional `domain` and `sha256` fields also work in ordinary corpus manifests.
Legacy manifests without them retain their original corpus identity.

## Run a configured study

```bash
python -m elliot.evaluation study \
  --config configs/studies/cpython-pilot-v1.json \
  --manifest data/cpython-pilot-v1/manifest.json \
  --output artifacts/cpython-pilot-v1
```

The [pilot configuration](../configs/studies/cpython-pilot-v1.json) fixes five
models (Elliot R=1/2/4, GRU and Transformer), three seeds, two budget families,
8,192 reference training targets, 32-target gradient chunks, 256-target sampled
sequences and AdamW learning rate 0.003. Every model trains from scratch. Validation
is measured before training, at approximately one quarter of its budget, and at
the final budget. Intermediate marks are observed at the first optimizer boundary
at or after the requested count; the actual count is recorded.

For this corpus, each split's four held-out documents contribute four disjoint
128-target scored windows: **2,048 targets per split**, with up to 32 warmup bytes
per window. The same windows and test examples are used for every candidate/seed.
Window identities, offsets, actual target counts and coverage are retained. The
scores estimate these sampled windows, not the entire corpus or all possible
contexts. Byte windows can start inside a multi-byte UTF-8 character; the model's
vocabulary is individual bytes. State resets and context limits are explicit.

No synthetic task examples are mixed into this study's training. Recall, copying,
reversal and addition are reported as **untrained transfer probes**, not as a
trained reasoning benchmark. A zero score does not isolate a reasoning defect.
Their examples repeat across runs, so pooled trials are not independent examples.

The unigram reference uses Laplace smoothing of 1 and counts **all training bytes**.
It has no held-out exposure, but its data access differs from the budgeted neural
models; it is a useful diagnostic, not a matched-compute competitor. Uniform byte
prediction gives 8 bits per byte. Lower loss on code bytes does not establish that
the model can write correct programs.

## Budgets, resources and limits

`parameters` requires every actual parameter count to be within 5% of the named
reference and gives every model the same training-target budget/input stream for
each seed. `matrix_compute_proxy` finds the longest prefix of that stream fitting
the reference proxy budget. Per-seed sample offsets are independent of final
budget length; budgets therefore extend the same stream rather than resampling it.

The matrix proxy is **3 × (forward linear-map MACs + forward attention MACs)**.
Attention uses actual within-span positions and each model's history cap. Recorded
training counts are checked against the frozen plan. Three is an estimate for
forward plus backward; norms, nonlinearities, optimizer work and history-gradient
differences are excluded. This remains a proxy, **not full FLOPs or equal wall
time**. Optimization-step wall time and validation time are recorded separately.

Each inference measurement uses a fresh process that never trained. Its memory
includes checkpoint loading and the interpreter/runtime but excludes the parent
controller and OS file cache. Training high-water RSS includes initialization
and validation learning curves; it is measured before later serialization and
test scoring. Warm prompt/first-output/response timings and raw repetitions use
the existing [M1 definitions](m1-evaluation.md). No GPU memory is claimed in this
CPU-only study, and no desktop/onboard deployment is qualified by it.

Configurations reject unknown fields, nonfinite limits, duplicate names/seeds,
unsupported dimensions and excessive budgets. Limits include 128 documents,
100 runs, 1,000,000 training targets per run, 262,144 scored-plus-warmup inputs per
evaluation split and the existing capped worker request/result files. Every domain
must be present in all three splits. The checked-in pilot limits workers to
180 seconds and the full worker phase to 1,800 seconds. This is a bounded local
CPU experiment; it does not provision external compute. Training resources remain
separate from the 8–16 GB inference objective.

## Outputs and validation

`protocol.json` freezes the source/config/corpus identities, candidate budgets,
unigram counts and all evaluation windows **before** training. `runs.jsonl` keeps
individual records and errors; `summary.json` records suite completion; `report.md`
shows domain losses, learning progress, resource measurements and task probes.
Failures remain visible and make the command exit nonzero. Existing output
directories are never silently reused. A rerun requires a fresh output directory.

```bash
python -m elliot.evaluation report \
  --records artifacts/cpython-pilot-v1/runs.jsonl --output artifacts/cpython-report.md
python scripts/check_parity.py \
  --checkpoint artifacts/cpython-pilot-v1/checkpoints/parameters-elliot-r2-seed7.json
```

The old and new evaluation protocols cannot be combined into one report: their
sampling, context and training mixtures differ. Offline tests cover per-document
sampling, prefix-consistent budgets, scoring after warmup, domain weighting,
training-only reference counts, matrix accounting, input validation, preparation
and end-to-end command/report behavior. CI runs a small authored-data study and
checks a newly produced Elliot checkpoint against Rust. The public corpus is not
downloaded in CI.

The first pinned public-source pilot completed all 30 runs. See
[the verification and results](m1-corpus-verification.md) for source identities,
individual machine-readable records and the measured comparison. Held-out byte
learning improved, but an overall efficiency advantage was not demonstrated.

This increment remains M1. Broader corpora, larger and better-tuned candidates,
executable coding tasks, stronger duplicate detection, full compute accounting
and measurements on target hardware remain open before any claim of superiority
or advancement to adaptive computation.
