# Evaluation protocol

Status: research protocol. The CPU M1 harness now implements the first controlled
comparisons; see [commands and limitations](m1-evaluation.md). Its miniature
fixture is **not evidence of useful language or reasoning capability**. In
particular, the dense-linear compute proxy is not a full FLOP match. The broader
criteria below remain the research target. M0 implements the equations in [model-format.md](model-format.md).
Passing M0 demonstrates a working research foundation; it does not demonstrate
general reasoning, architectural superiority, or a useful pretrained LLM.

## Record every experiment

Record the commit, model-format version, full configuration, checkpoint hash,
dataset version/hash and license, split construction, seeds, training tokens,
optimizer and schedule, numerical precision, hardware, software versions,
batch size, truncation length, recurrent depth, and elapsed time. Keep large
checkpoints and datasets outside Git. Store small machine-readable result
summaries with the command that produced them when publishing an experiment.

Separate training, validation, and test data. Choose hyperparameters and stopping
rules using validation data; report the frozen test set only after those choices.
Synthetic tasks need disjoint examples and explicit difficulty/length splits.

## M0: mechanics and trainability

The release gate is a reproducible small CPU experiment plus focused tests:

| Check | Acceptance evidence |
| --- | --- |
| Forward contract | Consume a token, append its key/value once, attend over valid window entries including that token, perform R shared updates, and commit one recurrent state. |
| Trainability | A fixed, learnable synthetic next-token task reduces loss under a documented small training budget; gradients are finite and reach the recurrent and embedding parameters. This is a learning smoke check, not a held-out capability result. |
| Streaming | Token-by-token and chunked evaluation agree when given the same input order, initial state, and depth. Reset restores the initial behavior; independent sessions do not share state. |
| Window behavior | Exercise empty initial history, W=1, partially filled history, and several complete window wraps. No evicted history remains in the attention input. |
| Python/Rust parity | Export one checkpoint, feed identical token IDs, and compare logits and recurrent state after every token, including tokens beyond W. Use `atol=1e-5`, `rtol=1e-4`; fail on nonfinite output. |
| Checkpoint validation | Reject unsupported versions, malformed configuration, missing/extra weights, wrong shapes/lengths, and nonfinite numbers. Successful reload preserves output. |
| Persistent tensors | State capacity stays `4*(D + 2*W*D)` bytes per sequence in float32, apart from bounded bookkeeping. Changing R does not change parameter count or persistent state capacity. |

Run streaming memory checks with successively longer inputs while retaining only
the current output. Disable gradient recording during inference. A training
forward pass can retain an autograd graph even when its visible state has fixed
shape; detach state between truncated-backpropagation chunks. The M0 memory
claim concerns persistent numeric payload, not a ceiling on total process RAM.

Python/Rust parity uses exported weights, not independently seeded initializers.
Floating-point tolerance is intentional; universal bitwise equality is not a
requirement. A random-weight parity fixture is clearly labelled untrained and
must not be presented as a trained model.

## M1: evidence of useful trade-offs

Evaluate at least these families of tasks:

- **Language modeling:** held-out next-token loss and bits per byte on a licensed,
  documented corpus. Use a common tokenizer for direct token-loss comparisons;
  perplexities from different tokenizations are not directly comparable.
- **Memory:** associative recall with distractors, varying distances, and contexts
  longer than the local window. Record failures as capacity/retention evidence.
- **Algorithmic tasks:** copying, reversal, and arithmetic with exact-match scoring.
  Separate seen-length tests from length and difficulty extrapolation.
- **Depth:** compare R=1 against several fixed depths. Evaluate extra inference
  steps separately from the training-depth distribution; more steps may reduce
  quality. Select depth using validation data, not the test results.

Use a simple gated recurrent baseline and a causal Transformer baseline, with
documented configurations and comparable tuning effort. Include local-attention
and no-attention ablations when making claims about Elliot's local window.

Perform **separate** comparisons at approximately equal trainable parameters and
at approximately equal training compute. Matching parameter counts does not match
compute when a block is reused. Report training tokens and compute estimates
with their assumptions; wall time depends on kernel implementation and hardware.
At inference, compare quality against both latency and peak memory rather than
reporting a single favorable score. Include training costs when claiming overall
efficiency.

Run at least three training seeds for a reported architectural comparison and
show individual results plus mean and variation. Keep evaluation inputs fixed
across models. Report sample counts, uncertainty for accuracy estimates, and
negative results. A single tiny synthetic task does not establish language-model
scaling or broad reasoning capability.

## Resource measurements

Report these separately; none substitutes for the others:

| Quantity | What it establishes |
| --- | --- |
| Parameter and persistent-state tensor bytes | The analytical payload of the model contract. |
| Temporary tensors and logits | Working storage beyond persistent state. |
| Process RSS and peak RSS | Runtime, allocator, loaded libraries, tensors, and loading overhead on the measured host. |
| Accelerator allocated/reserved memory | Device-specific memory use, distinct from host RAM. |
| Training peak memory | Parameters, optimizer state, gradients, and unrolled activations at the stated batch/chunk/depth. |
| Latency and throughput | Separate prompt processing, first output, and steady-state generation; report warm/cold conditions and batch size. |

Measure total-process memory with an OS-level facility or external sampler and
record the sampling interval and platform. Python allocation tracing alone is
not a complete measure of native tensor allocations. Prototype JSON checkpoint
loading may temporarily retain multiple copies; measure this peak separately.

Paged experts are a later milestone. If implemented, additionally report bytes
read, cache hit rate, major page faults, load-time peaks, device transfers, and
cold/warm latency. Do not equate active parameter count with resident memory.

## Advancement rule

Advance from M0 only after its contract, training smoke check, and parity gates
pass. Advance toward larger models after repeated M1 comparisons show a useful
quality/memory/latency trade-off, or a concrete failure has motivated a revised
architecture. Publish the evidence and limitations before claiming an advantage.
