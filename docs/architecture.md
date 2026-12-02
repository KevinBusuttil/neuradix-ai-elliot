# Elliot architecture

The [project policy](project-policy.md) governs general-purpose capability,
deployment goals and optional integration boundaries. This document describes the
implemented mathematical architecture and its current evidence.

## Purpose and status

Neuradix AI Efficient LLM Elliot investigates whether a language model can obtain
useful reasoning and language capabilities while keeping its inference working
state bounded. The project includes Python and Rust implementations of the same
neural computation, trained from scratch. M0 is a tiny executable research
foundation; it is not a trained assistant or a validated efficient LLM.

The broad design combines parameter sharing across computation steps, a fixed
local window, recurrent state, and eventually experiments with selective memory.
Each component must earn its place through measurement. The project has no
validated claim of novel architecture, superiority to Transformers, or GPT-class
capability. Earlier estimates of achievable RAM or GPT-5.5 performance were
hypothetical, not forecasts. The confirmed hardware target and broad capability
objective are recorded in the project policy; they are research requirements,
not measured results.

## Implemented M0 computation

```mermaid
flowchart TD
  A["UTF-8 byte token"] --> B["Factorized embedding"]
  B --> C["Fixed local attention window"]
  B --> D["Shared gated recurrent core"]
  C --> D
  S["Previous token state"] --> D
  D -->|"R configured steps"| D
  D --> E["Commit next token state"]
  E --> F["Tied factorized readout"]
  F --> G["Next-token logits"]
```

M0 uses a byte vocabulary (256 entries for text), factorized embedding, one-head
local attention, and a gated recurrent update. The core is applied R times to
each token with the same parameters. Keys and values are projected from the
current token embedding and appended once per token. Only the latest W pairs
are retained; no cache is created for each depth iteration. Output weights are
tied to the embedding and projection.

All equations, matrix orientation, state lifecycle, and checkpoint requirements
are specified in [model-format.md](model-format.md). That document is the shared
contract for both implementations. There is deliberately no learned halting,
normalization layer, positional embedding, or separate learned memory matrix in
this first candidate. The temporal recurrent path carries order information.

The default smoke configuration is V=256, E=16, D=32, W=16, R=2. It contains
12,096 trainable scalars (48,384 bytes of float32 weights). Its fixed persistent
tensor state per sequence is 4,224 bytes, excluding all runtime overhead.
These are dimensions chosen for a cheap correctness experiment, not a proposed
deployment model size.

## What is actually bounded

Let V be vocabulary size, E embedding dimension, D hidden dimension, W the local
window, R recurrent depth, T total streamed tokens, and B concurrent sequences.

```
parameters = V*E + E*D + 7*D*D + 2*D + V
state float32 bytes = 4*B*(D + 2*W*D)
```

For fixed dimensions and batch/concurrency, persistent inference state does not
grow with T or R. The local attention work per token is proportional to W*D;
core matrix work grows approximately with R*D^2. More recurrent steps therefore
cost time without adding copies of the shared weights. They are not guaranteed
to improve quality, especially outside the depth distribution used in training.

The memory formula is a payload calculation. It excludes Python/Rust runtime
overhead, temporary tensors, output buffers, allocator reserves, model-loading
copies, and accelerator context. A hard machine-RAM limit requires profiling
and an operating-system/container budget in addition to this architecture. The
prototype JSON checkpoint format is readable but unsuitable for large models:
parsing and copying can make its loading peak larger than the steady state.

Rust's scalar inference implementation is a portable numerical reference. Its
initial purpose is behavioral parity and explicit state management; it is not
an optimized CPU/GPU backend and has no claimed speed advantage over PyTorch.

## Training is a different memory problem

Python/PyTorch provides differentiable training. During backpropagation, the
autograd graph retains intermediate activations across tokens and recurrent
steps. Fixed inference state does not bound that graph. Use truncated chunks,
detach state between chunks, and report chunk length, batch size, depth, optimizer
state, and device memory. Detaching restricts the range of gradient propagation.

Use inference mode or no-grad for evaluation that measures bounded memory;
`model.eval()` alone does not disable autograd. Reset the state at independent
sequence and train/evaluation boundaries. Do not retain all outputs when
measuring the streaming model's working memory.

## Python and Rust responsibilities

| Component | Python | Rust |
| --- | --- | --- |
| Same neural forward equations | Yes | Yes |
| Gradient-based training | M0 reference | Future milestone |
| Shared versioned weights | Export/import | Import |
| Stateful streaming inference | Yes | Yes |
| Production optimized kernels | Future work | Future work |
| Independent model architecture | No: one contract | No: one contract |

Both implementations must agree on logits and hidden state from the same weights
within a documented float32 tolerance. Matching generated text alone is too weak
a check; tiny logit differences can leave the greedy output unchanged.

## Later research, not implemented promises

1. **Adaptive computation:** train a halt policy only after fixed-depth comparisons
   show an advantage. A halt probability is not confidence that an answer is true.
2. **Selective learned memory:** add bounded slots and retrieval tasks that reveal
   forgetting. Finite state cannot store arbitrary past text losslessly.
3. **Memory-aware routing:** enforce capacity through allocation checks; investigate
   differentiable resource proxies only for learned choices. A penalty on a fixed
   byte allocation has no useful gradient with respect to the model weights.
4. **Paged experts:** consider only after the core is useful. Total parameters,
   active parameters, resident bytes, load buffers, storage bandwidth, and cache
   misses are separate quantities. Sparse activation alone saves no resident RAM.

Prior research already covers shared depth, recurrent state, adaptive computation,
and latent reasoning. See [references.md](references.md). Elliot's contribution,
if any, must come from a demonstrated implementation/training/evaluation result.
