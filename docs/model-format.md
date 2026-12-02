# Elliot M0 model contract (version 1)

Status: small research prototype, not a pretrained general-purpose LLM.

## Configuration

JSON fields: `vocab_size`, `embedding_dim`, `hidden_dim`, `window_size`,
`recurrent_steps`. All are positive integers; `vocab_size >= 2`.
The CLI uses UTF-8 bytes, so text training/generation requires `vocab_size=256`.
Tests may use a smaller synthetic vocabulary. All tensor data are float32.

## Weights and layout

Matrices are row-major and use row-vector convention (`x @ W`). Exact names:

| Name | Shape |
| --- | --- |
| embedding | V, E |
| projection | E, D |
| query | D, D |
| key | D, D |
| value | D, D |
| gate_input | D, D |
| gate_hidden | D, D |
| gate_bias | D |
| candidate_input | D, D |
| candidate_hidden | D, D |
| candidate_bias | D |
| output_bias | V |

Total trainable scalar count: `V*E + E*D + 7*D*D + 2*D + V`.

## Token transition

Start each independent sequence with zero recurrent state `s` and empty local
history. Keep at most W projected keys and values. For token index i:

1. `x = embedding[i] @ projection`.
2. `q = x @ query`, `k = x @ key`, `v = x @ value`.
3. Append k,v ONCE, discard the oldest pair if the window exceeds W.
4. `a = softmax(q @ K.T / sqrt(D)) @ V_history` over valid entries only;
   softmax subtracts its maximum for stability. The current token is included.
5. `u = x + a`, `h = s`.
6. Repeat R times, using the SAME weights each time:
   `g = sigmoid(u @ gate_input + h @ gate_hidden + gate_bias)`;
   `n = tanh(u @ candidate_input + h @ candidate_hidden + candidate_bias)`;
   `h = (1-g)*h + g*n`.
7. Commit `s = h` ONCE. Next-token logits are
   `(h @ projection.T) @ embedding.T + output_bias` (tied factorized readout).

There is no learned halting, position embedding, norm, dropout, external memory,
or disk-backed expert in M0. Temporal recurrence preserves order; local attention
has no independent positional encoding. This is a deliberately small, testable
candidate, not a claim that this exact cell will scale successfully.

## State and memory

Persistent numeric payload per sequence is `4*(D + 2*W*D)` bytes at float32,
plus bounded integer bookkeeping. No per-depth cache is retained in inference.
This is NOT total RAM: weights, temporaries, logits, runtime/allocator overhead,
and the caller's retained inputs/outputs must be counted separately. Loading the
JSON prototype format can temporarily hold several copies. Training activation
memory grows with unrolled tokens and recurrent iterations; detach state between
truncated-backpropagation chunks. This does not train unlimited-range gradients.

## Exchange checkpoint

UTF-8 JSON object:

```json
{
  "format": "elliot-m0-v1",
  "config": {
    "vocab_size": 256,
    "embedding_dim": 16,
    "hidden_dim": 32,
    "window_size": 16,
    "recurrent_steps": 2
  },
  "weights": {
    "embedding": {"shape": [256, 16], "data": [0.0]}
  }
}
```

The above is a SCHEMA EXCERPT, not a valid complete checkpoint. Every listed
weight must appear with the exact shape and exactly the required number of
finite float32 values, flattened row-major. Reject unknown format versions,
missing/extra weights, bad shapes, invalid config, and nonfinite numbers.
No executable serialization or pickle is used. This readable exchange format
is only for tiny prototypes; use a specified binary format before scaling.

## Parity

Feed the same token IDs, checkpoint, and depth into both implementations.
Compare logits and recurrent state after every token, including a sequence
longer than W. Float32 target: absolute tolerance `1e-5`, relative `1e-4`.
Numerical closeness is required; bitwise equality is not. Reset and independent
sessions must not leak state. Increasing R must not increase parameter count
or persistent state capacity. Tests validate mechanics, not intelligence.
