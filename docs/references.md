# Research references

Elliot is an architecture experiment informed by existing work. Shared weights,
recurrent depth, bounded recurrent state, local attention, adaptive computation,
and external memory are established research directions. Combining ideas does
not by itself establish novelty or improved capability. M0's particular equations
are specified in [model-format.md](model-format.md); these references are related
work, not a claim that Elliot implements their full methods.

## Primary research

| Source | Relevance to Elliot |
| --- | --- |
| [Universal Transformers — Dehghani et al.](https://arxiv.org/abs/1807.03819) | Shared recurrent computation across depth and adaptive per-position halting. Establishes prior art for repeated application of one learned block. |
| [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach — Geiping et al.](https://arxiv.org/abs/2502.05171) | Direct precedent for language models that increase inference computation through recurrent latent updates. Its results motivate experiments; they do not predict Elliot's performance. |
| [PonderNet: Learning to Ponder — Banino et al.](https://arxiv.org/abs/2107.05407) | Learning how many computation steps to take. Relevant to a future adaptive-depth objective; M0 uses a fixed configured number of steps. |
| [Mamba: Linear-Time Sequence Modeling with Selective State Spaces — Gu and Dao](https://arxiv.org/abs/2312.00752) | Selective propagation and forgetting in recurrent sequence state, with a hardware-aware implementation. Elliot M0 is not a Mamba implementation. |
| [Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention — Katharopoulos et al.](https://proceedings.mlr.press/v119/katharopoulos20a.html) | Recurrent formulations of linear attention and their memory/computation properties. M0 instead uses a bounded local softmax-attention window. |

## Implementation references

- [PyTorch autograd mechanics](https://docs.pytorch.org/docs/stable/notes/autograd.html):
  evaluation mode and disabling gradient tracking are separate operations.
- [PyTorch inference mode](https://docs.pytorch.org/docs/stable/generated/torch.autograd.grad_mode.inference_mode.html):
  inference without autograd bookkeeping; it does not automatically call `eval()`.
- [PyTorch reproducibility notes](https://docs.pytorch.org/docs/stable/notes/randomness.html):
  reproducibility depends on software, hardware, algorithms, and seeds. Cross-language
  validation uses the same exported tensors and a numerical tolerance.

Consult the papers and original implementations before adopting further methods.
Record any reused code's source and license. No third-party model weights or
training corpora are included or licensed by this reference list.
