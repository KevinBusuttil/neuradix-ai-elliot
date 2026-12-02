"""Exact float32 reference for docs/model-format.md.

Use torch.inference_mode() for bounded-state inference: model.eval() alone does
not disable autograd. Training retains its unrolled activation graph; detach
ElliotState between truncated-backpropagation chunks.
"""

from dataclasses import asdict, dataclass, fields
import math
from typing import Mapping, Sequence

import torch
from torch import Tensor, nn


@dataclass(frozen=True)
class ElliotConfig:
    vocab_size: int = 256
    embedding_dim: int = 16
    hidden_dim: int = 32
    window_size: int = 16
    recurrent_steps: int = 2

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{field.name} must be a positive integer")
        if self.vocab_size < 2:
            raise ValueError("vocab_size must be at least 2")

    @classmethod
    def from_dict(cls, data: Mapping) -> "ElliotConfig":
        expected = {field.name for field in fields(cls)}
        if not isinstance(data, dict) or set(data) != expected:
            raise ValueError(f"config must contain exactly {sorted(expected)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

    def weight_shapes(self) -> dict[str, tuple[int, ...]]:
        v, e, d = self.vocab_size, self.embedding_dim, self.hidden_dim
        return {
            "embedding": (v, e), "projection": (e, d),
            "query": (d, d), "key": (d, d), "value": (d, d),
            "gate_input": (d, d), "gate_hidden": (d, d), "gate_bias": (d,),
            "candidate_input": (d, d), "candidate_hidden": (d, d),
            "candidate_bias": (d,), "output_bias": (v,),
        }

    @property
    def parameter_count(self) -> int:
        return sum(math.prod(shape) for shape in self.weight_shapes().values())

    @property
    def state_bytes_per_sequence(self) -> int:
        """Persistent float32 tensor payload, excluding overhead/temporaries."""
        return 4 * (self.hidden_dim + 2 * self.window_size * self.hidden_dim)


@dataclass(frozen=True)
class ElliotState:
    hidden: Tensor
    keys: Tensor
    values: Tensor
    valid_tokens: int = 0

    def detach(self) -> "ElliotState":
        return ElliotState(self.hidden.detach(), self.keys.detach(),
                           self.values.detach(), self.valid_tokens)

    @property
    def tensor_bytes(self) -> int:
        return sum(t.numel() * t.element_size()
                   for t in (self.hidden, self.keys, self.values))


class ElliotModel(nn.Module):
    def __init__(self, config: ElliotConfig | None = None, seed: int = 0) -> None:
        super().__init__()
        self.config = config or ElliotConfig()
        generator = torch.Generator(device="cpu").manual_seed(seed)
        weights = {}
        for name, shape in self.config.weight_shapes().items():
            if name.endswith("bias"):
                tensor = torch.zeros(shape, dtype=torch.float32)
            else:
                scale = 1.0 / math.sqrt(shape[0] if name != "embedding" else shape[1])
                tensor = torch.randn(shape, generator=generator, dtype=torch.float32) * scale
            weights[name] = nn.Parameter(tensor)
        self.weights = nn.ParameterDict(weights)

    def initial_state(self, batch_size: int = 1) -> ElliotState:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        w = self.weights["embedding"]
        d, window = self.config.hidden_dim, self.config.window_size
        return ElliotState(w.new_zeros((batch_size, d)),
                           w.new_zeros((batch_size, window, d)),
                           w.new_zeros((batch_size, window, d)))

    def _steps(self, recurrent_steps: int | None) -> int:
        steps = self.config.recurrent_steps if recurrent_steps is None else recurrent_steps
        if type(steps) is not int or steps < 1:
            raise ValueError("recurrent_steps must be a positive integer")
        return steps

    def _validate_state(self, state: ElliotState, batch_size: int) -> None:
        c = self.config
        shapes = ((batch_size, c.hidden_dim), (batch_size, c.window_size, c.hidden_dim))
        if (tuple(state.hidden.shape) != shapes[0]
                or tuple(state.keys.shape) != shapes[1]
                or tuple(state.values.shape) != shapes[1]):
            raise ValueError("state shape does not match model and batch size")
        if type(state.valid_tokens) is not int or not 0 <= state.valid_tokens <= c.window_size:
            raise ValueError("invalid state valid_tokens")
        reference = self.weights["embedding"]
        for tensor in (state.hidden, state.keys, state.values):
            if tensor.dtype != reference.dtype or tensor.device != reference.device:
                raise ValueError("state dtype/device must match model")

    def _tokens(self, tokens: Tensor | Sequence[int] | int) -> Tensor:
        if isinstance(tokens, Tensor):
            if tokens.dtype not in (torch.int32, torch.int64):
                raise ValueError("token IDs must be integer tensors")
            result = tokens.to(device=self.weights["embedding"].device, dtype=torch.long)
        else:
            values = [tokens] if type(tokens) is int else tokens
            if not isinstance(values, (list, tuple)) or any(type(x) is not int for x in values):
                raise ValueError("token IDs must be integers")
            result = torch.tensor(values, dtype=torch.long, device=self.weights["embedding"].device)
        if result.numel() and (int(result.min()) < 0 or int(result.max()) >= self.config.vocab_size):
            raise ValueError("token ID outside vocabulary")
        return result

    def step(self, tokens: Tensor | Sequence[int] | int, state: ElliotState | None = None,
             recurrent_steps: int | None = None) -> tuple[Tensor, ElliotState]:
        """Consume one token per batch item; return [batch,vocab] next-token logits."""
        steps = self._steps(recurrent_steps)
        token_ids = self._tokens(tokens)
        if token_ids.ndim != 1 or token_ids.numel() == 0:
            raise ValueError("step requires a nonempty one-dimensional token batch")
        state = self.initial_state(len(token_ids)) if state is None else state
        self._validate_state(state, len(token_ids))
        w = self.weights
        x = w["embedding"][token_ids] @ w["projection"]
        q, k, v = x @ w["query"], x @ w["key"], x @ w["value"]
        keys = torch.cat((state.keys[:, 1:, :], k[:, None, :]), dim=1)
        values = torch.cat((state.values[:, 1:, :], v[:, None, :]), dim=1)
        valid = min(state.valid_tokens + 1, self.config.window_size)
        scores = torch.einsum("bd,bwd->bw", q, keys[:, -valid:, :]) / math.sqrt(self.config.hidden_dim)
        attention = torch.softmax(scores, dim=-1)
        a = torch.einsum("bw,bwd->bd", attention, values[:, -valid:, :])
        u, h = x + a, state.hidden
        gate_input = u @ w["gate_input"] + w["gate_bias"]
        candidate_input = u @ w["candidate_input"] + w["candidate_bias"]
        for _ in range(steps):
            gate = torch.sigmoid(gate_input + h @ w["gate_hidden"])
            candidate = torch.tanh(candidate_input + h @ w["candidate_hidden"])
            h = (1 - gate) * h + gate * candidate
        logits = (h @ w["projection"].T) @ w["embedding"].T + w["output_bias"]
        return logits, ElliotState(h, keys, values, valid)

    def forward(self, tokens: Tensor | Sequence[int], state: ElliotState | None = None,
                recurrent_steps: int | None = None) -> tuple[Tensor, ElliotState]:
        """Reference unroll: [T] -> [T,V], [B,T] -> [B,T,V].

        This intentionally collects outputs and training graphs. For streamed
        bounded-memory inference call step() in torch.inference_mode() instead.
        """
        token_ids = self._tokens(tokens)
        single = token_ids.ndim == 1
        if single:
            token_ids = token_ids[None, :]
        if token_ids.ndim != 2 or token_ids.shape[0] < 1:
            raise ValueError("forward requires [time] or [batch,time] token IDs")
        self._steps(recurrent_steps)
        state = self.initial_state(token_ids.shape[0]) if state is None else state
        self._validate_state(state, token_ids.shape[0])
        outputs = []
        for token in token_ids.unbind(dim=1):
            logits, state = self.step(token, state, recurrent_steps)
            outputs.append(logits)
        logits = (torch.stack(outputs, dim=1) if outputs else
                  self.weights["embedding"].new_empty((token_ids.shape[0], 0, self.config.vocab_size)))
        return (logits[0] if single else logits), state
