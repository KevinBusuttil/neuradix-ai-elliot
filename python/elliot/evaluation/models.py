"""Conventional CPU reference baselines; one causal pre-norm Transformer block."""

from dataclasses import asdict, dataclass
import math

import torch
from torch import nn

from elliot.model import ElliotConfig, ElliotModel


@dataclass(frozen=True)
class ModelSpec:
    family: str = "elliot"
    hidden: int = 32
    embedding: int = 16
    depth: int = 2
    window: int = 16
    context: int = 128
    feedforward: int = 64

    def __post_init__(self):
        if self.family not in ("elliot", "gru", "transformer"):
            raise ValueError("unknown model family")
        for name in ("hidden", "embedding", "depth", "window", "context", "feedforward"):
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= 4096:
                raise ValueError(f"invalid model dimension {name}")
        if self.family == "transformer" and self.hidden % 2:
            raise ValueError("Transformer width must be even")
        if (self.hidden > 256 or self.embedding > 256 or self.feedforward > 1024
                or self.depth > 16 or self.context > 2048 or self.window > 2048):
            raise ValueError("configuration exceeds the small M1 experiment limits")

    def to_dict(self):
        return asdict(self)


def detach(state):
    if state is None:
        return None
    if hasattr(state, "detach"):
        return state.detach()
    return tuple(detach(x) if isinstance(x, (tuple, torch.Tensor)) else x for x in state)


def state_bytes(state):
    if state is None:
        return 0
    if isinstance(state, torch.Tensor):
        return state.numel() * state.element_size()
    if hasattr(state, "tensor_bytes"):
        return state.tensor_bytes
    if isinstance(state, tuple):
        return sum(state_bytes(x) for x in state)
    return 0


class StreamingBaseline(nn.Module):
    def forward(self, tokens, state=None):
        outputs = []
        for token in tokens:
            logits, state = self.step(int(token), state)
            outputs.append(logits[0])
        return torch.stack(outputs), state


class GRUBaseline(StreamingBaseline):
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        self.embedding = nn.Embedding(256, spec.embedding)
        self.cell = nn.GRUCell(spec.embedding, spec.hidden)
        self.output = nn.Linear(spec.hidden, 256)

    def step(self, token, state=None):
        token = torch.tensor([int(token)], dtype=torch.long, device=self.embedding.weight.device)
        if state is None:
            state = self.embedding.weight.new_zeros((1, self.spec.hidden))
        state = self.cell(self.embedding(token), state)
        return self.output(state), state


class TransformerBaseline(StreamingBaseline):
    """One head, sinusoidal absolute positions, pre-norm, GELU, cached causal KV.

    Cache retains at most spec.context entries. No dropout. Same token-wise
    reference execution during training and evaluation, not optimized serving.
    """
    def __init__(self, spec):
        super().__init__()
        self.spec = spec
        d = spec.hidden
        self.embedding = nn.Embedding(256, d)
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.final_norm = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.attention_out = nn.Linear(d, d)
        self.ff1, self.ff2 = nn.Linear(d, spec.feedforward), nn.Linear(spec.feedforward, d)
        self.output = nn.Linear(d, 256)
        self.register_buffer("frequencies", torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000) / d)))

    def step(self, token, state=None):
        d = self.spec.hidden
        if state is None:
            state = (self.embedding.weight.new_empty((0, d)),
                     self.embedding.weight.new_empty((0, d)), 0)
        keys, values, position = state
        token = torch.tensor([int(token)], dtype=torch.long, device=self.embedding.weight.device)
        angles = position * self.frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten()[None, :]
        x = self.embedding(token) * math.sqrt(d) + encoding
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        keys = torch.cat((keys, k), dim=0)[-self.spec.context:]
        values = torch.cat((values, v), dim=0)[-self.spec.context:]
        weights = torch.softmax(q @ keys.T / math.sqrt(d), dim=-1)
        x = x + self.attention_out(weights @ values)
        x = x + self.ff2(torch.nn.functional.gelu(self.ff1(self.norm2(x))))
        return self.output(self.final_norm(x)), (keys, values, position + 1)


def make_model(spec: ModelSpec, seed=0):
    if spec.family == "elliot":
        return ElliotModel(ElliotConfig(256, spec.embedding, spec.hidden, spec.window, spec.depth), seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return GRUBaseline(spec) if spec.family == "gru" else TransformerBaseline(spec)


def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


def dense_macs_per_token(spec: ModelSpec) -> int:
    """Declared linear-map MAC proxy, excludes attention/norm/nonlinear ops.

    Training proxy uses 3x forward MACs. This is NOT a measured FLOP count;
    attention cost and cached-history gradients vary with context/truncation.
    """
    d, e = spec.hidden, spec.embedding
    if spec.family == "elliot":
        return 2 * e * d + e * 256 + (5 + 2 * spec.depth) * d * d
    if spec.family == "gru":
        return 3 * (e * d + d * d) + 256 * d
    return 4 * d * d + 2 * d * spec.feedforward + 256 * d


def comparison_specs():
    return [ModelSpec(depth=r) for r in (1, 2, 4)] + [
        ModelSpec(family="gru", hidden=20),
        ModelSpec(family="transformer", hidden=16)]
