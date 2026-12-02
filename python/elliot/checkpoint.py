"""Strict, readable tiny-prototype exchange format; never load pickle."""

import json
import math
from pathlib import Path

import torch

from .model import ElliotConfig, ElliotModel

FORMAT = "elliot-m0-v1"


def checkpoint_dict(model: ElliotModel) -> dict:
    weights = {}
    for name, shape in model.config.weight_shapes().items():
        tensor = model.weights[name].detach().cpu().to(torch.float32)
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError(f"nonfinite parameter: {name}")
        weights[name] = {"shape": list(shape), "data": tensor.reshape(-1).tolist()}
    return {"format": FORMAT, "config": model.config.to_dict(), "weights": weights}


def save_checkpoint(model: ElliotModel, path: str | Path) -> None:
    path = Path(path)
    document = checkpoint_dict(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8")


def model_from_dict(document: dict) -> ElliotModel:
    if not isinstance(document, dict) or set(document) != {"format", "config", "weights"}:
        raise ValueError("checkpoint must contain exactly format, config, weights")
    if document["format"] != FORMAT:
        raise ValueError("unsupported checkpoint format")
    config = ElliotConfig.from_dict(document["config"])
    expected = config.weight_shapes()
    weights = document["weights"]
    if not isinstance(weights, dict) or set(weights) != set(expected):
        raise ValueError("checkpoint weight names do not match model contract")
    validated = {}
    for name, shape in expected.items():
        record = weights[name]
        if not isinstance(record, dict) or set(record) != {"shape", "data"}:
            raise ValueError(f"invalid tensor record: {name}")
        if (record["shape"] != list(shape)
                or not isinstance(record["shape"], list)
                or any(type(x) is not int for x in record["shape"])):
            raise ValueError(f"invalid shape for {name}")
        data = record["data"]
        if not isinstance(data, list) or len(data) != math.prod(shape):
            raise ValueError(f"invalid data length for {name}")
        if any(type(x) not in (int, float) or abs(x) > torch.finfo(torch.float32).max or not math.isfinite(x) for x in data):
            raise ValueError(f"nonfinite or invalid float32 data for {name}")
        validated[name] = torch.tensor(data, dtype=torch.float32).reshape(shape)
    model = ElliotModel(config)
    with torch.no_grad():
        for name, tensor in validated.items():
            model.weights[name].copy_(tensor)
    return model


def _unique_object(pairs: list) -> dict:
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"duplicate JSON key: {name}")
        result[name] = value
    return result


def load_checkpoint(path: str | Path) -> ElliotModel:
    with Path(path).open(encoding="utf-8") as handle:
        document = json.load(handle, object_pairs_hook=_unique_object)
    return model_from_dict(document)
