import copy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from elliot import ElliotConfig, ElliotModel, load_checkpoint, save_checkpoint
from elliot.checkpoint import checkpoint_dict, model_from_dict
from elliot.training import train_smoke, train_text


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.config = ElliotConfig(vocab_size=16, embedding_dim=4, hidden_dim=6,
                                   window_size=4, recurrent_steps=2)
        self.model = ElliotModel(self.config, seed=123)
        self.tokens = torch.tensor([1, 5, 2, 8, 3, 1, 15, 0, 6, 9, 2, 14, 4])

    def test_streaming_matches_chunked_and_batch(self):
        with torch.inference_mode():
            expected, end = self.model(self.tokens)
            first, state = self.model(self.tokens[:5])
            second, state = self.model(self.tokens[5:], state)
            torch.testing.assert_close(torch.cat((first, second)), expected)
            torch.testing.assert_close(state.hidden, end.hidden)
            torch.testing.assert_close(state.keys, end.keys)
            outputs = []
            state = self.model.initial_state()
            for token in self.tokens.tolist():
                logits, state = self.model.step(token, state)
                outputs.append(logits[0])
            torch.testing.assert_close(torch.stack(outputs), expected)
            batched, _ = self.model(self.tokens.repeat(2, 1))
            torch.testing.assert_close(batched[0], expected)
            torch.testing.assert_close(batched[1], expected)

    def test_future_tokens_do_not_change_prefix(self):
        with torch.inference_mode():
            original, _ = self.model(self.tokens)
            changed = self.tokens.clone()
            changed[6:] = 7
            altered, _ = self.model(changed)
            torch.testing.assert_close(original[:6], altered[:6], rtol=0, atol=0)

    def test_finite_gradients_reach_every_parameter(self):
        logits, _ = self.model(self.tokens[:-1])
        F.cross_entropy(logits, self.tokens[1:]).backward()
        for name, parameter in self.model.weights.items():
            self.assertIsNotNone(parameter.grad, name)
            self.assertTrue(bool(torch.isfinite(parameter.grad).all()), name)
            self.assertGreater(float(parameter.grad.abs().sum()), 0.0, name)

    def test_fixed_state_and_one_cache_update_per_token(self):
        with torch.inference_mode():
            state = self.model.initial_state()
            expected_bytes = self.config.state_bytes_per_sequence
            for i in range(257):
                _, state = self.model.step(i % 16, state, recurrent_steps=4)
                self.assertEqual(state.tensor_bytes, expected_bytes)
                self.assertEqual(state.valid_tokens, min(i + 1, 4))
                self.assertIsNone(state.hidden.grad_fn)
            self.assertEqual(tuple(state.keys.shape), (1, 4, 6))

    def test_depth_does_not_duplicate_parameters_or_state(self):
        ids = {name: id(p) for name, p in self.model.weights.items()}
        with torch.inference_mode():
            for depth in (1, 2, 8):
                _, state = self.model(self.tokens, recurrent_steps=depth)
                self.assertEqual(state.tensor_bytes, self.config.state_bytes_per_sequence)
                self.assertEqual(ids, {name: id(p) for name, p in self.model.weights.items()})
        other = ElliotModel(replace(self.config, recurrent_steps=8))
        self.assertEqual(sum(p.numel() for p in other.parameters()), self.config.parameter_count)

    def test_reset_and_independent_sessions(self):
        with torch.inference_mode():
            original = self.model.initial_state()
            snapshot = original.keys.clone()
            _, state_a = self.model(self.tokens, original)
            _, state_b = self.model([3, 2, 1])
            reset_logits, _ = self.model(self.tokens)
            same_logits, _ = self.model(self.tokens, self.model.initial_state())
            torch.testing.assert_close(reset_logits, same_logits, atol=0, rtol=0)
            torch.testing.assert_close(original.keys, snapshot, atol=0, rtol=0)
            self.assertEqual(original.valid_tokens, 0)
            self.assertFalse(torch.equal(state_a.hidden, state_b.hidden))

    def test_state_detach_cuts_training_graph(self):
        _, state = self.model(self.tokens[:5])
        self.assertIsNotNone(state.hidden.grad_fn)
        self.assertIsNotNone(state.keys.grad_fn)
        detached = state.detach()
        for tensor in (detached.hidden, detached.keys, detached.values):
            self.assertIsNone(tensor.grad_fn)
            self.assertFalse(tensor.requires_grad)

    def test_input_validation(self):
        for kwargs in ({"hidden_dim": 0}, {"window_size": True}, {"recurrent_steps": 0},
                       {"vocab_size": 1}, {"embedding_dim": 1.5}):
            with self.assertRaises(ValueError):
                ElliotConfig(**kwargs)
        for token in (-1, 16, True, 1.5):
            with self.assertRaises(ValueError):
                self.model.step(token)
        with self.assertRaises(ValueError):
            self.model.step(1, recurrent_steps=0)
        with self.assertRaises(ValueError):
            self.model.step([1, 2], self.model.initial_state())
        with self.assertRaises(ValueError):
            self.model(torch.tensor([1.0, 2.0]))
        empty, state = self.model([])
        self.assertEqual(tuple(empty.shape), (0, 16))
        self.assertEqual(state.valid_tokens, 0)

    def test_checkpoint_roundtrip(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            save_checkpoint(self.model, path)
            restored = load_checkpoint(path)
            with torch.inference_mode():
                expected, state_a = self.model(self.tokens)
                actual, state_b = restored(self.tokens)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                torch.testing.assert_close(state_a.hidden, state_b.hidden, atol=0, rtol=0)

    def test_checkpoint_rejects_malformed_content(self):
        base = checkpoint_dict(self.model)
        mutations = []
        wrong_version = copy.deepcopy(base)
        wrong_version["format"] = "elliot-future"
        mutations.append(wrong_version)
        extra = copy.deepcopy(base)
        extra["weights"]["extra"] = extra["weights"]["gate_bias"]
        mutations.append(extra)
        missing = copy.deepcopy(base)
        del missing["weights"]["key"]
        mutations.append(missing)
        shape = copy.deepcopy(base)
        shape["weights"]["key"]["shape"] = [3, 12]
        mutations.append(shape)
        for bad in (float("nan"), float("inf"), 1e100, True, "0", 10**400):
            altered = copy.deepcopy(base)
            altered["weights"]["gate_bias"]["data"][0] = bad
            mutations.append(altered)
        for document in mutations:
            with self.assertRaises(ValueError):
                model_from_dict(document)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.json"
            path.write_text('{"format":"elliot-m0-v1","format":"elliot-m0-v1"}')
            with self.assertRaises(ValueError):
                load_checkpoint(path)

    def test_tiny_training_smoke_reduces_loss(self):
        _, report = train_smoke(steps=25)
        self.assertLess(report["final_loss_nats"], report["initial_loss_nats"] * 0.6)
        self.assertEqual(report["parameter_count"], 12096)
        self.assertTrue(report["loss_decreased"])

    def test_local_text_training_crosses_chunk_and_file_boundaries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "synthetic.txt"
            path.write_bytes(b"abcde abcde abcde ")
            model, report = train_text(path, ElliotConfig(hidden_dim=8, embedding_dim=4,
                                                          window_size=4), steps=7, chunk_length=5)
            self.assertEqual(report["optimizer_steps"], 7)
            self.assertGreater(report["training_tokens"], 20)
            self.assertTrue(all(bool(torch.isfinite(p).all()) for p in model.parameters()))


if __name__ == "__main__":
    unittest.main()
