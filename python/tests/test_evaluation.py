"""M1 leakage, metric, baseline and worker-boundary regressions."""

import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

import torch

from elliot.evaluation.cli import budget_for, read_records, report
from elliot.evaluation.data import (Document, SPLITS, assigned_split, create_fixture,
                                    document_chunks, file_identity, load_corpus, task_examples)
from elliot.evaluation.engine import (generate_answer, language_loss, load_model,
                                      save_model, summarize_loss, train_model, wilson)
from elliot.evaluation.models import (ModelSpec, comparison_specs, dense_macs_per_token,
                                      detach, make_model, parameter_count, state_bytes)
from elliot.evaluation.resources import MAX_OUTPUT, supervised


class EvaluationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.manifest = create_fixture(self.root / "corpus")
        self.corpus = load_corpus(self.manifest)

    def tearDown(self):
        self.temporary.cleanup()

    def test_explicit_and_deterministic_splits_and_provenance(self):
        self.assertEqual(self.corpus.sha256, load_corpus(self.manifest).sha256)
        self.assertEqual([len(self.corpus.selected(s)) for s in SPLITS], [4, 4, 4])
        self.assertTrue(all(d.license and d.source for d in self.corpus.documents))
        self.assertEqual(assigned_split("a", 7), assigned_split("a", 7))
        data = json.loads(self.manifest.read_text())
        for item in data["documents"]:
            item.pop("split")
        self.manifest.write_text(json.dumps(data))
        for seed in range(100):
            try:
                automatic = load_corpus(self.manifest, seed)
            except ValueError:
                continue
            self.assertEqual(automatic.sha256, load_corpus(self.manifest, seed).sha256)
            self.assertTrue(all(d.split == assigned_split(d.sha256, seed) for d in automatic.documents))
            break
        else:
            self.fail("no three-way split found for the fixture")

    def test_identical_content_cross_split_is_rejected(self):
        a = self.corpus.selected("train")[0]
        b = self.corpus.selected("test")[0]
        b.path.write_bytes(a.path.read_bytes())
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            load_corpus(self.manifest)

    def test_missing_provenance_mixed_splits_and_mutation(self):
        data = json.loads(self.manifest.read_text())
        data["documents"][0].pop("split")
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "all explicit"):
            load_corpus(self.manifest)
        doc = self.corpus.documents[0]
        doc.path.write_bytes(b"xx")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.corpus.verify()

    def test_chunk_targets_once_and_short_final_chunk(self):
        path = self.root / "short.txt"
        path.write_bytes(b"abcdefghij")
        sha, size = file_identity(path)
        doc = Document("short", path, "train", sha, size, "fixture", "test")
        chunks = list(document_chunks(doc, 4))
        self.assertEqual([len(y) for _, y, _ in chunks], [4, 4, 1])
        self.assertEqual(bytes(x for xs, _, _ in chunks for x in xs), b"abcdefghi")
        self.assertEqual(bytes(y for _, ys, _ in chunks for y in ys), b"bcdefghij")
        self.assertEqual([first for _, _, first in chunks], [True, False, False])

    def test_loss_weighting_resets_and_target_cap(self):
        class Uniform(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.resets = 0

            def step(self, token, state=None):
                self.resets += state is None
                return torch.zeros((1, 256)), (state or 0) + 1

        model = Uniform()
        count = sum(d.size - 1 for d in self.corpus.selected("test"))
        first = language_loss(model, self.corpus, "test", 7, count)
        self.assertEqual(model.resets, 4)
        self.assertEqual(first["targets"], count)
        self.assertAlmostEqual(first["bits_per_byte"], 8, places=5)
        other = language_loss(Uniform(), self.corpus, "test", 31, count)
        self.assertEqual(first, other)
        capped = language_loss(Uniform(), self.corpus, "test", 9, 17)
        self.assertEqual(capped["targets"], 17)
        self.assertAlmostEqual(summarize_loss(9 * math.log(2), 3)["bits_per_byte"], 3)
        learned = make_model(ModelSpec(), seed=4).eval()
        reference_total = 0.0
        with torch.inference_mode():
            for doc in self.corpus.selected("test"):
                tokens = torch.tensor(list(doc.path.read_bytes()))
                logits, _ = learned(tokens[:-1])
                reference_total += float(torch.nn.functional.cross_entropy(logits, tokens[1:], reduction="sum"))
        streamed = language_loss(learned, self.corpus, "test", 13, count)
        self.assertAlmostEqual(streamed["loss_nats_per_byte"], reference_total / count, places=5)

    def test_baselines_and_elliot_are_causal_chunk_equivalent_and_reset(self):
        for spec in comparison_specs():
            with self.subTest(family=spec.family, depth=spec.depth), torch.inference_mode():
                model = make_model(spec, 5).eval()
                original, end = model(torch.tensor([1, 2, 3, 4, 5, 6]))
                changed, _ = model(torch.tensor([1, 2, 3, 9, 8, 7]))
                torch.testing.assert_close(original[:3], changed[:3])
                left, state = model(torch.tensor([1, 2, 3]))
                right, _ = model(torch.tensor([4, 5, 6]), state)
                torch.testing.assert_close(torch.cat((left, right)), original)
                reset, _ = model(torch.tensor([1, 2, 3, 4, 5, 6]))
                torch.testing.assert_close(reset, original)
                self.assertGreater(state_bytes(end), 0)

    def test_transformer_cache_bound_and_position_not_chunk_reset(self):
        spec = ModelSpec(family="transformer", hidden=8, context=3)
        model = make_model(spec)
        with torch.inference_mode():
            _, state = model(torch.tensor(list(range(10))))
        self.assertEqual(tuple(state[0].shape), (3, 8))
        self.assertEqual(state[2], 10)

    def test_checkpoints_roundtrip_and_baseline_shape_validation(self):
        for spec in comparison_specs():
            with self.subTest(family=spec.family, depth=spec.depth):
                model = make_model(spec, 9).eval()
                path = self.root / "checkpoint.json"
                save_model(model, spec, path)
                loaded, loaded_spec = load_model(path)
                self.assertEqual(loaded_spec.family, spec.family)
                with torch.inference_mode():
                    torch.testing.assert_close(model([1, 2, 3])[0], loaded([1, 2, 3])[0])
        data = json.loads(path.read_text())
        data["weights"]["embedding.weight"]["data"].pop()
        path.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "shape"):
            load_model(path)

    def test_task_splits_are_disjoint_and_reproducible(self):
        for task in ("recall", "copy", "reverse", "arithmetic"):
            with self.subTest(task=task):
                groups = [task_examples(task, split, 3, 2, seed=4) for split in SPLITS]
                identities = [{e.prompt for e in group} for group in groups]
                for i in range(3):
                    for j in range(i):
                        self.assertFalse(identities[i] & identities[j])
                self.assertEqual(groups[2], task_examples(task, "test", 3, 2, seed=4))
                for e in groups[2]:
                    if task == "reverse":
                        self.assertEqual(e.answer, e.prompt[len(b"reverse:"):-1][::-1])

    def test_autoregressive_scoring_feeds_predictions_and_requires_newline(self):
        class Oracle:
            def __init__(self):
                self.history = []

            def step(self, token, state=None):
                self.history.append(token)
                offset = max(0, len(self.history) - len(b"question="))
                logits = torch.full((1, 256), -100.0)
                logits[0, b"ok\n"[offset]] = 100
                return logits, offset

        model = Oracle()
        self.assertEqual(generate_answer(model, b"question="), b"ok\n")
        self.assertEqual(bytes(model.history), b"question=ok")
        self.assertNotEqual(generate_answer(Oracle(), b"question=", limit=1), b"ok\n")
        low, high = wilson(0, 3)
        self.assertAlmostEqual(low, 0)
        self.assertGreater(high, 0)

    def test_training_budget_includes_partial_update_and_exports(self):
        spec = ModelSpec()
        model = make_model(spec)
        result = train_model(model, self.corpus, 17, 8, seed=7, seconds=20)
        self.assertEqual(result["training_targets"], 17)
        self.assertEqual(sum(result["exposure"].values()), 17)
        self.assertGreaterEqual(result["optimizer_updates"], 3)
        path = self.root / "m1.json"
        save_model(model, spec, path)
        loaded, _ = load_model(path)
        self.assertEqual(parameter_count(loaded), 12096)

    def test_budget_proxy_and_actual_parameter_matching(self):
        for spec in comparison_specs():
            self.assertLess(abs(parameter_count(make_model(spec)) / 12096 - 1), 0.031)
            params = budget_for(spec, "parameters", 192)
            self.assertEqual(params["training_target_budget"], 192)
            compute = budget_for(spec, "linear_compute_proxy", 192)
            delta = compute["target_training_linear_mac_proxy"] - compute["planned_training_linear_mac_proxy"]
            self.assertGreaterEqual(delta, 0)
            self.assertLess(delta, 3 * dense_macs_per_token(spec))

    def test_worker_timeout_failure_output_cap_and_missing_metrics(self):
        out = self.root / "result.json"
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "timeout"):
            supervised([sys.executable, "-c", "import time; time.sleep(20)"], out, timeout=0.15)
        self.assertLess(time.monotonic() - start, 5)
        with self.assertRaisesRegex(RuntimeError, "exit 3"):
            supervised([sys.executable, "-c", "raise SystemExit(3)"], out, timeout=5)
        with self.assertRaisesRegex(RuntimeError, "output limit"):
            supervised([sys.executable, "-c", f"print('x'*{MAX_OUTPUT + 1})"], out, timeout=5)
        out.write_text('{"status":"succeeded"}')
        with mock.patch("elliot.evaluation.resources.current_rss", return_value=(None, "unsupported")):
            result = supervised([sys.executable, "-c", "pass"], out, timeout=5)
        self.assertIsNone(result["supervision"]["sampled_peak_rss_bytes"])
        self.assertTrue(result["supervision"]["unavailable_reason"])
        with self.assertRaises(ValueError):
            supervised([], out, timeout=float("nan"))

    def test_offline_cli_all_families_records_measurements_and_report(self):
        directory = self.root / "cli"
        command = [sys.executable, "-m", "elliot.evaluation", "run", "--output", str(directory),
                   "--steps", "1", "--chunk", "4", "--eval-targets", "8", "--task-samples", "1",
                   "--lengths", "20", "--repeats", "1", "--generated-bytes", "2", "--total-seconds", "180"]
        process = subprocess.run(command, capture_output=True, text=True, timeout=190)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        records = read_records(directory / "runs.jsonl")
        self.assertEqual(len(records), 5)
        self.assertEqual({r["spec"]["family"] for r in records}, {"elliot", "gru", "transformer"})
        for r in records:
            self.assertEqual(r["status"], "succeeded")
            self.assertEqual(r["training"]["training_targets"], 4)
            self.assertEqual(r["test"]["targets"], 8)
            self.assertTrue(r["source"]["worktree_sha256"])
            self.assertEqual(r["checkpoint_sha256"], r["measurements"][0]["checkpoint_sha256"])
            self.assertIn("training_peak_rss", r)
            self.assertIn("load_peak_rss", r["measurements"][0])
            timing = r["measurements"][0]["timings"][0]
            self.assertEqual(timing["steady_state_decode_steps"], 1)
            self.assertGreater(timing["steady_state_bytes_per_second"], 0)
        again = self.root / "again.md"
        report(records, again)
        self.assertEqual(again.read_text(), (directory / "report.md").read_text())
        self.assertIn("not measured", records[0]["budget"]["proxy_definition"])

    def test_supplied_checkpoint_score_and_measure_commands(self):
        path = self.root / "supplied.json"
        save_model(make_model(ModelSpec()), ModelSpec(), path)
        for action in ("score", "measure"):
            out = self.root / f"{action}.json"
            command = [sys.executable, "-m", "elliot.evaluation", action,
                       "--checkpoint", str(path), "--output", str(out)]
            if action == "score":
                command += ["--manifest", str(self.manifest), "--eval-targets", "9", "--task-samples", "1", "--split-seed", "0"]
            else:
                command += ["--prompt-length", "20", "--repeats", "1", "--generated-bytes", "1"]
            process = subprocess.run(command, capture_output=True, text=True, timeout=70)
            self.assertEqual(process.returncode, 0, process.stderr)
            result = json.loads(out.read_text())
            self.assertEqual(result["status"], "succeeded")
            self.assertEqual(result["format"], "elliot-m1-measurement-v1")
            if action == "score":
                self.assertEqual(result["test"]["targets"], 9)
                self.assertEqual(result["corpus"]["sha256"], self.corpus.sha256)
            else:
                self.assertEqual(result["timings"][0]["steady_state_decode_steps"], 0)
                self.assertIsNone(result["timings"][0]["steady_state_bytes_per_second"])


if __name__ == "__main__":
    unittest.main()
