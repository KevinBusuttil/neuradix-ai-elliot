"""Corpus-study sampling, budgeting, leakage and complete command regressions."""

import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from elliot.evaluation.corpus import prepare, relative_path
from elliot.evaluation.data import create_fixture, load_corpus
from elliot.evaluation.models import ModelSpec, dense_macs_per_token, make_model
from elliot.evaluation.sampling import (evaluation_windows, fit_unigram, forward_matrix_macs,
    match_matrix_budget, score_windows, training_matrix_proxy, training_windows, window_identity)
from elliot.evaluation.study import make_cases, train_study, validate_config


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = create_fixture(self.root / "corpus")
        document = json.loads(self.manifest.read_text())
        for item in document["documents"]:
            item["domain"] = "text" if int(item["id"].split("-")[1].split(".")[0]) % 2 else "code"
        self.manifest.write_text(json.dumps(document))
        self.corpus = load_corpus(self.manifest)
        repository = Path(__file__).resolve().parents[2]
        self.config = json.loads((repository / "configs/studies/smoke.json").read_text())

    def tearDown(self):
        self.temp.cleanup()

    def test_domain_and_pinned_hash_are_part_of_provenance(self):
        self.assertEqual({d.domain for d in self.corpus.documents}, {"text", "code"})
        data = json.loads(self.manifest.read_text())
        data["documents"][0]["domain"] = "changed"
        self.manifest.write_text(json.dumps(data))
        self.assertNotEqual(load_corpus(self.manifest).sha256, self.corpus.sha256)
        data["documents"][0]["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "pinned"):
            load_corpus(self.manifest)

    def test_legacy_manifest_identity_is_unchanged(self):
        path = create_fixture(self.root / "legacy")
        corpus = load_corpus(path)
        old_identity = [{"id": d.identifier, "split": d.split, "sha256": d.sha256,
                         "license": d.license, "source": d.source} for d in corpus.documents]
        expected = hashlib.sha256(json.dumps(old_identity, sort_keys=True).encode()).hexdigest()
        self.assertEqual(corpus.sha256, expected)

    def test_training_visits_all_documents_and_budgets_are_prefixes(self):
        short = list(training_windows(self.corpus, 37, 16, 7))
        long = list(training_windows(self.corpus, 128, 16, 7))
        flatten = lambda windows: b"".join(w.read()[:-1] for w in windows)
        self.assertEqual(flatten(short), flatten(long)[:37])
        self.assertEqual(sum(w.targets for w in short), 37)
        self.assertEqual(len({w.document.identifier for w in long[:4]}), 4)
        self.assertEqual([w.identity() for w in long], [w.identity() for w in training_windows(self.corpus, 128, 16, 7)])
        self.assertTrue(all(w.targets <= 16 for w in long))

    def test_evaluation_covers_every_document_without_duplicate_targets(self):
        windows = evaluation_windows(self.corpus, "test", 16, 4, 8, 29)
        self.assertEqual({w.document.identifier for w in windows}, {d.identifier for d in self.corpus.selected("test")})
        selected = set()
        for w in windows:
            self.assertLessEqual(w.warmup, 8)
            self.assertEqual(len(w.read()), w.targets + w.warmup + 1)
            for offset in range(w.offset, w.offset + w.targets):
                key = (w.document.identifier, offset)
                self.assertNotIn(key, selected)
                selected.add(key)
        self.assertEqual(window_identity(windows), window_identity(evaluation_windows(self.corpus, "test", 16, 4, 8, 29)))
        with self.assertRaises(ValueError):
            evaluation_windows(self.corpus, "train")

    def test_score_uses_only_targets_after_warmup_and_weights_domains(self):
        spec = ModelSpec(hidden=4, embedding=3, window=2, depth=1)
        model = make_model(spec, 7)
        windows = evaluation_windows(self.corpus, "test", 11, 3, 5)
        expected_total, expected_targets = 0.0, 0
        with torch.inference_mode():
            for window in windows:
                data = list(window.read())
                logits, _ = model(data[:-1])
                expected_total += float(torch.nn.functional.cross_entropy(logits[window.warmup:], torch.tensor(data[1 + window.warmup:]), reduction="sum"))
                expected_targets += window.targets
        score = score_windows(model, windows, fit_unigram(self.corpus))
        self.assertEqual(score["targets"], expected_targets)
        self.assertAlmostEqual(score["loss_sum_nats"], expected_total, places=4)
        self.assertEqual(score["documents"], 4)
        self.assertEqual(set(score["by_domain"]), {"text", "code"})
        self.assertEqual(sum(x["targets"] for x in score["by_domain"].values()), expected_targets)
        self.assertTrue(model.training)  # Evaluation restores the caller's mode.

    def test_unigram_uses_train_bytes_only(self):
        before = fit_unigram(self.corpus)
        self.corpus.selected("test")[0].path.write_bytes(b"not training data")
        self.assertEqual(before, fit_unigram(self.corpus))
        self.assertEqual(before["training_bytes"], sum(d.size for d in self.corpus.selected("train")))

    def test_attention_mac_proxy_counts_resets_and_partial_chunks(self):
        for spec in (ModelSpec(hidden=4, embedding=3, window=3),
                     ModelSpec(family="transformer", hidden=4, context=3), ModelSpec(family="gru", hidden=4)):
            for length in (1, 2, 3, 7):
                attention = 0 if spec.family == "gru" else 2 * spec.hidden * sum(min(i + 1, 3) for i in range(length))
                self.assertEqual(forward_matrix_macs(spec, length), length * dense_macs_per_token(spec) + attention)
                self.assertEqual(forward_matrix_macs(spec, length), sum(forward_matrix_macs(spec, 1, i) for i in range(length)))
        reference = ModelSpec()
        target = training_matrix_proxy(reference, self.corpus, 61, 16, 7)
        for entry in self.config["models"]:
            spec = ModelSpec(**entry["spec"])
            count = match_matrix_budget(spec, self.corpus, target, 16, 7)
            self.assertLessEqual(training_matrix_proxy(spec, self.corpus, count, 16, 7), target)
            self.assertGreater(training_matrix_proxy(spec, self.corpus, count + 1, 16, 7), target)

    def test_learning_curve_and_training_exposure_match_declared_budget(self):
        config = copy.deepcopy(self.config)
        config["training"].update(reference_targets=65, sequence_targets=16, chunk_targets=8)
        spec = ModelSpec()
        validation = evaluation_windows(self.corpus, "validation", 4, 1, 2)
        result = train_study(make_model(spec), spec, self.corpus, 65, 7, config, validation, fit_unigram(self.corpus), 30)
        self.assertEqual(result["training_targets"], 65)
        self.assertEqual(sum(result["targets_by_domain"].values()), 65)
        self.assertEqual(result["documents_seen"], 4)
        self.assertEqual(result["learning_curve"][0]["training_targets"], 0)
        self.assertEqual(result["learning_curve"][-1]["training_targets"], 65)
        self.assertEqual(result["training_matrix_mac_proxy"], training_matrix_proxy(spec, self.corpus, 65, 16, 7))

    def test_configuration_rejects_bad_limits_and_supports_other_model_sizes(self):
        self.assertEqual(validate_config(self.config), self.config)
        for section, key, value in (("training", "learning_rate", float("nan")),
                                    ("training", "chunk_targets", True), ("limits", "total_seconds", 0),
                                    ("evaluation", "window_targets", 1000000)):
            bad = copy.deepcopy(self.config)
            bad[section][key] = value
            with self.assertRaises(ValueError):
                validate_config(bad)
        config = copy.deepcopy(self.config)
        config["models"] = [
            {"name": "elliot", "spec": ModelSpec(hidden=64, embedding=32, window=32).to_dict()},
            {"name": "gru", "spec": ModelSpec(family="gru", hidden=58, embedding=32).to_dict()},
            {"name": "transformer", "spec": ModelSpec(family="transformer", hidden=42, feedforward=128).to_dict()}]
        config["reference_model"] = "elliot"
        cases = make_cases(validate_config(config), self.corpus)
        self.assertEqual(len(cases), 3)
        self.assertTrue(all(abs(c["parameter_match_fraction"] - 1) <= 0.05 for c in cases))

    def test_preparation_preserves_notices_hashes_and_rejects_traversal(self):
        notice = self.root / "corpus" / "LICENSE.txt"
        notice.write_text("Authored test fixture notice. No repository license assigned.\n")
        recipe = {"format": "elliot-local-corpus-recipe-v1", "label": "test-local",
                  "attribution": "Local authored fixture, copied without content changes.", "documents": [],
                  "notices": [{"path": "LICENSE.txt", "sha256": hashlib.sha256(notice.read_bytes()).hexdigest()}]}
        for doc in self.corpus.documents:
            recipe["documents"].append({"path": doc.path.name, "sha256": doc.sha256,
                "source": doc.source, "license": doc.license, "split": doc.split, "domain": doc.domain})
        path = self.root / "recipe.json"
        path.write_text(json.dumps(recipe))
        out = self.root / "prepared"
        manifest = prepare(path, self.root / "corpus", out)
        self.assertEqual((out / "notices/LICENSE.txt").read_bytes(), notice.read_bytes())
        self.assertEqual(len(load_corpus(manifest).documents), 12)
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare(path, self.root / "corpus", out)
        for bad in ("../secret", "/absolute", "x/../y", "x\\y"):
            with self.assertRaises(ValueError):
                relative_path(bad)
        recipe["documents"][0]["sha256"] = "0" * 64
        path.write_text(json.dumps(recipe))
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            prepare(path, self.root / "corpus", self.root / "bad")
        self.assertFalse((self.root / "bad").exists())

    def test_offline_study_cli_protocol_records_and_report_roundtrip(self):
        self.config["models"] = [m for m in self.config["models"] if m["name"] in ("elliot-r2", "gru", "transformer")]
        path = self.root / "study.json"
        path.write_text(json.dumps(self.config))
        output = self.root / "run"
        command = [sys.executable, "-m", "elliot.evaluation", "study", "--config", str(path),
                   "--manifest", str(self.manifest), "--output", str(output)]
        process = subprocess.run(command, capture_output=True, text=True, timeout=190)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        protocol = json.loads((output / "protocol.json").read_text())
        records = [json.loads(line) for line in (output / "runs.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 3)
        for row in records:
            self.assertEqual(row["status"], "succeeded")
            self.assertEqual(row["test"]["documents"], 4)
            self.assertEqual(row["test"]["window_plan_sha256"], protocol["evaluation_plan_hashes"]["test"])
            self.assertEqual(row["checkpoint_sha256"], row["measurements"][0]["checkpoint_sha256"])
            self.assertEqual(row["training"]["learning_curve"][-1]["validation"], row["validation"])
        report = self.root / "report.md"
        process = subprocess.run([sys.executable, "-m", "elliot.evaluation", "report", "--records", str(output / "runs.jsonl"), "--output", str(report)], capture_output=True, text=True, timeout=30)
        self.assertEqual(process.returncode, 0, process.stderr)
        self.assertEqual(report.read_text(), (output / "report.md").read_text())


if __name__ == "__main__":
    unittest.main()
