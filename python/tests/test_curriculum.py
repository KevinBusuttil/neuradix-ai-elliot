"""Task split isolation, masked gradients, bounded code checks and full studies."""

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch

from elliot.evaluation.curriculum import (TaskCase, answer_loss, bank_metadata, functional_correct,
    interpret_expression, matrix_proxy, match_budget, score_curriculum, task_banks,
    training_spans, validate_curriculum)
from elliot.evaluation.data import assigned_split, create_fixture, digest_bytes, load_corpus
from elliot.evaluation.models import ModelSpec, make_model
from elliot.evaluation.sampling import evaluation_windows, fit_unigram, forward_matrix_macs, training_windows
from elliot.evaluation.study import make_cases, report_study, train_study, validate_config


class CurriculumTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.repository = Path(__file__).resolve().parents[2]

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = create_fixture(self.root / "corpus")
        self.corpus = load_corpus(self.manifest)
        self.config = json.loads((self.repository / "configs/studies/curriculum-smoke.json").read_text())
        self.c = self.config["curriculum"]

    def tearDown(self):
        self.temp.cleanup()

    def test_banks_are_deterministic_disjoint_and_semantically_partition_code(self):
        banks = task_banks(self.c)
        self.assertEqual(bank_metadata(self.c), bank_metadata(copy.deepcopy(self.c)))
        for split, cases in banks.items():
            for case in cases:
                identity = (f"code_affine:{case.coefficients[0]}:{case.coefficients[1]}" if case.coefficients else
                            digest_bytes(case.prompt))
                self.assertEqual(assigned_split(identity, 0), split)
                if split == "train":
                    self.assertEqual(case.regime, "in_distribution")
            self.assertEqual(len({x.prompt for x in cases}), len(cases))
        changed = copy.deepcopy(self.c)
        changed['seed'] += 1
        self.assertNotEqual(bank_metadata(changed)['sha256'], bank_metadata(self.c)['sha256'])
        train_prompts = {x.prompt for x in task_banks(changed)['train']}
        self.assertFalse(train_prompts & {x.prompt for x in banks['test'] + banks['validation']})

    def test_configuration_bounds_and_generation_length(self):
        validate_config(self.config)
        for key, value in [('task_sequences_per_corpus_window', True), ('generation_limit', 0),
                           ('evaluation_examples_per_length', 33), ('seed', -1)]:
            c = copy.deepcopy(self.c)
            c[key] = value
            with self.assertRaises(ValueError):
                validate_curriculum(c)
        c = copy.deepcopy(self.c)
        c['tasks'][0]['extrapolation_lengths'] = [2]
        with self.assertRaises(ValueError):
            validate_curriculum(c)
        c['tasks'][0]['extrapolation_lengths'] = [96]
        with self.assertRaisesRegex(ValueError, 'generation limit'):
            validate_curriculum(c)
        bad = copy.deepcopy(self.config)
        bad['format'] = 'elliot-study-v1'
        with self.assertRaises(ValueError):
            validate_config(bad)

    def test_stream_is_prefix_stable_and_control_is_original_corpus_stream(self):
        flatten = lambda spans: b''.join(w.read()[:-1] for w in spans)
        full = list(training_spans(self.corpus, 512, 64, 7, self.c))
        for budget in (1, 63, 64, 65, 103, 255):
            spans = list(training_spans(self.corpus, budget, 64, 7, self.c))
            self.assertEqual(sum(w.targets for w in spans), budget)
            self.assertEqual(flatten(spans), flatten(full)[:budget])
        self.assertTrue(any(w.document is None for w in full))
        c = copy.deepcopy(self.c)
        c['task_sequences_per_corpus_window'] = 0
        self.assertEqual(flatten(training_spans(self.corpus, 513, 64, 7, c)),
                         flatten(training_windows(self.corpus, 513, 64, 7)))

    def test_answer_mask_has_no_prompt_label_gradient_and_keeps_answer_gradient(self):
        logits = torch.randn(6, 256, requires_grad=True)
        targets = torch.tensor([2, 4, 6, 8, 10, 12])
        loss, count = answer_loss(logits, targets, 3, 0)
        loss.backward()
        self.assertEqual(count, 3)
        self.assertTrue(torch.equal(logits.grad[:3], torch.zeros_like(logits.grad[:3])))
        self.assertGreater(float(logits.grad[3:].abs().sum()), 0)
        expected = torch.nn.functional.cross_entropy(logits[3:], targets[3:])
        self.assertAlmostEqual(float(loss.detach()), float(expected.detach()), places=6)
        self.assertEqual(answer_loss(logits, targets, 6, 0), (None, 0))
        self.assertEqual(answer_loss(logits, targets, 3, 4)[1], 6)

    def test_code_checker_accepts_equivalence_and_rejects_non_arithmetic_programs(self):
        case = TaskCase('code_affine', 1, 'in_distribution', b'return ', b'x*3+5', (3, 5))
        for source in (b'x*3+5\n', b'5+3*x\n', b'x+x+x+5\n'):
            self.assertTrue(functional_correct(case, source))
        for source in (b'x*3+4\n', b'x*3+5', b'5\n', b'__import__("os").system("echo bad")\n',
                       b'x.__class__\n', b'x**100000\n', b'[x][0]\n', b'lambda: x\n',
                       b'True\n', b'1/0\n', b'999*999*999\n', b'1\n2\n', b'\xff\n'):
            self.assertFalse(functional_correct(case, source), source)
        with self.assertRaises(ValueError):
            interpret_expression(b'+' * 250 + b'1\n', 1)

    def test_proxy_counts_prompt_work_resets_and_partial_tasks(self):
        budget = 319
        for spec in (ModelSpec(), ModelSpec(family='gru', hidden=20),
                     ModelSpec(family='transformer', hidden=16)):
            spans = list(training_spans(self.corpus, budget, 64, 7, self.c))
            expected = 3 * sum(sum(forward_matrix_macs(spec, 1, i) for i in range(w.targets)) for w in spans)
            self.assertEqual(matrix_proxy(spec, self.corpus, budget, 64, 7, self.c), expected)
            n = match_budget(spec, self.corpus, expected, 64, 7, self.c)
            self.assertEqual(n, budget)
            self.assertGreater(matrix_proxy(spec, self.corpus, n + 1, 64, 7, self.c), expected)

    def test_training_records_masked_inputs_loss_labels_and_task_learning_curves(self):
        spec = ModelSpec(hidden=8, embedding=4, window=4)
        model = make_model(spec)
        windows = evaluation_windows(self.corpus, 'validation', 4, 1, 2)
        config = copy.deepcopy(self.config)
        config['training']['chunk_targets'] = 8  # Includes chunks with no answer labels.
        result = train_study(model, spec, self.corpus, 257, 7, config, windows, fit_unigram(self.corpus), 30)
        self.assertEqual(result['processed_input_bytes'], 257)
        self.assertEqual(sum(result['targets_by_document'].values()) + sum(result['task_input_bytes'].values()), 257)
        self.assertEqual(result['supervised_targets'], sum(result['targets_by_document'].values()) + sum(result['task_answer_targets'].values()))
        self.assertLess(result['supervised_targets'], 257)
        self.assertEqual(result['training_matrix_mac_proxy'], matrix_proxy(spec, self.corpus, 257, 64, 7, self.c))
        self.assertEqual(len(result['learning_curve']), 2)
        self.assertTrue(result['learning_curve'][0]['curriculum'])
        self.assertGreater(result['distinct_task_examples_presented'], 0)

    def test_scoring_separates_teacher_forcing_from_fixed_limit_generation(self):
        class ConstantModel(torch.nn.Module):
            def step(self, token, state=None):
                logits = torch.zeros(1, 256)
                logits[0, 10] = 4  # Always emits only newline; task answers are nonempty.
                return logits, None
        model = ConstantModel()
        scores = score_curriculum(model, self.c, 'test')
        self.assertTrue(model.training)
        for row in scores:
            self.assertEqual(row['correct'], 0)
            self.assertGreater(row['answer_bits_per_byte'], 0)
            self.assertEqual(row['generation_limit'], 64)
            self.assertTrue(all(x['generated_hex'] == '0a' for x in row['examples']))
        with self.assertRaises(ValueError):
            score_curriculum(model, self.c, 'train')

    def test_larger_models_match_parameters_and_mixed_compute_budgets(self):
        self.config['budget_kinds'] = ['parameters', 'matrix_compute_proxy']
        cases = make_cases(self.config, self.corpus)
        self.assertEqual(len(cases), 6)
        self.assertTrue(all(abs(x['parameter_match_fraction'] - 1) <= 0.05 for x in cases))
        for case in cases:
            b = case['budget']
            if b['kind'] == 'matrix_compute_proxy':
                self.assertLessEqual(b['planned_training_matrix_mac_proxy'], b['reference_training_matrix_mac_proxy'])

    def test_end_to_end_curriculum_protocol_and_report_reproduction(self):
        self.config['training']['reference_targets'] = 96
        path = self.root / 'config.json'
        path.write_text(json.dumps(self.config))
        out = self.root / 'study'
        process = subprocess.run([sys.executable, '-m', 'elliot.evaluation', 'study', '--config', str(path),
            '--manifest', str(self.manifest), '--output', str(out)], capture_output=True, text=True, timeout=300)
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        protocol = json.loads((out / 'protocol.json').read_text())
        rows = [json.loads(x) for x in (out / 'runs.jsonl').read_text().splitlines()]
        self.assertEqual(len(rows), 3)
        for row in rows:
            self.assertEqual(row['status'], 'succeeded')
            self.assertEqual(row['format'], 'elliot-m1-curriculum-run-v1')
            self.assertEqual(row['curriculum_sha256'], protocol['curriculum']['sha256'])
            self.assertEqual(row['task_validation'], row['training']['learning_curve'][-1]['curriculum'])
            self.assertEqual(row['checkpoint_sha256'], row['measurements'][0]['checkpoint_sha256'])
        report = self.root / 'report.md'
        p = subprocess.run([sys.executable, '-m', 'elliot.evaluation', 'report', '--records', str(out / 'runs.jsonl'),
                            '--output', str(report)], capture_output=True, text=True, timeout=30)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(report.read_text(), (out / 'report.md').read_text())
        self.assertIn('Held-out curriculum tasks', report.read_text())
        changed = copy.deepcopy(rows[0])
        changed['protocol_sha256'] = 'another-condition'
        with self.assertRaisesRegex(ValueError, 'different frozen protocols'):
            report_study(rows + [changed], self.root / 'bad-report.md')


if __name__ == '__main__':
    unittest.main()
