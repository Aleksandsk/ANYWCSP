import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from src.csp.csp_data import CSP_Data
from src.data.dataset import load_xcsp3
from src.model.loss import reinforce_loss
from src.model.model import ANYCSP
from src.utils.config_utils import use_diagnostics
from src.utils.diagnostic_probes import evaluate_probes, make_probe_definitions, one_hot
from src.utils.training_diagnostics import (
    EpochDiagnostics, TrainingDiagnostics, diagnostics_directory, stats,
    validate_diagnostics_config,
)
from train import results_file_path


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt') as source:
        return [json.loads(line) for line in source if line.strip()]


class DiagnosticMetricTests(unittest.TestCase):
    def test_flag_is_opt_in_and_requires_a_boolean(self):
        self.assertFalse(use_diagnostics({}))
        self.assertFalse(use_diagnostics({'diagnostics': False}))
        self.assertTrue(use_diagnostics({'diagnostics': True}))
        with self.assertRaisesRegex(ValueError, 'boolean'):
            use_diagnostics({'diagnostics': 'false'})
        self.assertFalse(validate_diagnostics_config({'sampling': 'local'}))
        with self.assertRaisesRegex(ValueError, 'TSP'):
            validate_diagnostics_config({'diagnostics': True})

    def test_actual_reward_return_and_loss_components_with_gradients(self):
        config = {'tsp_objective': {'enabled': True}, 'reward': 'improve', 'discount': .75}
        data = SimpleNamespace(
            all_objective=torch.tensor([[30., 25., 26., 20.], [10., 10., 12., 9.], [5., 6., 8., 5.]]),
            tsp_big_m=torch.tensor([10., 10., 10.]), device='cpu',
            all_log_probs=torch.tensor([[-1., -2., -3.], [-2., -2., -2.], [-3., -3., -3.]], requires_grad=True),
        )
        baseline = reinforce_loss(data, config)
        loss, components = reinforce_loss(data, config, return_components=True)
        expected_reward = torch.tensor([[0., .5, 0., .5], [0., 0., 0., .1], [0., 0., 0., 0.]])
        expected_return = torch.tensor([[.78125, .375, .5], [.05625, .075, .1], [0., 0., 0.]])
        torch.testing.assert_close(components['reward'], expected_reward)
        torch.testing.assert_close(components['discounted_return'], expected_return)
        self.assertEqual(loss.item(), baseline.item())
        self.assertTrue(all(not x.requires_grad for x in components.values()))
        loss.backward()
        torch.testing.assert_close(data.all_log_probs.grad, -expected_return / 9)

    def test_entropy_excludes_fixed_variables_and_does_not_resample(self):
        data = CSP_Data.collate([CSP_Data(2, 3), CSP_Data(3, 3)])
        fixed = torch.tensor([0, 2])
        fixed_values = data.var_off[fixed]
        logits = torch.zeros(data.num_val)
        torch.manual_seed(19)
        state = torch.get_rng_state()
        expected, expected_logp = data.hard_assign_sample(logits, fixed, fixed_values)
        after = torch.get_rng_state()
        torch.set_rng_state(state)
        data._diagnostic_entropies = []
        actual, actual_logp = data.hard_assign_sample(logits, fixed, fixed_values)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(torch.equal(actual_logp, expected_logp))
        self.assertTrue(torch.equal(torch.get_rng_state(), after))
        torch.testing.assert_close(data._diagnostic_entropies[0], torch.ones(2))

    def test_zero_reward_initial_success_never_success_and_nonfinite_statistics(self):
        data = CSP_Data.collate([CSP_Data(2, 2, path='a'), CSP_Data(2, 2, path='b')])
        data.fixed_var_idx = torch.tensor([0, 2])
        data.all_assignments = torch.tensor([[0, 0, 0], [1, 1, 1], [0, 0, 0], [0, 0, 0]])
        data.all_objective = torch.tensor([[2., 2., 2.], [10., 10., 10.]])
        data.all_tour_cost = torch.tensor([[2., 2., 2.], [0., 0., 0.]])
        data.all_duplicate_penalty = torch.tensor([[0., 0., 0.], [1., 1., 1.]])
        data.all_missing_edge_penalty = torch.tensor([[0., 0., 0.], [2., 2., 2.]])
        data.all_num_unsat = torch.tensor([[0., 0., 0.], [3., 3., 3.]])
        data.diagnostic_entropy = torch.zeros(2, 2)
        components = {'reward': torch.zeros(2, 3), 'discounted_return': torch.zeros(2, 2),
                      'negative_log_probability': torch.ones(2, 2)}
        epoch = EpochDiagnostics(10, 0, ['a', 'b'])
        model = torch.nn.Linear(1, 1, bias=False)
        model.global_step = 0
        before = epoch.snapshot_parameters(model)
        with torch.no_grad():
            model.weight.add_(.25)
        epoch.record_update(model, before, torch.tensor(float('inf')), 1e-5, 16, 8)
        epoch.record_batch(data, components)
        summary = epoch.summary(1, 0.)
        self.assertEqual(summary['feasibility']['first_valid_step_counts'], {0: 1})
        self.assertEqual(summary['feasibility']['never_valid_count'], 1)
        self.assertIsNone(summary['reward']['positive']['mean'])
        self.assertIsNone(summary['loss_components']['return_weighted_negative_log_probability'])
        self.assertEqual(summary['optimizer']['skipped_updates'], 1)
        self.assertEqual(summary['optimizer']['nonfinite_gradient_updates'], 1)
        self.assertAlmostEqual(summary['optimizer']['absolute_parameter_change']['mean'], .25)
        self.assertAlmostEqual(summary['sampling']['unique_assignment_ratio']['mean'], 1/3)
        self.assertEqual(summary['sampling']['changed_variable_fraction']['mean'], 0.)
        initial = epoch.traces[0]
        self.assertIsNone(initial['negative_log_probability'])
        self.assertIsNone(initial['loss_contribution'])
        self.assertEqual(initial['immediate_reward'], 0.)
        json.dumps(summary, allow_nan=False)
        json.dumps(epoch.traces, allow_nan=False)
        self.assertEqual(stats([float('nan'), 2.])['nonfinite_count'], 1)

    def test_probe_scores_match_forced_forward_contexts_and_preserve_rng(self):
        config = json.loads((ROOT / 'configs/TSP/TSP_duplicates_tour_19000.json').read_text())
        config['hidden_dim'] = 8
        path = str(sorted((ROOT / 'data/TravellingSalesman-m1-n15').glob('*.xml'))[0])
        definitions = make_probe_definitions([path], config['tsp_objective'])
        definition = definitions[0]
        model = ANYCSP('unused-test-model', config)
        model.train()
        rng = torch.get_rng_state().clone()
        records = evaluate_probes(model, definitions, 100, amp_enabled=False)
        self.assertTrue(model.training)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        data = load_xcsp3(path)
        captured = []
        forced = iter(definition['forced_prefix'] + [definition['candidates']['nearest_neighbor']])

        def initialize(sample, *args):
            assignment = one_hot(sample, definition['initial_assignment'])
            sat = sample.constraint_is_sat(assignment, update_LE=True)
            return assignment, model.count_unsat(sample, sat)

        def sample(logits, **kwargs):
            probabilities = data.value_softmax(logits).view(-1)
            captured.append(probabilities.detach().clone())
            assignment = one_hot(data, next(forced))
            selected = probabilities[assignment.flatten().bool()].clone()
            selected[0] = 1.
            return assignment, (selected + 1e-5).log().sum().view(1, 1)

        with torch.inference_mode(), patch.object(model, 'init_assignment', side_effect=initialize), \
                patch.object(model, 'init_fixed_first_var', return_value=(torch.tensor([0]), torch.tensor([0]))), \
                patch.object(data, 'hard_assign_sample', side_effect=sample):
            model(data, 3)
        for record, probabilities in zip(records, captured):
            for name, assignment in definition['candidates'].items():
                selected = probabilities[one_hot(data, assignment).flatten().bool()].clone()
                selected[0] = 1.
                expected = -(selected + 1e-5).log().sum().item()
                self.assertAlmostEqual(record['scores'][name]['negative_log_probability'], expected, places=5)


class DiagnosticTrainingIntegrationTests(unittest.TestCase):
    def test_opt_in_identity_epoch_aggregation_traces_and_probes(self):
        with tempfile.TemporaryDirectory(prefix='anywcsp-diagnostics-test-') as directory:
            scratch = Path(directory)
            data_dir = scratch / 'data'
            data_dir.mkdir()
            sources = sorted((ROOT / 'data/TravellingSalesman-m1-n15').glob('*.xml'))[:3]
            for path in sources:
                shutil.copyfile(path, data_dir / path.name)
            base = json.loads((ROOT / 'configs/TSP/TSP_duplicates_tour_19000.json').read_text())
            base.update(hidden_dim=8, epochs=101, T_train=2, T_val=2, batch_size=2, val_batch_size=1)
            base['train_data'] = {'FILES': {'path': str(data_dir / '*.xml')}}
            base['val_data'] = {'FILES': {'path': str(data_dir / sources[0].name)}}
            histories, weights = {}, {}
            for mode in ['missing', 'false', 'true']:
                config = dict(base)
                if mode == 'missing':
                    config.pop('diagnostics')
                else:
                    config['diagnostics'] = mode == 'true'
                config_path = scratch / f'{mode}.json'
                config_path.write_text(json.dumps(config))
                model_dir = scratch / 'models' / mode
                results_dir = scratch / 'results' / mode
                completed = subprocess.run([
                    sys.executable, '-u', str(ROOT / 'train.py'), '--config', str(config_path),
                    '--model_dir', str(model_dir), '--results_dir', str(results_dir),
                    '--num_workers', '0', '--no_bar',
                ], cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1'),
                    capture_output=True, text=True, timeout=240)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                result_path = results_file_path(str(results_dir), str(model_dir))
                histories[mode] = json.loads(Path(result_path).read_text())['epochs']
                weights[mode] = torch.load(model_dir / 'last.pkl', map_location='cpu', weights_only=True)
                diag_dir = diagnostics_directory(result_path)
                if mode != 'true':
                    self.assertFalse(diag_dir.exists())
                    continue
                records = read_jsonl(diag_dir / 'epochs.jsonl')
                self.assertEqual([r['epoch'] for r in records], list(range(1, 102)))
                for diagnostic, ordinary in zip(records, histories[mode]):
                    self.assertEqual(diagnostic['counts'], {'rollouts': 3, 'search_steps': 6, 'optimizer_steps': 2})
                    self.assertEqual(diagnostic['loss_components']['loss_mean'], ordinary['train']['loss'])
                    self.assertAlmostEqual(diagnostic['quality']['best_objective']['mean'], ordinary['train']['tsp_objective'])
                    loss = diagnostic['loss_components']
                    mean_g = loss['discounted_return']['mean']
                    q_weighted = loss['return_weighted_negative_log_probability']
                    expected = mean_g * q_weighted if q_weighted is not None else 0.
                    self.assertAlmostEqual(expected, loss['reconstructed_loss_mean'], places=6)
                    # Loss uses float32 reductions; summaries accumulate in float64.
                    np.testing.assert_allclose(expected, loss['loss_mean'], rtol=1e-6, atol=1e-6)
                traces = read_jsonl(diag_dir / 'traces.jsonl.gz')
                self.assertEqual(len(traces), 10 * 3 * 3)
                self.assertEqual(sorted({r['epoch'] for r in traces}), list(range(10, 101, 10)))
                self.assertEqual({r['step'] for r in traces}, {0, 1, 2})
                self.assertEqual(len({r['instance'] for r in traces}), 3)
                for record in traces:
                    sample = load_xcsp3(record['instance'])
                    metrics = sample.tsp_objective(one_hot(sample, record['assignment']), config['tsp_objective'])
                    self.assertEqual(record['objective'], metrics['objective'].item())
                    if record['step']:
                        self.assertAlmostEqual(record['loss_contribution'], record['discounted_return'] * record['negative_log_probability'])
                    else:
                        self.assertIsNone(record['discounted_return'])
                probes = read_jsonl(diag_dir / 'probes.jsonl.gz')
                self.assertEqual(len(probes), 3 * 3)
                self.assertEqual({r['epoch'] for r in probes}, {100})
                metadata = json.loads((diag_dir / 'metadata.json').read_text())
                self.assertEqual(metadata['frequency'], {'epoch_summary': 1, 'traces': 10, 'probes': 100})
                self.assertEqual(len(metadata['ordered_train_files']), 3)
                self.assertEqual(len(metadata['initial_weights_sha256']), 64)
                with self.assertRaises(FileExistsError):
                    TrainingDiagnostics(result_path, None, None, None, None, 0)
            self.assertEqual(histories['missing'], histories['false'])
            self.assertEqual(histories['missing'], histories['true'])
            for key in weights['missing']:
                for mode in ['false', 'true']:
                    if torch.is_tensor(weights['missing'][key]):
                        self.assertTrue(torch.equal(weights['missing'][key], weights[mode][key]), key)
                    else:
                        self.assertEqual(weights['missing'][key], weights[mode][key])


if __name__ == '__main__':
    unittest.main()
