import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import analyze_tsp_n15 as analysis


class ReferenceTests(unittest.TestCase):
    def test_greedy_visits_each_city_once_and_includes_directed_closing_edge(self):
        costs = np.array([
            [np.inf, 1, 9, 8], [8, np.inf, 1, 7],
            [4, 3, np.inf, 1], [2, 8, 9, np.inf],
        ])
        run = {'seed': 7, 'network_steps': 3, 'best_objective': {'assignment': [0, 2, 1, 3]}}
        refs = analysis.baseline_results(costs, run, instance_index=0)
        self.assertEqual(refs['nearest_neighbor']['assignment'], [0, 1, 2, 3])
        self.assertEqual(refs['nearest_neighbor']['valid_tour_cost'], 5)
        self.assertEqual(refs['random_search']['candidates'], 4)
        self.assertEqual(refs, analysis.baseline_results(costs, run, instance_index=0))
        for result in refs.values():
            self.assertEqual(sorted(result['assignment']), [0, 1, 2, 3])
            self.assertEqual(result['assignment'][0], 0)
            self.assertTrue(result['feasible'])

    def test_no_valid_model_tours_do_not_become_zero_cost_comparisons(self):
        instances = [{'instance': 'example.xml', 'runs': [{
            'best_objective': {'valid_tour_cost': None, 'feasible': False},
            'references': {'random_search': {'valid_tour_cost': 9}, 'nearest_neighbor': {'valid_tour_cost': 5}},
        }]}]
        summary = analysis.comparison_summary(instances)
        self.assertIsNone(summary['mean_model_valid_cost_per_instance'])
        self.assertIsNone(summary['mean_model_to_nearest_neighbor_cost_ratio'])
        self.assertEqual(summary['mean_nearest_neighbor_cost_per_instance'], 5)
        json.dumps(summary, allow_nan=False)


class AnalysisIntegrationTests(unittest.TestCase):
    def test_inference_references_and_full_trajectory_share_the_same_run(self):
        instance = sorted((analysis.ROOT / 'data/TravellingSalesman-m1-n15').glob('*.xml'))[0]
        checkpoint = analysis.ROOT / analysis.DEFAULT_MODEL / 'best.pkl'
        old_hash = analysis.sha256(checkpoint)
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / 'analysis'
            args = ['--data_path', str(instance), '--network_steps', '3', '--seeds', '0', '1',
                    '--device', 'cpu', '--output_dir', str(output_dir)]
            with contextlib.redirect_stdout(io.StringIO()):
                result_path = analysis.main(args)
            result = json.loads(result_path.read_text())
            self.assertEqual(result['status'], 'completed')
            self.assertEqual(result['metadata']['training_instance_overlap_count'], 1)
            self.assertEqual(result['summary']['completed_runs'], 2)
            self.assertEqual(result['summary']['completed_instances'], 1)
            costs = analysis.load_cost_matrix(instance)
            for run in result['instances'][0]['runs']:
                trace = json.loads((output_dir / run['trajectory_file']).read_text())
                records = trace['runs'][str(run['seed'])]
                self.assertEqual([r['step'] for r in records], [0, 1, 2, 3])
                self.assertIsNone(records[0]['changed_variables'])
                self.assertTrue(records[0]['new_best_objective'])
                expected = min(records, key=lambda r: r['tsp_objective'])
                self.assertEqual(run['best_objective']['assignment'], expected['assignment'])
                self.assertEqual(run['best_objective']['step'], expected['step'])
                analysis.validate_trajectory(records, costs, result['metadata']['model_config'])
                for entry in records:
                    self.assertEqual(len(entry['assignment']), 15)
                for baseline in run['references'].values():
                    self.assertTrue(baseline['feasible'])
                    self.assertEqual(sorted(baseline['assignment']), list(range(15)))
                self.assertEqual(trace['checkpoint_sha256'], old_hash)
            with self.assertRaises(FileExistsError):
                analysis.main(args)
            self.assertEqual(analysis.sha256(checkpoint), old_hash)


if __name__ == '__main__':
    unittest.main()
