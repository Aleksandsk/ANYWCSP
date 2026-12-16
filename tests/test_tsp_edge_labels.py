import json
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

from src.csp.csp_data import CSP_Data
from src.data.dataset import load_xcsp3
from src.model.model import ANYCSP
from src.utils.diagnostic_probes import evaluate_probes, make_probe_definitions, one_hot


ROOT = Path(__file__).resolve().parents[1]
INSTANCE = str(sorted((ROOT / 'data/TravellingSalesman-m1-n15').glob('*.xml'))[0])
# City 1 is repeated and city 2 is unused, so both all_diff labels occur.
ASSIGNMENT = [10, 8, 7, 3, 6, 12, 1, 9, 1, 14, 0, 11, 13, 5, 4]
# Configs of runs that turn the key on. Every other shipped config keeps it off.
LE_VIOLATION_CONFIGS = {'TSP_duplicates_tour_mul_19000.json', 'TSP_duplicates_tour_cat_19000.json'}


def small_config(**overrides):
    config = json.loads((ROOT / 'configs/TSP/TSP_duplicates_tour_19000.json').read_text())
    config['hidden_dim'] = 8
    config.update(overrides)
    return config


def labelled(config):
    model = ANYCSP('unused-test-model', config)
    data = load_xcsp3(INSTANCE)
    data.init_adj()
    model.init_edge_labels(data)
    data.constraint_is_sat(one_hot(data, ASSIGNMENT), update_LE=True)
    return data


def satisfied_if_chosen(data):
    """For every tsp_edge label: does the constraint hold if only that value changes?"""
    first = data.constraints['all_diff'].num_edges
    result = []
    for cst, val in data.cst_edges[:, first:].t().tolist():
        changed = list(ASSIGNMENT)
        changed[int(data.var_idx[val])] = int(data.dom_idx[val])
        result.append(int(data.constraint_is_sat(one_hot(data, changed))[cst, 0]))
    return torch.tensor(result)


class TspEdgeLabelTests(unittest.TestCase):
    def test_key_in_shipped_configs_and_off_when_missing(self):
        names = {path.name for path in (ROOT / 'configs/TSP').glob('*.json')}
        self.assertTrue(LE_VIOLATION_CONFIGS <= names)
        for path in sorted((ROOT / 'configs/TSP').glob('*.json')):
            expected = path.name in LE_VIOLATION_CONFIGS
            self.assertIs(json.loads(path.read_text())['tsp_edge_le_violation'], expected, path.name)
        config = small_config()
        del config['tsp_edge_le_violation']  # Checkpoints saved before the key existed.
        self.assertIs(ANYCSP('unused-test-model', config).config['tsp_edge_le_violation'], False)

    def test_non_boolean_value_is_rejected(self):
        with self.assertRaises(ValueError):
            ANYCSP('unused-test-model', small_config(tsp_edge_le_violation='false'))

    def test_key_inverts_only_the_tsp_edge_labels(self):
        off = labelled(small_config(tsp_edge_le_violation=False))
        on = labelled(small_config(tsp_edge_le_violation=True))
        first = off.constraints['all_diff'].num_edges
        satisfied = satisfied_if_chosen(off)
        self.assertTrue(0 < int(satisfied.sum()) < satisfied.numel())

        self.assertTrue(torch.equal(off.LE[first:], satisfied))       # 1 = satisfies
        self.assertTrue(torch.equal(on.LE[first:], 1 - satisfied))    # 1 = violates
        self.assertTrue(torch.equal(off.LE[:first], on.LE[:first]))   # all_diff untouched
        self.assertTrue(torch.equal(off.edge_cost, on.edge_cost))

        assignment = one_hot(off, ASSIGNMENT)
        objective_config = small_config()['tsp_objective']
        for key, value in off.tsp_objective(assignment, objective_config).items():
            self.assertTrue(torch.equal(value, on.tsp_objective(assignment, objective_config)[key]), key)

    def test_forward_and_probes_use_the_model_polarity(self):
        for flag in (False, True):
            with self.subTest(tsp_edge_le_violation=flag):
                config = small_config(tsp_edge_le_violation=flag)
                model = ANYCSP('unused-test-model', config)
                seen = []
                forward = model.val2cst.forward

                def spy(data, h_val, assign):
                    seen.append(data.constraints['tsp_edge'].le_marks_violation)
                    return forward(data, h_val, assign)

                batch = CSP_Data.collate([load_xcsp3(INSTANCE), load_xcsp3(INSTANCE)])
                definitions = make_probe_definitions([INSTANCE], config['tsp_objective'])
                with patch.object(model.val2cst, 'forward', side_effect=spy):
                    with torch.inference_mode():
                        model(batch, 2)
                    calls_in_forward = len(seen)
                    evaluate_probes(model, definitions, 1, amp_enabled=False)
                self.assertEqual(calls_in_forward, 2)
                self.assertGreater(len(seen), calls_in_forward)
                self.assertEqual(set(seen), {flag})


if __name__ == '__main__':
    unittest.main()
