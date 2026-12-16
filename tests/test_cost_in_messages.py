import json
from pathlib import Path
import unittest

import torch

from src.csp.csp_data import CSP_Data
from src.data.dataset import load_xcsp3
from src.model.layers import COST_IN_MESSAGES, aggregate
from src.model.model import ANYCSP
from src.utils.diagnostic_probes import evaluate_probes, make_probe_definitions, one_hot


ROOT = Path(__file__).resolve().parents[1]
N15 = str(sorted((ROOT / 'data/TravellingSalesman-m1-n15').glob('*.xml'))[0])
# The second file: its most expensive edge costs 30, against 36 in the n = 15 instance.
N20 = str(sorted((ROOT / 'data/TravellingSalesman-m1-n20').glob('*.xml'))[1])
HIDDEN = 8
BASE_CONFIG = 'TSP_duplicates_tour_19000.json'
# Configs of runs that put the cost in the messages. Every other shipped config keeps it off.
COST_CONFIGS = {'TSP_duplicates_tour_mul_19000.json': 'mul', 'TSP_duplicates_tour_cat_19000.json': 'cat'}
# One city per variable: 15 for the first instance, 20 for the second, with repeated cities in both.
CITIES = [10, 8, 7, 3, 6, 12, 1, 9, 1, 14, 0, 11, 13, 5, 4] + [3, 3, 17, 0, 9, 12, 5, 19, 1, 1, 8, 14, 2, 6, 11, 7, 16, 4, 10, 13]


def small_config(**overrides):
    config = json.loads((ROOT / 'configs/TSP/TSP_duplicates_tour_19000.json').read_text())
    config['hidden_dim'] = HIDDEN
    config.update(overrides)
    return config


def build(mode, base=None):
    """Model with the given mode. Weights that also exist in `base` are copied from it."""
    model = ANYCSP('unused-test-model', small_config(cost_in_messages=mode))
    if base is not None:
        model.load_state_dict(base.state_dict(), strict=False)
    return model


def labelled_batch(model):
    data = CSP_Data.collate([load_xcsp3(N15), load_xcsp3(N20)])
    data.init_adj()
    model.init_edge_labels(data)
    data.constraint_is_sat(one_hot(data, CITIES), update_LE=True)
    return data


def assignments(model, steps=6):
    data = CSP_Data.collate([load_xcsp3(N15), load_xcsp3(N20)])
    torch.manual_seed(1)
    with torch.no_grad():
        model(data, steps, return_all_assignments=True)
    return data.all_assignments


def cst2val_with_factor(model, data, x_val, r_cst, factor):
    """Constraint-to-value pass written out by hand, with each edge message multiplied by `factor`."""
    layer = model.cst2val
    messages = layer.cst_send(r_cst).view(2 * data.num_cst, HIDDEN)
    edge_messages = messages[2 * data.cst_edges[0] + data.LE] * factor
    received = torch.full((data.num_val, HIDDEN), float('-inf'))
    for edge, val in enumerate(data.cst_edges[1].tolist()):
        received[val] = torch.maximum(received[val], edge_messages[edge])
    return layer.val_rec(x_val + received) + x_val


class CostInMessagesTests(unittest.TestCase):
    def test_key_in_shipped_configs_and_none_when_missing(self):
        names = {path.name for path in (ROOT / 'configs/TSP').glob('*.json')}
        self.assertTrue(set(COST_CONFIGS) <= names)
        for path in sorted((ROOT / 'configs/TSP').glob('*.json')):
            config = json.loads(path.read_text())
            expected = COST_CONFIGS.get(path.name, 'none')
            self.assertEqual(config['cost_in_messages'], expected, path.name)
            self.assertEqual(ANYCSP('unused-test-model', config).cst2val.cost_in_messages, expected, path.name)
        config = small_config()
        del config['cost_in_messages']  # Checkpoints saved before the key existed.
        self.assertEqual(ANYCSP('unused-test-model', config).config['cost_in_messages'], 'none')

    def test_cost_configs_change_only_the_two_keys_of_the_base_run(self):
        base = json.loads((ROOT / 'configs/TSP' / BASE_CONFIG).read_text())
        for name, mode in COST_CONFIGS.items():
            with self.subTest(config=name):
                config = json.loads((ROOT / 'configs/TSP' / name).read_text())
                self.assertEqual(list(config), list(base))
                changed = {key: config[key] for key in base if config[key] != base[key]}
                self.assertEqual(changed, {'tsp_edge_le_violation': True, 'cost_in_messages': mode})
                self.assertEqual(config['epochs'], 19000)

    def test_unknown_value_is_rejected(self):
        for value in ('both', 'MUL', '', True, None):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    build(value)

    def test_edge_cost_is_relative_to_the_most_expensive_edge_of_each_instance(self):
        data = labelled_batch(build('none'))
        tsp = data.constraints['tsp_edge']
        first = data.constraints['all_diff'].num_edges
        instance_max = [float(load_xcsp3(path).constraints['tsp_edge'].pair_cost.max()) for path in (N15, N20)]
        self.assertNotEqual(instance_max[0], instance_max[1])

        expected = []
        for cst, val in tsp.cst_edges.t().tolist():
            cities = list(CITIES)
            cities[int(data.var_idx[val])] = int(data.dom_idx[val])
            raw = tsp.pair_cost[cst, cities[int(tsp.src_var_idx[cst])], cities[int(tsp.dst_var_idx[cst])]]
            expected.append(float(raw) / instance_max[int(tsp.batch[cst])])
        expected = torch.tensor(expected).view(-1, 1)

        self.assertEqual(tuple(data.edge_cost.shape), (data.num_edges, 1))
        self.assertTrue(torch.all(data.edge_cost[:first] == 0.0))  # all_diff edges have no cost
        self.assertTrue(torch.allclose(data.edge_cost[first:], expected, atol=1.0e-6))
        self.assertGreater(float(data.edge_cost.max()), 0.5)
        self.assertLessEqual(float(data.edge_cost.max()), 1.0)

    def test_aggregate_transforms_each_edge_message_before_reducing(self):
        msg = torch.tensor([[1.0, -1.0], [2.0, 0.0]])
        out_idx = torch.tensor([0, 1, 1])
        in_idx = torch.tensor([0, 0, 1])
        scale = torch.tensor([[3.0], [1.0], [0.5]])
        plain = aggregate(msg, out_idx, in_idx, 2, 'max')
        scaled = aggregate(msg, out_idx, in_idx, 2, 'max', edge_fn=lambda m: m * scale)
        self.assertTrue(torch.equal(plain, torch.tensor([[2.0, 0.0], [2.0, 0.0]])))
        self.assertTrue(torch.equal(scaled, torch.tensor([[3.0, 0.0], [1.0, 0.0]])))

    def test_parameters_added_by_each_mode(self):
        self.assertEqual(COST_IN_MESSAGES, ('none', 'mul', 'mul_gain', 'cat'))
        base = build('none').state_dict()
        added = {mode: {k: v.numel() for k, v in build(mode).state_dict().items() if k not in base}
                 for mode in COST_IN_MESSAGES}
        for mode in COST_IN_MESSAGES:
            self.assertTrue(set(base) <= set(build(mode).state_dict()), mode)
        self.assertEqual(added['none'], {})
        self.assertEqual(added['mul'], {})
        self.assertEqual(added['mul_gain'], {'cst2val.cost_gain': HIDDEN})
        self.assertTrue(all(k.startswith('cst2val.cost_enc.') for k in added['cat']))
        self.assertEqual(sum(added['cat'].values()), (HIDDEN + 1) * HIDDEN + HIDDEN + HIDDEN * HIDDEN + 2 * HIDDEN)

    def test_zero_gain_reproduces_the_search_without_cost(self):
        base = build('none')
        gain = build('mul_gain', base)
        self.assertTrue(torch.equal(gain.cst2val.cost_gain, torch.zeros(HIDDEN)))
        reference = assignments(base)
        self.assertTrue(torch.equal(assignments(gain), reference))
        self.assertEqual(tuple(reference.shape), (35, 7))

    def test_each_mode_applies_its_formula_on_the_edge_messages(self):
        base = build('none')
        data = labelled_batch(base)
        torch.manual_seed(2)
        x_val = torch.randn(data.num_val, HIDDEN)
        r_cst = torch.randn(data.num_cst, HIDDEN)
        cost = data.edge_cost
        gamma = torch.linspace(-1.0, 1.0, HIDDEN)

        with torch.no_grad():
            plain = base.cst2val(data, x_val, r_cst)
            self.assertTrue(torch.allclose(plain, cst2val_with_factor(base, data, x_val, r_cst, 1.0), atol=1.0e-6))

            mul = build('mul', base)
            out = mul.cst2val(data, x_val, r_cst)
            self.assertTrue(torch.allclose(out, cst2val_with_factor(base, data, x_val, r_cst, 1.0 + cost), atol=1.0e-6))
            self.assertFalse(torch.allclose(out, plain, atol=1.0e-4))

            gain = build('mul_gain', base)
            gain.cst2val.cost_gain.copy_(gamma)
            out = gain.cst2val(data, x_val, r_cst)
            self.assertTrue(
                torch.allclose(out, cst2val_with_factor(base, data, x_val, r_cst, 1.0 + cost * gamma), atol=1.0e-6))
            self.assertFalse(torch.allclose(out, plain, atol=1.0e-4))

            cat = build('cat', base)
            out = cat.cst2val(data, x_val, r_cst)
            self.assertEqual(out.shape, plain.shape)
            self.assertFalse(torch.allclose(out, plain, atol=1.0e-4))
            # The encoder reads the cost: another cost on the same edges gives another result.
            data.edge_cost = 1.0 - cost
            self.assertFalse(torch.allclose(cat.cst2val(data, x_val, r_cst), out, atol=1.0e-4))

    def test_gradient_reaches_the_cost_parameters(self):
        for mode, prefix in (('mul_gain', 'cst2val.cost_gain'), ('cat', 'cst2val.cost_enc.')):
            with self.subTest(cost_in_messages=mode):
                model = build(mode).train()
                data = CSP_Data.collate([load_xcsp3(N15), load_xcsp3(N20)])
                torch.manual_seed(1)
                model(data, 3, return_log_probs=True)
                data.all_log_probs.sum().backward()
                grads = [p.grad for name, p in model.named_parameters() if name.startswith(prefix)]
                self.assertTrue(grads)
                for grad in grads:
                    self.assertIsNotNone(grad)
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_forward_and_probes_run_with_every_mode(self):
        for mode in COST_IN_MESSAGES:
            with self.subTest(cost_in_messages=mode):
                config = small_config(cost_in_messages=mode)
                model = ANYCSP('unused-test-model', config)
                self.assertEqual(tuple(assignments(model, steps=3).shape), (35, 4))
                definitions = make_probe_definitions([N15], config['tsp_objective'])
                evaluate_probes(model, definitions, 1, amp_enabled=False)


if __name__ == '__main__':
    unittest.main()
