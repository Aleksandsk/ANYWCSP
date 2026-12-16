"""Fixed teacher-forced contexts for comparing policies without sampling actions."""

from contextlib import contextmanager
import random

import numpy as np
import torch

from src.data.dataset import load_xcsp3


def one_hot(data, values):
    values = torch.as_tensor(values, device=data.device)
    return (data.domain == values[data.var_idx]).float().view(-1, 1)


def candidate_metrics(data, values, objective_config):
    assignment = one_hot(data, values)
    metrics = data.tsp_objective(assignment, objective_config)
    result = {k: float(v.item()) for k, v in metrics.items() if k != 'big_m'}
    result['feasible'] = result['duplicate_penalty'] == 0 and result['missing_edge_penalty'] == 0
    return result


def make_probe_definitions(paths, objective_config):
    """Use a private RNG and fixed city 0, independent of the training seed."""
    rng = np.random.default_rng(0)
    definitions = []
    for path in paths:
        data = load_xcsp3(path)
        n = data.num_var
        if n < 2 or not torch.equal(data.domain, data.dom_idx):
            raise ValueError('TSP diagnostics require city domains 0..n-1 and n >= 2.')
        edges = data.constraints['tsp_edge']
        costs = edges.pair_cost[0].numpy()
        exists = edges.pair_exists[0].numpy()
        initial = rng.integers(n, size=n).tolist()
        initial[0] = 0
        route, remaining = [0], set(range(1, n))
        while remaining:
            choices = [city for city in remaining if exists[route[-1], city]]
            if not choices:
                raise ValueError(f'Cannot build a nearest-neighbor probe for {path}.')
            city = min(choices, key=lambda c: (costs[route[-1], c], c))
            route.append(city)
            remaining.remove(city)
        invalid = route.copy()
        invalid[-1] = invalid[-2]
        candidates = {'nearest_neighbor': route, 'duplicate': invalid}
        metrics = {name: candidate_metrics(data, a, objective_config) for name, a in candidates.items()}
        if not metrics['nearest_neighbor']['feasible']:
            raise ValueError(f'Nearest-neighbor probe is not a valid closed tour for {path}.')
        definitions.append({
            'instance': path,
            'initial_assignment': initial,
            'forced_prefix': [invalid, route],
            'candidates': candidates,
            'candidate_metrics': metrics,
        })
    return definitions


@contextmanager
def preserve_rng(device):
    numpy_state, python_state = np.random.get_state(), random.getstate()
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def evaluate_probes(model, definitions, epoch, amp_enabled):
    """Recompute hidden states from the SAME fixed prefix at every checkpoint.

    No calls to model.forward/init_fixed_first_var or multinomial: those would
    draw random actions. These records are comparisons, not training examples.
    """
    device = next(model.parameters()).device
    was_training = model.training
    records = []
    try:
        with preserve_rng(device), torch.inference_mode():
            model.eval()
            for definition in definitions:
                data = load_xcsp3(definition['instance'])
                data.to(device)
                data.init_adj()
                model.init_edge_labels(data)
                data.init_constraint_weights(weight_all_diff=model.weight_all_diff_reward)
                hidden = model.h_val_init.tile(data.num_val, 1)
                contexts = [definition['initial_assignment']] + definition['forced_prefix']
                for context_step, values in enumerate(contexts, start=1):
                    assignment = one_hot(data, values)
                    data.constraint_is_sat(assignment, update_LE=True)
                    with torch.cuda.amp.autocast(enabled=amp_enabled):
                        r_cst, x_val = model.val2cst(data, hidden, assignment)
                        y_val = model.cst2val(data, x_val, r_cst)
                        z_val = model.val2val(data, y_val)
                        hidden = model.val_cell(z_val, hidden)
                        logits = model.policy(hidden)
                        probabilities = data.value_softmax(logits).view(-1)
                    scores = {}
                    for name, candidate in definition['candidates'].items():
                        selected = probabilities[one_hot(data, candidate).flatten().bool()].clone()
                        if model.fix_first_var:
                            selected[0] = 1.0  # Same fixed city in every candidate and context.
                        exact = -selected.log().sum()
                        stabilized = -(selected + 1e-5).log().sum()
                        scores[name] = {
                            'negative_log_probability': float(stabilized.item()) if torch.isfinite(stabilized) else None,
                            'exact_negative_log_probability': float(exact.item()) if torch.isfinite(exact) else None,
                            'has_zero_probability': bool((selected == 0).any().item()),
                            'nonfinite_probabilities': bool((~selected.isfinite()).any().item()),
                        }
                    records.append({
                        'epoch': epoch, 'optimizer_step': model.global_step,
                        'instance': definition['instance'], 'context_step': context_step,
                        'scores': scores,
                    })
    finally:
        model.train(was_training)
    return records
