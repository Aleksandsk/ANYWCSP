"""Optional, append-only TSP training diagnostics. No changes to rewards or updates.

epochs.jsonl: one compact summary/epoch; traces.jsonl.gz: three fixed instances
every 10 epochs; probes.jsonl.gz: fixed-context scores every 100 epochs.
All aggregate means weight observations, including the final smaller batch.
"""

from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import subprocess
import time

import numpy as np
import torch

from src.utils.config_utils import use_diagnostics, use_tsp_objective
from src.utils.diagnostic_probes import make_probe_definitions, evaluate_probes


TRACE_INTERVAL = 10
PROBE_INTERVAL = 100
TRACE_INSTANCES = 3
SCHEMA_VERSION = 1
ROOT = Path(__file__).resolve().parents[2]


def validate_diagnostics_config(config):
    enabled = use_diagnostics(config)
    if enabled and (not use_tsp_objective(config) or config.get('sampling') != 'global'
                    or config.get('reward') != 'improve' or 'FILES' not in config.get('train_data', {})):
        raise ValueError('diagnostics=true requires a TSP objective, global sampling, improve rewards, and FILES training data.')
    return enabled


def diagnostics_directory(results_path):
    path = Path(results_path)
    run = path.name.removesuffix('_epochs.json').removeprefix('models_')
    return path.parent / f'diagnostics_{run}'


def file_hash(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def weights_hash(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def git_output(*args):
    try:
        return subprocess.check_output(['git', *args], cwd=ROOT, stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def stats(values):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    return {
        'count': int(values.size), 'nonfinite_count': int(values.size - finite.size),
        'mean': float(finite.mean()) if finite.size else None,
        'std': float(finite.std()) if finite.size else None,
        'min': float(finite.min()) if finite.size else None,
        'max': float(finite.max()) if finite.size else None,
    }


def number(value):
    value = float(value)
    return value if np.isfinite(value) else None


def append_jsonl(path, records, compressed=False):
    if not records:
        return
    # One write per epoch, with no growing in-memory history. Each gzip append
    # is a complete member, readable by gzip.open while training is running.
    payload = ''.join(json.dumps(record, separators=(',', ':'), allow_nan=False) + '\n' for record in records)
    if compressed:
        with gzip.open(path, 'at', encoding='utf-8', compresslevel=3) as stream:
            stream.write(payload)
    else:
        with open(path, 'a', encoding='utf-8') as stream:
            stream.write(payload)


class EpochDiagnostics:
    def __init__(self, epoch, global_step, trace_paths):
        self.epoch = epoch
        self.global_step_start = global_step
        self.trace_paths = set(trace_paths) if epoch % TRACE_INTERVAL == 0 else set()
        self.started = time.perf_counter()
        self.train_seconds = None
        self.batches, self.updates, self.traces = [], [], []

    @staticmethod
    @torch.no_grad()
    def snapshot_parameters(model):
        return [p.detach().clone() for p in model.parameters() if p.requires_grad]

    @torch.no_grad()
    def record_update(self, model, before, gradient_norm, learning_rate, scale_before, scale_after):
        parameters = [p for p in model.parameters() if p.requires_grad]
        delta2 = torch.stack([(p.detach() - old).float().square().sum() for p, old in zip(parameters, before)]).sum()
        norm2 = torch.stack([p.float().square().sum() for p in before]).sum()
        packed = torch.stack([torch.as_tensor(gradient_norm, device=delta2.device),
                              delta2.sqrt(), delta2.sqrt() / (norm2.sqrt() + 1e-12)]).cpu().tolist()
        self.updates.append({
            'optimizer_step': model.global_step + 1,
            'gradient_norm_before_clip': number(packed[0]),
            'absolute_parameter_change': number(packed[1]),
            'relative_parameter_change': number(packed[2]),
            'learning_rate': float(learning_rate),
            'skipped': scale_after < scale_before,
            'scaler_scale': float(scale_after),
        })

    def record_batch(self, data, components):
        # All small metric histories cross to CPU together, once per batch.
        pad = torch.full_like(data.all_objective[:, :1], float('nan'))
        arrays = torch.stack([
            data.all_objective, data.all_tour_cost, data.all_duplicate_penalty,
            data.all_missing_edge_penalty, data.all_num_unsat, components['reward'],
            torch.cat([pad, components['discounted_return']], dim=1),
            torch.cat([pad, components['negative_log_probability']], dim=1),
            torch.cat([pad, data.diagnostic_entropy], dim=1),
        ]).detach().float().cpu().numpy()
        assignments = data.all_assignments.detach().cpu().numpy()
        batch = data.batch.detach().cpu().numpy()
        free = np.ones(data.num_var, dtype=bool)
        fixed = getattr(data, 'fixed_var_idx', None)
        if fixed is not None:
            free[fixed.detach().cpu().numpy()] = False
        for i, path in enumerate(data.instance_paths):
            history = arrays[:, i, :].astype(np.float64)
            route = assignments[batch == i, :].T
            free_variables = free[batch == i]
            changed = ((route[1:, free_variables] != route[:-1, free_variables]).mean(axis=1)
                       if free_variables.any() else np.zeros(len(route) - 1))
            feasible = (history[2] == 0) & (history[3] == 0) & (history[4] == 0)
            first_valid = np.flatnonzero(feasible)
            best_step = int(history[0].argmin())
            row = {
                'history': history, 'best_step': best_step, 'feasible': feasible,
                'first_valid': int(first_valid[0]) if len(first_valid) else None,
                'unique_ratio': len(np.unique(route, axis=0)) / len(route),
                'changed': changed,
            }
            self.batches.append(row)
            if os.fspath(path) not in self.trace_paths:
                continue
            best_so_far = float('inf')
            for step, assignment in enumerate(route):
                new_best = step > 0 and history[0, step] < best_so_far
                best_so_far = min(best_so_far, history[0, step])
                self.traces.append({
                    'epoch': self.epoch, 'optimizer_step': self.global_step_start + len(self.updates),
                    'instance': os.fspath(path), 'step': step,
                    'assignment': assignment.tolist(),
                    'objective': number(history[0, step]), 'tour_cost': number(history[1, step]),
                    'duplicates': number(history[2, step]), 'missing_edges': number(history[3, step]),
                    'unsat_count': number(history[4, step]),
                    'self_loops': int((assignment == np.roll(assignment, -1)).sum()),
                    'feasible': bool(feasible[step]), 'is_new_best': bool(new_best),
                    'immediate_reward': number(history[5, step]),
                    'discounted_return': number(history[6, step]),
                    'negative_log_probability': number(history[7, step]),
                    'loss_contribution': number(history[6, step] * history[7, step]),
                    'normalized_entropy': number(history[8, step]),
                    'changed_variable_fraction': number(changed[step - 1]) if step else None,
                })

    def summary(self, global_step_end, training_loss):
        rewards = np.concatenate([r['history'][5, 1:] for r in self.batches])
        returns = np.concatenate([r['history'][6, 1:] for r in self.batches])
        neg_logp = np.concatenate([r['history'][7, 1:] for r in self.batches])
        products = returns * neg_logp
        positive = rewards > 0
        valid_steps = [r['first_valid'] for r in self.batches if r['first_valid'] is not None]
        quality = {}
        for i, key in enumerate(['objective', 'tour_cost', 'duplicates', 'missing_edges', 'unsat_count']):
            quality[f'initial_{key}'] = stats([r['history'][i, 0] for r in self.batches])
            quality[f'best_{key}'] = stats([r['history'][i, r['best_step']] for r in self.batches])
        quality['selected_valid_tour_cost'] = stats([
            r['history'][1, r['best_step']] for r in self.batches if r['feasible'][r['best_step']]
        ])
        quality['best_valid_tour_cost'] = stats([
            r['history'][1, r['feasible']].min() for r in self.batches if r['feasible'].any()
        ])
        gradients = np.array([r['gradient_norm_before_clip'] for r in self.updates], dtype=float)
        reconstructed_loss = float(products.mean())
        return_sum = float(returns.sum())
        return {
            'schema_version': SCHEMA_VERSION, 'epoch': self.epoch,
            'optimizer_step_start': self.global_step_start, 'optimizer_step_end': global_step_end,
            'counts': {'rollouts': len(self.batches), 'search_steps': len(rewards), 'optimizer_steps': len(self.updates)},
            'reward': {
                'positive_count': int(positive.sum()), 'positive_fraction': float(positive.mean()),
                'immediate': stats(rewards), 'positive': stats(rewards[positive]),
                'rollout_total': stats([r['history'][5, 1:].sum() for r in self.batches]),
            },
            'loss_components': {
                'loss_mean': number(training_loss), 'reconstructed_loss_mean': number(reconstructed_loss),
                'decomposition_residual': number(training_loss - reconstructed_loss),
                'discounted_return': stats(returns), 'negative_log_probability': stats(neg_logp),
                'loss_contribution': stats(products),
                'return_weighted_negative_log_probability': number(products.sum() / return_sum) if return_sum > 0 else None,
            },
            'quality': quality,
            'feasibility': {
                'initial_valid_count': sum(bool(r['feasible'][0]) for r in self.batches),
                'ever_valid_count': len(valid_steps), 'never_valid_count': len(self.batches) - len(valid_steps),
                'selected_best_valid_count': sum(bool(r['feasible'][r['best_step']]) for r in self.batches),
                'first_valid_step': stats(valid_steps),
                'first_valid_step_counts': dict(sorted(Counter(valid_steps).items())),
                'feasible_search_step_count': sum(int(r['feasible'][1:].sum()) for r in self.batches),
            },
            'sampling': {
                'normalized_entropy': stats(np.concatenate([r['history'][8, 1:] for r in self.batches])),
                'unique_assignment_ratio': stats([r['unique_ratio'] for r in self.batches]),
                'changed_variable_fraction': stats(np.concatenate([r['changed'] for r in self.batches])),
            },
            'optimizer': {
                'gradient_norm_before_clip': stats(gradients),
                'clipped_updates': int((gradients[np.isfinite(gradients)] > 1).sum()),
                'nonfinite_gradient_updates': int((~np.isfinite(gradients)).sum()),
                'absolute_parameter_change': stats([r['absolute_parameter_change'] for r in self.updates]),
                'relative_parameter_change': stats([r['relative_parameter_change'] for r in self.updates]),
                'learning_rate': stats([r['learning_rate'] for r in self.updates]),
                'skipped_updates': sum(r['skipped'] for r in self.updates),
                # Five small records/epoch for this dataset; exposes individual skipped/clipped updates.
                'updates': self.updates,
            },
            'timing': {'training_epoch_seconds': self.train_seconds},
        }


class TrainingDiagnostics:
    def __init__(self, results_path, config, model, train_data, val_data, seed, pretrained_dir=None, arguments=None):
        self.path = diagnostics_directory(results_path)
        if self.path.exists():
            raise FileExistsError(f'Diagnostic directory already exists: {self.path}. Use a new model_dir; existing diagnostics are never overwritten.')
        paths = list(map(os.fspath, train_data.files))
        self.trace_paths = sorted(set(paths))[:TRACE_INSTANCES]
        self.probes = make_probe_definitions(self.trace_paths, model.tsp_objective_config)
        self.amp_enabled = next(model.parameters()).device.type == 'cuda'
        self.path.mkdir(parents=True)
        self.epochs_path = self.path / 'epochs.jsonl'
        self.traces_path = self.path / 'traces.jsonl.gz'
        self.probes_path = self.path / 'probes.jsonl.gz'
        self.epochs_path.touch()
        for path in [self.traces_path, self.probes_path]:
            with gzip.open(path, 'wt', encoding='utf-8'):
                pass
        device = next(model.parameters()).device
        source_files = ['train.py'] + sorted(str(p.relative_to(ROOT)) for p in (ROOT / 'src').rglob('*.py'))
        metadata = {
            'schema_version': SCHEMA_VERSION, 'created_at': datetime.now(timezone.utc).isoformat(),
            'config': config, 'seed': seed, 'model_dir': model.model_dir, 'pretrained_dir': pretrained_dir,
            'training_arguments': arguments,
            'optimizer': {
                'name': 'Adam', 'gradient_clip_norm': 1.0,
                'planned_scheduler_steps': config['epochs'] * ((len(train_data) + config['batch_size'] - 1) // config['batch_size']),
            },
            'initial_optimizer_step': model.global_step, 'initial_weights_sha256': weights_hash(model),
            'git_commit': git_output('rev-parse', 'HEAD'), 'git_status': git_output('status', '--short'),
            'source_sha256': {p: file_hash(ROOT / p) for p in source_files},
            'environment': {
                'python': platform.python_version(), 'platform': platform.platform(),
                'packages': {p: package_version(p) for p in ['torch', 'numpy', 'torch-geometric', 'torch-scatter']},
                'device': str(device), 'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                'cuda': torch.version.cuda, 'cudnn': torch.backends.cudnn.version(),
                'amp_enabled': self.amp_enabled,
                'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
                'cudnn_benchmark': torch.backends.cudnn.benchmark,
                'cudnn_deterministic': torch.backends.cudnn.deterministic,
                'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                'slurm_job_id': os.environ.get('SLURM_JOB_ID'),
                'slurm_job_name': os.environ.get('SLURM_JOB_NAME'),
            },
            'ordered_train_files': [{'path': p, 'sha256': file_hash(p)} for p in paths],
            'ordered_validation_files': [{'path': os.fspath(p), 'sha256': file_hash(p)}
                                         for p in getattr(val_data, 'files', [])],
            'frequency': {'epoch_summary': 1, 'traces': TRACE_INTERVAL, 'probes': PROBE_INTERVAL},
            'trace_instances': self.trace_paths, 'probe_seed': 0, 'probe_definitions': self.probes,
            'definitions': {
                'reward': 'max(0, (minimum objective before step t - objective[t]) / big_m)',
                'return': 'G[t] = sum(discount**(k-t) * reward[k], k=t..T)',
                'negative_log_probability': '-sum_j log(p[j, sampled_city] + 1e-5), fixed-variable p=1; same as loss',
                'loss': 'mean(G * negative_log_probability); mean(G) * return_weighted_negative_log_probability',
                'initialization': 'step 0: reward=0; return/log_probability/loss/entropy/changed_fraction=null',
                'entropy': 'mean variable entropy / log(domain_size), excluding the fixed variable; domains of size 1 contribute 0',
                'unique_assignment_ratio': 'distinct complete assignments among steps 0..T divided by T+1',
                'feasible': 'duplicates=0 and missing_edges=0 and unsat_count=0',
                'best': 'earliest minimum configured objective, including initialization',
                'stats': 'count includes nonfinite observations; mean/std/min/max use only finite observations; std is population std',
                'probe': 'teacher-forced fixed contexts, eval mode, training precision, no sampled actions; RNG state preserved',
                'optimizer_step': 'attempted update counter; skipped updates are recorded separately',
                'trace_optimizer_step': 'the update using this rollout; assignments were sampled BEFORE that update',
            },
        }
        (self.path / 'metadata.json').write_text(json.dumps(metadata, indent=2, allow_nan=False) + '\n')

    def begin_epoch(self, epoch, global_step):
        return EpochDiagnostics(epoch, global_step, self.trace_paths)

    def finish_epoch(self, epoch, model, training_loss):
        summary = epoch.summary(model.global_step, training_loss)
        started = time.perf_counter()
        probes = evaluate_probes(model, self.probes, epoch.epoch, self.amp_enabled) if epoch.epoch % PROBE_INTERVAL == 0 else []
        summary['timing']['probe_seconds'] = time.perf_counter() - started if probes else 0.0
        started = time.perf_counter()
        append_jsonl(self.traces_path, epoch.traces, compressed=True)
        append_jsonl(self.probes_path, probes, compressed=True)
        summary['timing']['trace_and_probe_write_seconds'] = time.perf_counter() - started
        append_jsonl(self.epochs_path, [summary])
