"""Inferencia TSP n15: métricas, trayectorias completas y referencias de costo.

Ejemplo: python analyze_tsp_n15.py --device cpu
El notebook analyze_tsp_n15.ipynb visualiza los JSON generados aquí.
"""

import argparse
from datetime import datetime, timezone
from glob import glob
import json
from pathlib import Path
import re
from statistics import mean
from uuid import uuid4
import xml.etree.ElementTree as ET

import numpy as np
import torch

from evaluate_tsp import (
    DEFAULT_MODEL, environment_metadata, evaluate_run, load_checkpoint,
    positive_int, save_results, sha256, summarize_instances, summarize_runs, utc_now,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / 'data/TravellingSalesman-m1-n15/*.xml'


def portable_path(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def load_cost_matrix(path):
    root = ET.parse(path).getroot()
    n = int(re.search(r'\d+', root.find("variables/array[@id='c']").attrib['size']).group())
    matrix = np.full((n, n), np.inf)
    supports = root.find('constraints/group/extension/supports').text
    for a, b, cost in re.findall(r'\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(-?\d+)\s*\)', supports):
        matrix[int(a), int(b)] = int(cost)
    if n < 2 or not np.isfinite(matrix[~np.eye(n, dtype=bool)]).all():
        raise ValueError(f'Las referencias requieren un grafo completo sin contar los bucles: {path}')
    return matrix


def route_metrics(assignment, costs):
    route = np.asarray(assignment, dtype=int)
    if len(route) != len(costs) or not ((route >= 0) & (route < len(costs))).all():
        raise ValueError('Asignación con tamaño o valores incorrectos.')
    edges = costs[route, np.roll(route, -1)]
    duplicate = len(route) - len(set(route))
    missing = int((~np.isfinite(edges)).sum())
    raw_cost = float(edges[np.isfinite(edges)].sum())
    valid = duplicate == 0 and missing == 0
    return {
        'assignment': route.tolist(),
        'tsp_tour_cost': raw_cost,
        'tsp_duplicate_penalty': duplicate,
        'tsp_missing_edge_penalty': missing,
        'self_loops': int((route == np.roll(route, -1)).sum()),
        'feasible': valid,
        'valid_tour_cost': raw_cost if valid else None,
    }


def validate_trajectory(trajectory, costs, config):
    """Check each recorded assignment against XML costs, not just aggregate metrics."""
    flags = config['tsp_objective']
    big_m = len(costs) * costs[np.isfinite(costs)].max() + 1
    for step, entry in enumerate(trajectory):
        if entry['step'] != step:
            raise ValueError('Faltan pasos en la trayectoria.')
        actual = route_metrics(entry['assignment'], costs)
        for key, value in actual.items():
            if entry[key] != value:
                raise ValueError(f'Métrica inconsistente en el paso {step}: {key}')
        objective = (
            flags['use_duplicate_penalty'] * big_m * actual['tsp_duplicate_penalty']
            + flags['use_missing_edge_penalty'] * big_m * actual['tsp_missing_edge_penalty']
            + flags['use_tour_cost'] * actual['tsp_tour_cost']
        )
        if not np.isclose(entry['tsp_objective'], objective):
            raise ValueError(f'Objetivo inconsistente en el paso {step}.')


def baseline_results(costs, run, instance_index):
    """Same starts and random-search candidate budget as the n100 notebook."""
    start = run['best_objective']['assignment'][0]
    rng_seed = instance_index * 10000 + run['seed']
    rng = np.random.default_rng(rng_seed)
    remaining = np.delete(np.arange(len(costs)), start)
    candidates = np.array([
        [start, *rng.permutation(remaining)] for _ in range(run['network_steps'] + 1)
    ])
    candidate_costs = costs[candidates, np.roll(candidates, -1, axis=1)].sum(axis=1)
    best_index = int(candidate_costs.argmin())
    route = [start]
    unused = set(range(len(costs))) - {start}
    while unused:
        city = min(unused, key=lambda city: (costs[route[-1], city], city))
        route.append(city)
        unused.remove(city)
    return {
        'random_search': {
            'rng_seed': rng_seed, 'candidates': len(candidates),
            'best_candidate_index': best_index,
            **route_metrics(candidates[best_index], costs),
        },
        'nearest_neighbor': route_metrics(route, costs),
    }


def comparison_summary(instances):
    rows = []
    for instance in instances:
        runs = instance['runs']
        if not runs:
            continue
        model_costs = [r['best_objective']['valid_tour_cost'] for r in runs if r['best_objective']['feasible']]
        random_cost = mean(r['references']['random_search']['valid_tour_cost'] for r in runs)
        greedy_cost = mean(r['references']['nearest_neighbor']['valid_tour_cost'] for r in runs)
        model_cost = mean(model_costs) if model_costs else None
        rows.append({
            'instance': instance['instance'], 'completed_runs': len(runs),
            'model_valid_runs': len(model_costs),
            'model_mean_valid_cost': model_cost,
            'random_search_mean_cost': random_cost,
            'nearest_neighbor_mean_cost': greedy_cost,
            'model_to_random_cost_ratio': model_cost / random_cost if model_cost is not None and random_cost > 0 else None,
            'model_to_nearest_neighbor_cost_ratio': model_cost / greedy_cost if model_cost is not None and greedy_cost > 0 else None,
        })
    def average(key):
        values = [row[key] for row in rows if row[key] is not None]
        return mean(values) if values else None
    return {
        'per_instance': rows,
        'mean_model_valid_cost_per_instance': average('model_mean_valid_cost'),
        'mean_random_search_cost_per_instance': average('random_search_mean_cost'),
        'mean_nearest_neighbor_cost_per_instance': average('nearest_neighbor_mean_cost'),
        'mean_model_to_random_cost_ratio': average('model_to_random_cost_ratio'),
        'mean_model_to_nearest_neighbor_cost_ratio': average('model_to_nearest_neighbor_cost_ratio'),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model_dir', type=Path, default=ROOT / DEFAULT_MODEL)
    parser.add_argument('--checkpoint_name', default='best')
    parser.add_argument('--data_path', default=str(DEFAULT_DATA), help='Archivo XML o patrón entre comillas')
    parser.add_argument('--network_steps', type=positive_int, default=200)
    parser.add_argument('--seeds', type=int, nargs='+', default=list(range(10)))
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--cpu_threads', type=positive_int, default=1)
    parser.add_argument('--output_dir', type=Path, help='Carpeta nueva; nunca sobrescribe resultados anteriores')
    args = parser.parse_args(argv)
    if len(set(args.seeds)) != len(args.seeds) or any(s < 0 or s >= 2**32 for s in args.seeds):
        parser.error('Las semillas deben ser distintas y estar en [0, 2**32).')
    files = sorted(Path(p).resolve() for p in glob(args.data_path))
    if not files or any(not p.is_file() or p.suffix != '.xml' for p in files):
        parser.error('No se encontraron instancias XML válidas.')
    name = ('cuda' if torch.cuda.is_available() else 'cpu') if args.device == 'auto' else args.device
    if name == 'cuda' and not torch.cuda.is_available():
        parser.error('Se solicitó CUDA, pero no está disponible.')
    device = torch.device(name)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output_dir = args.output_dir or ROOT / 'results' / f'tsp_n15_analysis_{stamp}_{uuid4().hex[:8]}'
    if output_dir.exists():
        raise FileExistsError(f'Usa una carpeta nueva: {output_dir}')
    model = load_checkpoint(args.model_dir, args.checkpoint_name, device)
    checkpoint = args.model_dir / f'{args.checkpoint_name}.pkl'
    train_pattern = model.config.get('train_data', {}).get('FILES', {}).get('path')
    training_files = {Path(p).resolve() for p in glob(str(ROOT / train_pattern))} if train_pattern else set()
    overlap = [portable_path(p) for p in files if p in training_files]
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / 'trajectories').mkdir()
    output = output_dir / 'evaluation.json'
    payload = {
        'schema_version': 2, 'status': 'running',
        'metadata': {
            'created_utc': utc_now(), 'model_dir': portable_path(args.model_dir),
            'checkpoint': portable_path(checkpoint), 'checkpoint_sha256': sha256(checkpoint),
            'checkpoint_global_step': model.global_step, 'model_config': model.config,
            'data_path': args.data_path, 'instance_files': [portable_path(p) for p in files],
            'expected_instances': len(files), 'expected_runs': len(files) * len(args.seeds),
            'network_steps': args.network_steps, 'seeds': args.seeds,
            'training_instance_overlap_count': len(overlap), 'training_instance_overlap': overlap,
            'analysis_scope': 'Training-instance evaluation, not a held-out generalization test.' if overlap else 'No overlap detected with configured training file paths.',
            'trajectory_path_base': 'Paths are relative to the directory containing evaluation.json.',
            'selection': 'Minimum configured TSP objective; first minimum on ties; step 0 is initialization.',
            'assignment_order': 'CSP variable order; closing edge included in costs, not appended to assignment.',
            'cost_semantics': 'valid_tour_cost is null for infeasible assignments; raw tsp_tour_cost is retained.',
            'reference_protocol': 'Same starting city. Random search: T+1 valid permutations. Nearest neighbor: cheapest unvisited city, ties by city index. Quality comparison, not equal runtime or optimality gaps.',
            'timing': 'Synchronized model forward only, excluding parsing, transfer, baselines and JSON writes.',
            'analysis_script_sha256': sha256(__file__),
            'evaluation_script_sha256': sha256(ROOT / 'evaluate_tsp.py'),
            'environment': environment_metadata(device),
        },
        'instances': [], 'summary': summarize_instances([], len(args.seeds)),
        'comparison': comparison_summary([]),
    }
    save_results(output, payload)
    previous_threads = torch.get_num_threads()
    if device.type == 'cpu':
        torch.set_num_threads(args.cpu_threads)
    print(f'Resultados: {output}', flush=True)
    print(f'{len(files)} instancias × {len(args.seeds)} semillas × {args.network_steps} pasos; dispositivo={device}', flush=True)
    print(f'Coincidencia con archivos de entrenamiento: {len(overlap)}/{len(files)}.', flush=True)
    try:
        for index, path in enumerate(files):
            costs = load_cost_matrix(path)
            instance = {'instance': portable_path(path), 'sha256': sha256(path), 'runs': [], 'summary': summarize_runs([])}
            payload['instances'].append(instance)
            trace_file = Path('trajectories') / f'{index:03d}_{path.stem}.json'
            traces = {'instance': instance['instance'], 'instance_sha256': instance['sha256'],
                      'checkpoint_sha256': payload['metadata']['checkpoint_sha256'], 'runs': {}}
            for seed in args.seeds:
                run = evaluate_run(model, path, seed, args.network_steps, device, include_trajectory=True)
                trajectory = run.pop('trajectory')
                validate_trajectory(trajectory, costs, model.config)
                run['references'] = baseline_results(costs, run, index)
                run['trajectory_file'] = str(trace_file)
                traces['runs'][str(seed)] = trajectory
                save_results(output_dir / trace_file, traces)
                instance['runs'].append(run)
                instance['summary'] = summarize_runs(instance['runs'])
                payload['summary'] = summarize_instances(payload['instances'], len(args.seeds))
                payload['comparison'] = comparison_summary(payload['instances'])
                save_results(output, payload)
                print(f'{path.name} seed={seed}: modelo={run["best_objective"]["valid_tour_cost"]}, '
                      f'aleatorio={run["references"]["random_search"]["valid_tour_cost"]}, '
                      f'vecino={run["references"]["nearest_neighbor"]["valid_tour_cost"]}', flush=True)
        payload['status'] = 'completed'
        payload['metadata']['finished_utc'] = utc_now()
        save_results(output, payload)
    except Exception as exc:
        payload['status'] = 'failed'
        payload['error'] = f'{type(exc).__name__}: {exc}'
        save_results(output, payload)
        raise
    finally:
        torch.set_num_threads(previous_threads)
    print(json.dumps(payload['summary'], indent=2), flush=True)
    print(json.dumps({k: v for k, v in payload['comparison'].items() if k != 'per_instance'}, indent=2), flush=True)
    return output


if __name__ == '__main__':
    main()
