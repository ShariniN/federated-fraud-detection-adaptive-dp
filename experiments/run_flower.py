# -*- coding: utf-8 -*-
"""Run ONE federated configuration and seed through the Flower framework (Ray simulation engine).

    python experiments/run_flower.py --config experiments/configs/full_system.yaml --seed 0
    python experiments/run_flower.py --config experiments/configs/baseline_dp_fedavg.yaml --seed 1 \
        --data data/final/pca72 --results results/final/federated --rounds 20

Every federated number in results/final comes from this script (directly or through
experiments/run_queue.py, which launches one process per run so that Ray starts clean).
Overrides let one YAML arm serve the sweeps (privacy budget, lambda, heterogeneity, model).
Existing runs (summary.json present) are skipped unless --force is given.
"""
import argparse
import logging
import os
import warnings

from _common import Logger, load_yaml, RESULTS_ROOT, code_fingerprint, folds_fingerprint

warnings.filterwarnings('ignore')


def build_cfg(args):
    cfg = load_yaml(args.config)
    cfg.setdefault('fl', {}); cfg.setdefault('dp', {}); cfg.setdefault('data', {}); cfg.setdefault('attack', {})
    if args.name: cfg['name'] = args.name
    if args.rounds: cfg['fl']['n_rounds'] = args.rounds
    if args.data: cfg['data']['processed_dir'] = args.data
    if args.epsilon is not None: cfg['dp']['target_epsilon'] = args.epsilon
    if args.lambda_adapt is not None: cfg['dp']['lambda_adapt'] = args.lambda_adapt
    if args.weighting: cfg['fl']['weighting'] = args.weighting
    if args.uncertainty_stat: cfg['dp']['uncertainty_stat'] = args.uncertainty_stat
    if args.eps_uncertainty is not None: cfg['dp']['eps_uncertainty'] = args.eps_uncertainty
    if args.model: cfg['model'] = args.model
    if args.max_grad_norm is not None: cfg['dp']['max_grad_norm'] = args.max_grad_norm
    if args.delta is not None: cfg['dp']['delta'] = args.delta
    if args.attack:
        cfg['attack'] = {'malicious_clients': args.malicious, 'type': args.attack, 'replacement_boost': args.boost}
    return cfg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--config', required=True)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--name', default=None)
    ap.add_argument('--rounds', type=int, default=None)
    ap.add_argument('--data', default=None, help='processed data directory (.npy layout)')
    ap.add_argument('--results', default=os.path.join(RESULTS_ROOT, 'federated'))
    ap.add_argument('--epsilon', type=float, default=None)
    ap.add_argument('--lambda-adapt', type=float, default=None)
    ap.add_argument('--weighting', default=None)
    ap.add_argument('--uncertainty-stat', default=None, choices=['marginal', 'benign'])
    ap.add_argument('--eps-uncertainty', type=float, default=None)
    ap.add_argument('--model', default=None, choices=['fraud_mlp', 'lr', 'resnet'])
    ap.add_argument('--max-grad-norm', type=float, default=None)
    ap.add_argument('--delta', type=float, default=None, help='DP delta for every bank (noise is re-solved for it)')
    ap.add_argument('--no-federated-eval', action='store_true',
                    help='banks send nothing computed from validation data except an accounted uncertainty release')
    ap.add_argument('--attack', default=None, choices=['label_flip', 'model_replacement'])
    ap.add_argument('--malicious', type=int, nargs='+', default=[1])
    ap.add_argument('--boost', type=float, default=5.0)
    ap.add_argument('--actors', type=int, default=3, help='concurrent Ray client actors')
    ap.add_argument('--threads', type=int, default=1, help='torch threads per client actor')
    ap.add_argument('--engine', choices=['flower', 'inprocess'], default='flower')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()

    cfg = build_cfg(args)
    code_sha, n_files = code_fingerprint()
    data_dir = cfg['data'].get('processed_dir', 'data/final/pca72')
    cfg['protocol'] = {'code_sha256': code_sha, 'code_files': n_files, 'folds_sha256': folds_fingerprint(data_dir),
                       'federated_eval': not args.no_federated_eval, 'engine': args.engine}
    run_dir = os.path.join(args.results, cfg['name'], f'seed_{args.seed}')
    if os.path.exists(os.path.join(run_dir, 'summary.json')) and not args.force:
        print(f"[{cfg['name']} seed {args.seed}] exists - skipped")
        return
    os.makedirs(run_dir, exist_ok=True)
    log = Logger(os.path.join(run_dir, 'run.log'))
    log(f'config {args.config} -> {run_dir} (engine={args.engine})')
    logging.getLogger('flwr').setLevel(logging.WARNING)
    if args.engine == 'flower':
        from src.federated.flower_engine import run_flower
        run_flower(cfg, args.seed, args.results, actors=args.actors, threads=args.threads, log=log,
                   federated_eval=not args.no_federated_eval)
    else:
        import torch
        torch.set_num_threads(args.threads)
        from src.federated.simulation import run_federated
        run_federated(cfg, args.seed, args.results, log=log)


if __name__ == '__main__':
    main()
