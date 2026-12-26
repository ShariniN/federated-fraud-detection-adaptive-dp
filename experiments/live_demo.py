# -*- coding: utf-8 -*-
"""Short Flower federation for the dashboard's "Live demo" page.

    python experiments/live_demo.py --arm baseline_dp_fedavg --rounds 3 --seed 0
    python experiments/live_demo.py --arm baseline_dp_fedavg --rounds 3 --seed 0 --secure

Every run takes the engine's hold-out-free path (score_holdout=False): the chronological hold-out,
which is frozen, is never loaded, and no bank's test or calibration fold is scored. Banks train on
their training folds; the dashboard charts the shared model on the pooled validation folds. Banks
send nothing computed from validation data (federated evaluation is off).

Output goes to results/final/live_demo (ignored by git). A demo run is a demonstration only and is
never used as evidence for any result.
"""
import argparse
import logging
import os
import sys
import warnings

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from _common import Logger, load_yaml  # noqa: E402

warnings.filterwarnings('ignore')
ARMS = ('baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system', 'component2_benign',
        'full_system_benign')


def build_cfg(args):
    cfg = load_yaml(os.path.join(ROOT, 'experiments', 'configs', f'{args.arm}.yaml'))
    cfg.setdefault('fl', {}); cfg.setdefault('dp', {}); cfg.setdefault('data', {}); cfg.setdefault('attack', {})
    cfg['name'] = f"demo_{args.arm}{'_secure' if args.secure else ''}"
    cfg['fl']['n_rounds'] = args.rounds
    cfg['data']['processed_dir'] = args.data
    cfg['dp']['max_grad_norm'] = args.max_grad_norm
    cfg['dp']['delta'] = args.delta
    if args.lambda_adapt is not None:
        cfg['dp']['lambda_adapt'] = args.lambda_adapt
    return cfg


def clear_previous(run_dir):
    """Remove the last demo run's progress files, so a viewer never shows them as the new run."""
    for name in ('history.json', 'summary.json', 'run.log'):
        path = os.path.join(run_dir, name)
        if os.path.exists(path):
            os.remove(path)


def secure_allowed(cfg):
    """Secure aggregation hides each bank's update, so it only works with plain size-weighted averaging."""
    return cfg['fl'].get('weighting', 'size') == 'size' and float(cfg['dp'].get('eps_uncertainty', 0.0)) == 0.0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', choices=ARMS, default='baseline_dp_fedavg')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--data', default='data/final/full')
    ap.add_argument('--max-grad-norm', type=float, default=1.0)
    ap.add_argument('--delta', type=float, default=1e-7, help='as in the final comparison')
    ap.add_argument('--lambda-adapt', type=float, default=None)
    ap.add_argument('--secure', action='store_true', help='pairwise-masked secure aggregation')
    ap.add_argument('--results', default=os.path.join(ROOT, 'results', 'final', 'live_demo'))
    ap.add_argument('--actors', type=int, default=3)
    args = ap.parse_args()

    if not 1 <= args.rounds <= 20:
        raise SystemExit('--rounds must be between 1 and 20')
    cfg = build_cfg(args)
    if args.secure and not secure_allowed(cfg):
        raise SystemExit(f'secure aggregation needs size-weighted averaging; {args.arm} weights banks by uncertainty')
    run_dir = os.path.join(args.results, cfg['name'], f'seed_{args.seed}')
    os.makedirs(run_dir, exist_ok=True)
    clear_previous(run_dir)
    log = Logger(os.path.join(run_dir, 'run.log'))
    log(f"live demo {cfg['name']} seed {args.seed} -> {run_dir} (hold-out never loaded)")
    logging.getLogger('flwr').setLevel(logging.WARNING)
    from src.federated.flower_engine import run_flower
    s = run_flower(cfg, args.seed, args.results, actors=args.actors, threads=1, log=log, federated_eval=False,
                   secure_agg=args.secure, audit=False, score_holdout=False)
    log(f"[{cfg['name']} seed {args.seed}] done: validation AUC-PR {s['final_validation_auc_pr']:.4f}")


if __name__ == '__main__':
    main()
