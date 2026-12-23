# -*- coding: utf-8 -*-
"""Resumable experiment queue: one Flower process per (arm, seed).

    python experiments/run_queue.py --plan dataset          # 1. pick the feature representation
    python experiments/run_queue.py --plan clip             # 1b. pick the clipping bound C for DP-FedAvg
    python experiments/run_queue.py --plan main             # 2. four pre-specified arms + corrective C2 (6 seeds) + references
    python experiments/run_queue.py --plan lambda           # 3. Component 1 dose-response (validation selects lambda*)
    python experiments/run_queue.py --plan d2               # 4. corrective full system D2 = lambda* + benign-class weighting
    python experiments/run_queue.py --plan sweeps           # 5. privacy budget and heterogeneity sweeps
    python experiments/run_queue.py --plan robustness       # 6. malicious bank x aggregation rule
    python experiments/run_queue.py --plan models           # 7. LR / ResNet under federated DP
    python experiments/run_queue.py --plan equivalence      # in-process reference engine for the Flower check
    python experiments/run_queue.py --plan main --dry-run   # list jobs only

Every job is skipped when its summary.json exists, so a plan can be re-run after an
interruption. Each job runs in a fresh Python process (Ray starts and stops cleanly),
logs to <run_dir>/stdout.log, gets one retry on failure, and is killed with its process
tree on timeout. Plans are fixed here, before their results exist.

PRE-DECLARED SELECTION RULES
* Representation: the highest mean final-round pooled-validation AP of DP-FedAvg (arm A)
  over seeds 0 and 1; candidates within 0.005 of the best go to the smallest dimension.
* Clipping bound C: the same rule for arm A over C in {0.1, 0.3, 1.0} on that representation
  (ties within 0.005 go to the larger C, the midpoint default). Every later arm uses C*.
* lambda*: the highest mean final-round pooled-validation AP among lambda in
  {0.25, 0.5, 0.75, 1.0} with size weighting (lambda = 0.5 is arm B), every candidate on
  seeds 0-2 so that all lambdas are compared on the same seeds.

PRE-DECLARED CONFIRMATORY TESTS (fixed before any hold-out evaluation was run)
* Primary (the proposal's hypothesis): D (full system, as proposed) vs A (DP-FedAvg), hold-out AP.
* Secondary (RQ3): B (adaptive clipping alone) vs A, hold-out AP.
  Both are exact two-sided paired sign-flip tests over the 6 matched seeds, Holm-adjusted over
  this family of two. Every other comparison (C, C2, D2, references, other metrics) is
  exploratory and reported with unadjusted p-values.
* EMA beta (noise removal): the highest mean final-round validation AP of the EMA model.
The chronological hold-out plays no part in any selection.
"""
import argparse
import json
import os
import subprocess
import sys
import time

from _common import ROOT, RESULTS_ROOT, Logger, load_json

FED = os.path.join(RESULTS_ROOT, 'federated')
CFG = os.path.join('experiments', 'configs')
SELECTED = os.path.join(RESULTS_ROOT, 'selected.json')
MAIN_SEEDS = [0, 1, 2, 3, 4, 5]
SWEEP_SEEDS = [0, 1, 2]
REPRESENTATIONS = {'pca72': 'data/final/pca72', 'pca128': 'data/final/pca128', 'full': 'data/final/full'}
# Final comparison protocol (recorded in results/final/protocol_delta1e-7/PROTOCOL.md before any run).
PROTOCOL_ROOT = os.path.join(RESULTS_ROOT, 'protocol_delta1e-7')
FINAL_ARMS = ('baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system')
FINAL_OVER = dict(data='data/final/full', max_grad_norm=1.0, delta=1e-7, no_fed_eval=True)
# Pivot study (results/final/protocol_pivot/PROTOCOL.md, recorded before any run): same data, banks,
# folds, delta and rounds as the final comparison; varies C, lambda and epsilon. (C, lambda, epsilon):
PIVOT_ROOT = os.path.join(RESULTS_ROOT, 'protocol_pivot')
PIVOT_REFERENCE_SEED = 99           # defines the borderline set; never one of the compared runs
PIVOT_SCREEN_SEEDS = (0, 1, 2)
PIVOT_CONFIRM_SEEDS = tuple(range(3, 13))
PIVOT_SCREEN_GRID = ((1.0, 1.0, 3.0),
                     (0.3, 0.0, 3.0), (0.3, 0.5, 3.0), (0.3, 1.0, 3.0),
                     (0.1, 0.0, 3.0), (0.1, 1.0, 3.0),
                     (1.0, 0.0, 1.0), (1.0, 1.0, 1.0), (0.3, 0.0, 1.0), (0.3, 1.0, 1.0))


def selected():
    if not os.path.exists(SELECTED):
        raise SystemExit(f'{SELECTED} missing - run `python experiments/select_config.py dataset` after --plan dataset')
    return load_json(SELECTED)


def job(name, config, seed, results=FED, **over):
    return dict(name=name, config=os.path.join(CFG, f'{config}.yaml'), seed=seed, results=results, over=over)


def pivot_name(C, lam, eps):
    """A run of the pivot study: clipping bound C, adaptive-clipping strength lambda, training epsilon."""
    return f"{'A' if lam == 0 else 'B'}_C{C:g}_lam{lam:g}_eps{eps:g}"


def pivot_job(C, lam, eps, seed, out):
    config = 'baseline_dp_fedavg' if lam == 0 else 'component1_only'
    over = dict(FINAL_OVER, max_grad_norm=C, epsilon=eps)
    if lam:
        over['lambda_adapt'] = lam
    return job(pivot_name(C, lam, eps), config, seed, out, **over)


def plan_jobs(plan):
    if plan == 'pivot_screen':
        # Recorded in results/final/protocol_pivot/PROTOCOL.md before any of these runs.
        out = os.path.join(PIVOT_ROOT, 'screening')
        jobs = [pivot_job(1.0, 0, 3.0, PIVOT_REFERENCE_SEED, os.path.join(PIVOT_ROOT, 'reference'))]
        jobs += [pivot_job(C, lam, e, s, out) for s in PIVOT_SCREEN_SEEDS for (C, lam, e) in PIVOT_SCREEN_GRID]
        return jobs
    if plan == 'pivot_confirm':
        sel = load_json(os.path.join(PIVOT_ROOT, 'selection.json'))
        out = os.path.join(PIVOT_ROOT, 'confirmation')
        return [pivot_job(*cfg, s, out) for s in PIVOT_CONFIRM_SEEDS
                for cfg in (sel['baseline'], sel['method'])]
    if plan == 'final4':
        # 4 arms x seeds 0-2, 20 rounds, 480 features, C = 1, delta = 1e-7, no federated monitoring
        out = os.path.join(PROTOCOL_ROOT, 'federated')
        return [job(a, a, s, out, **FINAL_OVER) for s in (0, 1, 2) for a in FINAL_ARMS]
    if plan == 'engine_check':
        # 3-round Flower vs in-process check of the full system (exercises the Laplace release and weights).
        # Separate folder and names so neither the queue nor the evaluation can mistake it for a real run.
        out = os.path.join(PROTOCOL_ROOT, 'engine_check')
        return [job('check_flower_full_system', 'full_system', 0, out, rounds=3, **FINAL_OVER),
                job('check_inprocess_full_system', 'full_system', 0, out, rounds=3, engine='inprocess', **FINAL_OVER)]
    if plan == 'dataset':
        out = os.path.join(FED, 'dataset_selection')
        return [job(f'baseline_{r}', 'baseline_dp_fedavg', s, out, data=d)
                for s in (0, 1) for r, d in REPRESENTATIONS.items()]
    sel = selected()
    data = sel['data_dir']
    if plan == 'clip':
        out = os.path.join(FED, 'clip_selection')
        return [job(f'baseline_C{c:g}', 'baseline_dp_fedavg', s, out, data=data, max_grad_norm=c)
                for s in (0, 1) for c in (0.1, 0.3)]
    if 'max_grad_norm' not in sel:
        raise SystemExit('C* not selected yet - run `python experiments/select_config.py clip`')
    C = sel['max_grad_norm']
    jobs = plan_jobs_selected(plan, sel, data)
    for j in jobs:
        j['over'].setdefault('max_grad_norm', C)
    return jobs


def plan_jobs_selected(plan, sel, data):
    if plan == 'main':
        arms = ['baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system', 'component2_benign']
        jobs = [job(a, a, s, data=data) for s in MAIN_SEEDS for a in arms]
        jobs += [job(r, r, s, data=data) for s in SWEEP_SEEDS for r in ('fedavg_nonprivate', 'fedprox_dp')]
        return jobs
    if plan == 'lambda':
        return [job(f'lambda_{lam:g}', 'component1_only', s, data=data, lambda_adapt=lam)
                for s in SWEEP_SEEDS for lam in (0.25, 0.75, 1.0)]
    if plan == 'd2':
        if 'lambda_star' not in sel:
            raise SystemExit('lambda* not selected yet - run `python experiments/select_config.py lambda`')
        return [job('full_system_benign', 'full_system_benign', s, data=data, lambda_adapt=sel['lambda_star'])
                for s in MAIN_SEEDS]
    if plan == 'sweeps':
        best = sel.get('best_system', 'full_system_benign')
        # D2 runs at the validation-selected lambda*; the pre-specified arms keep their own lambda.
        lam = {'lambda_adapt': sel['lambda_star']} if best == 'full_system_benign' and 'lambda_star' in sel else {}
        jobs = []
        for s in (0, 1):
            for e in (1.0, 8.0):
                jobs.append(job(f'baseline_dp_fedavg_eps{e:g}', 'baseline_dp_fedavg', s, data=data, epsilon=e))
                jobs.append(job(f'{best}_eps{e:g}', best, s, data=data, epsilon=e, **lam))
            for a in (0.1, 5.0):
                d = f'{data}_alpha{a:g}'
                jobs.append(job(f'baseline_dp_fedavg_alpha{a:g}', 'baseline_dp_fedavg', s, data=d))
                jobs.append(job(f'{best}_alpha{a:g}', best, s, data=d, **lam))
        return jobs
    if plan == 'robustness':
        out = os.path.join(FED, 'robustness')
        jobs = []
        for attack in ('clean', 'label_flip', 'model_replacement'):
            for rule in ('size', 'uncertainty', 'uncertainty_clipped', 'trimmed_mean', 'median'):
                over = dict(data=data, rounds=10, weighting=rule,
                            eps_uncertainty=0.05 if rule.startswith('uncertainty') else 0.0)
                if attack != 'clean':
                    over['attack'] = attack
                jobs.append(job(f'{attack}__{rule}', 'component1_only', 0, out, **over))
        return jobs
    if plan == 'models':
        # Logistic regression as a second federated detector. TabularResNet is compared centrally
        # (a DP-SGD ResNet step costs ~0.45 s on this CPU, about 12x FraudMLP).
        return [job('model_lr', 'baseline_dp_fedavg', s, data=data, model='lr') for s in SWEEP_SEEDS]
    if plan == 'equivalence':
        out = os.path.join(FED, 'equivalence')
        return [job('baseline_dp_fedavg_inprocess', 'baseline_dp_fedavg', 0, out, data=data, engine='inprocess'),
                job('component2_only_inprocess', 'component2_only', 0, out, data=data, engine='inprocess')]
    raise SystemExit(f'unknown plan {plan!r}')


FLAGS = {'delta': '--delta', 'data': '--data', 'epsilon': '--epsilon', 'lambda_adapt': '--lambda-adapt', 'weighting': '--weighting',
         'uncertainty_stat': '--uncertainty-stat', 'eps_uncertainty': '--eps-uncertainty', 'model': '--model',
         'rounds': '--rounds', 'attack': '--attack', 'engine': '--engine', 'max_grad_norm': '--max-grad-norm'}


def command(j, actors, threads):
    cmd = [sys.executable, '-u', os.path.join('experiments', 'run_flower.py'), '--config', j['config'],
           '--seed', str(j['seed']), '--name', j['name'], '--results', j['results'],
           '--actors', str(actors), '--threads', str(threads)]
    for k, v in j['over'].items():
        if k == 'no_fed_eval':
            cmd += ['--no-federated-eval'] if v else []
        else:
            cmd += [FLAGS[k], str(v)]
    return cmd


def run_dir(j):
    return os.path.join(j['results'], j['name'], f"seed_{j['seed']}")


def kill_tree(pid):
    subprocess.run(['taskkill', '/F', '/T', '/PID', str(pid)], capture_output=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--plan', required=True)
    ap.add_argument('--actors', type=int, default=3)
    ap.add_argument('--threads', type=int, default=1)
    ap.add_argument('--timeout', type=int, default=5400, help='seconds per job')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--only', default=None, help='substring filter on job names')
    ap.add_argument('--shard', default=None, help='k/n: run every n-th job starting at k (parallel runners)')
    args = ap.parse_args()
    jobs = plan_jobs(args.plan)
    from keep_awake import keep_awake
    keep_awake()                       # no idle sleep while this runner lives
    if args.only:
        jobs = [j for j in jobs if args.only in j['name']]
    tag = args.plan
    if args.shard:
        k, n = (int(x) for x in args.shard.split('/'))
        jobs = jobs[k::n]
        tag += f'_shard{k}of{n}'
    log = Logger(os.path.join(RESULTS_ROOT, 'logs', f'queue_{tag}.log'))
    todo = [j for j in jobs if not os.path.exists(os.path.join(run_dir(j), 'summary.json'))]
    log(f"plan {args.plan}: {len(jobs)} jobs, {len(todo)} to run")
    if args.dry_run:
        for j in jobs:
            print(('  done  ' if j not in todo else '  todo  ') + ' '.join(command(j, args.actors, args.threads)[3:]))
        return
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1',
               MKL_NUM_THREADS='1', RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO='0', RAY_DEDUP_LOGS='1')
    failures = []
    for i, j in enumerate(todo, 1):
        rd = run_dir(j)
        os.makedirs(rd, exist_ok=True)
        ok = False
        for attempt in (1, 2, 3):
            t0 = time.time()
            log(f"[{i}/{len(todo)}] {j['name']} seed {j['seed']} (attempt {attempt})")
            with open(os.path.join(rd, 'stdout.log'), 'a', encoding='utf-8') as out:
                p = subprocess.Popen(command(j, args.actors, args.threads), cwd=ROOT, env=env,
                                     stdout=out, stderr=subprocess.STDOUT)
                try:
                    code = p.wait(timeout=args.timeout)
                except subprocess.TimeoutExpired:
                    kill_tree(p.pid)
                    code = 'timeout'
            ok = code == 0 and os.path.exists(os.path.join(rd, 'summary.json'))
            if ok:
                s = load_json(os.path.join(rd, 'summary.json'))
                log(f"    ok in {(time.time() - t0) / 60:.1f} min: hold-out AP {s['auc_pr']:.4f}, "
                    f"final val AP {s['final_validation_auc_pr']:.4f}, eps {s['epsilon_max']:.3f}")
                break
            kill_tree(p.pid)
            log(f"    FAILED ({code}) after {(time.time() - t0) / 60:.1f} min - see {rd}/stdout.log")
            time.sleep(5)
        if not ok:
            failures.append(f"{j['name']}/seed_{j['seed']}")
    log(f"plan {args.plan} finished; failures: {failures or 'none'}")
    if failures:
        sys.exit(1)


if __name__ == '__main__':
    main()
