# -*- coding: utf-8 -*-
"""Run the complete final phase, in order, resumably.

    python experiments/run_all.py                 # everything (skips whatever already exists)
    python experiments/run_all.py --dry-run       # print the stages and what is already done

Two streams run side by side once the feature representation has been chosen:

  federated (Flower) stream                       centralised stream
  -------------------------                       ------------------
  data: stage-1 preprocessing, 3 representations  central studies on the development window
  validate pipeline, exploratory analysis         (models, imbalance, outliers, noise)
  representation selection  -> select dataset     centralised and local-only baselines
  heterogeneity datasets (alpha 0.1 / 5)          (after the clipping bound is selected)
  clipping-bound selection   -> select clip
  main arms (6 seeds) + references
  lambda dose-response       -> select lambda
  corrected full system D2   -> select system
  Flower / in-process equivalence check
  hold-out evaluation (+ EMA), conformal review tier
  privacy and heterogeneity sweeps, malicious banks, model comparison
  membership-inference and gradient-inversion attacks
  final report (results/final/RESULTS.md)

Every stage is skipped when its outputs exist; queue plans skip finished seeds. Selection
steps only read validation metrics. Expect roughly a day of CPU time on a 4-core laptop.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time

from _common import ROOT, RESULTS_ROOT, Logger

PY = sys.executable
LOG = Logger(os.path.join(RESULTS_ROOT, 'logs', 'run_all.log'))
ENV = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
DATA = os.path.join('data', 'final')


def done(*paths):
    return all(os.path.exists(os.path.join(ROOT, p)) for p in paths)


def sel():
    path = os.path.join(ROOT, RESULTS_ROOT, 'selected.json')
    return json.load(open(path)) if os.path.exists(path) else {}


def sh(args, name, dry=False):
    LOG(f'>> {name}: {" ".join(args)}')
    if dry:
        return 0
    with open(os.path.join(ROOT, RESULTS_ROOT, 'logs', f'{name}.log'), 'a', encoding='utf-8') as out:
        code = subprocess.call([PY, '-u'] + args, cwd=ROOT, env=ENV, stdout=out, stderr=subprocess.STDOUT)
    LOG(f'<< {name}: exit {code}')
    return code


def federated_stream(a, ready):
    q = lambda plan: sh(['experiments/run_queue.py', '--plan', plan, '--actors', str(a.actors)], f'queue_{plan}_run', a.dry_run)
    if not done(f'{DATA}/_prepca/prepca.json'):
        sh(['src/preprocessing/pipeline.py', '--stage', 'prepca'], 'pipeline_prepca', a.dry_run)
    for k, out in (('72', 'pca72'), ('128', 'pca128'), ('none', 'full')):
        if not done(f'{DATA}/{out}/meta.json'):
            sh(['src/preprocessing/pipeline.py', '--stage', 'represent', '--components', k, '--out', f'{DATA}/{out}'],
               f'pipeline_{out}', a.dry_run)
    if not done(f'{RESULTS_ROOT}/eda/eda_summary.json'):
        sh(['experiments/eda.py'], 'eda', a.dry_run)
    q('dataset')
    if 'data_dir' not in sel():
        sh(['experiments/select_config.py', 'dataset'], 'select_dataset', a.dry_run)
    sh(['experiments/validate_pipeline.py'], 'validate_pipeline', a.dry_run)
    ready['dataset'].set()
    s = sel()
    if s.get('data_dir'):
        rep = os.path.basename(s['data_dir'])
        k = {'pca72': '72', 'pca128': '128', 'full': 'none'}[rep]
        for alpha in ('0.1', '5'):
            if not done(f"{s['data_dir']}_alpha{alpha}/meta.json"):
                sh(['src/preprocessing/pipeline.py', '--stage', 'represent', '--components', k, '--alpha', alpha,
                    '--out', f"{s['data_dir']}_alpha{alpha}"], f'pipeline_alpha{alpha}', a.dry_run)
    q('clip')
    if 'max_grad_norm' not in sel():
        sh(['experiments/select_config.py', 'clip'], 'select_clip', a.dry_run)
    ready['clip'].set()
    q('equivalence')                     # early check that Flower and the in-process engine agree
    q('main')
    q('lambda')
    if 'lambda_star' not in sel():
        sh(['experiments/select_config.py', 'lambda'], 'select_lambda', a.dry_run)
    q('d2')
    if 'best_system' not in sel():
        sh(['experiments/select_config.py', 'system'], 'select_system', a.dry_run)
    sh(['experiments/evaluate_federated.py'], 'evaluate', a.dry_run)
    sh(['experiments/evaluate_federated.py', '--ema'], 'evaluate_ema', a.dry_run)
    sh(['experiments/run_conformal.py'], 'conformal', a.dry_run)
    sh(['experiments/final_report.py'], 'report', a.dry_run)
    q('sweeps')
    q('robustness')
    q('models')
    ready['federated_models'].set()
    if not done(f'{RESULTS_ROOT}/attacks/mia_federated.json'):
        sh(['experiments/run_attacks.py'], 'attacks', a.dry_run)
    sh(['experiments/final_report.py'], 'report', a.dry_run)


def central_stream(a, ready):
    ready['dataset'].wait()
    sh(['experiments/central_study.py', 'run', '--study', 'noise', 'imbalance', 'models', 'outliers'], 'central_study', a.dry_run)
    ready['clip'].wait()
    if not done(f'{RESULTS_ROOT}/baselines/table_centralised.md'):
        sh(['experiments/run_baselines.py', '--seeds', '0', '1', '2', '--epochs', '15'], 'baselines', a.dry_run)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--actors', type=int, default=2, help='concurrent Flower client actors per simulation')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--no-central', action='store_true')
    a = ap.parse_args()
    from keep_awake import keep_awake
    keep_awake()
    ready = {k: threading.Event() for k in ('dataset', 'clip', 'federated_models')}
    t0 = time.time()
    LOG('run_all started')
    threads = [threading.Thread(target=federated_stream, args=(a, ready), name='federated')]
    if not a.no_central:
        threads.append(threading.Thread(target=central_stream, args=(a, ready), name='central'))
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    LOG(f'run_all finished in {(time.time() - t0) / 3600:.1f} h')


if __name__ == '__main__':
    main()
