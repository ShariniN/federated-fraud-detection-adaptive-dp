"""Shared bits for the experiment CLIs: path setup, logging, result aggregation."""

import os
import sys
import glob
import json
import time
import datetime

for _stream in (sys.stdout, sys.stderr):        # Windows consoles default to cp1252 (no ε, λ, ±)
    try:
        _stream.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
import yaml

# All experiment outputs live under this root ('results' by default). Override for smoke tests:
#   FYP_RESULTS_ROOT=<dir>
RESULTS_ROOT = os.environ.get('FYP_RESULTS_ROOT', os.path.join('results', 'final'))

# Every script reads the representation and clipping bound chosen on validation data
# (experiments/select_config.py -> results/final/selected.json). src.utils picks the data
# directory up from FYP_DATA_DIR, so set it before src is imported anywhere.
_SELECTED_PATH = os.path.join(RESULTS_ROOT, 'selected.json')


def selected(key=None, default=None):
    if not os.path.exists(_SELECTED_PATH):
        return default if key else {}
    with open(_SELECTED_PATH) as f:
        sel = json.load(f)
    return sel.get(key, default) if key else sel


if 'FYP_DATA_DIR' not in os.environ and selected('data_dir'):
    os.environ['FYP_DATA_DIR'] = selected('data_dir')

from src.utils import save_json, load_json  # noqa: E402


TRAINING_CODE = ('src/**/*.py', 'experiments/_common.py', 'experiments/run_flower.py', 'experiments/run_queue.py',
                 'experiments/configs/*.yaml')


def code_fingerprint():
    """SHA-256 over every file that can change what a training run does (sorted paths + bytes)."""
    import hashlib
    h = hashlib.sha256()
    files = sorted({os.path.relpath(f, ROOT).replace('\\', '/') for pat in TRAINING_CODE
                    for f in glob.glob(os.path.join(ROOT, pat), recursive=True)})
    for rel in files:
        h.update(rel.encode())
        with open(os.path.join(ROOT, rel), 'rb') as fh:
            h.update(fh.read().replace(b'\r\n', b'\n'))
    return h.hexdigest(), len(files)


def folds_fingerprint(data_dir):
    """SHA-256 over every bank's fold index files: identical banks and folds give identical hashes."""
    import hashlib
    h = hashlib.sha256()
    for k in range(5):
        for fold in ('train', 'validation', 'calibration', 'test'):
            path = os.path.join(data_dir, 'banks', f'bank_{k}', f'{fold}_idx.npy')
            if os.path.exists(path):
                h.update(np.load(path).tobytes())
    return h.hexdigest()


class Logger:
    """print() that also appends to a log file (experiment runs are long and often backgrounded)."""

    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path

    def __call__(self, msg=''):
        stamp = datetime.datetime.now().strftime('%H:%M:%S')
        line = f'[{stamp}] {msg}'
        print(line, flush=True)
        with open(self.path, 'a', encoding='utf-8') as f:
            f.write(line + '\n')


def load_yaml(path):
    with open(path) as f:
        return yaml.safe_load(f)


def mean_sd(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if len(v) == 0:
        return None, None
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def collect_summaries(results_dir, name):
    """All seed summaries for one federated run name."""
    out = []
    for p in sorted(glob.glob(os.path.join(results_dir, name, 'seed_*', 'summary.json'))):
        out.append(load_json(p))
    return out


def collect_histories(results_dir, name):
    out = []
    for p in sorted(glob.glob(os.path.join(results_dir, name, 'seed_*', 'history.json'))):
        out.append(load_json(p))
    return out


def already_done(results_dir, name, seed):
    return os.path.exists(os.path.join(results_dir, name, f'seed_{seed}', 'summary.json'))


def write_markdown_table(rows, headers, path=None):
    """rows: list of lists; returns the markdown text (and writes it if path given)."""
    lines = ['| ' + ' | '.join(headers) + ' |', '|' + '|'.join(['---'] * len(headers)) + '|']
    for r in rows:
        lines.append('| ' + ' | '.join('' if v is None else (f'{v:.4f}' if isinstance(v, float) else str(v)) for v in r) + ' |')
    txt = '\n'.join(lines)
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(txt + '\n')
    return txt
