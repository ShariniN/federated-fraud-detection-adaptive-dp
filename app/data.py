"""Read-only access to the experiment artefacts in results/final (cached, refreshed when files change)."""
import glob
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
RES = os.path.join(ROOT, 'results', 'final')
# Federated pages show the final four-arm comparison (results/final/protocol_delta1e-7) once it exists;
# the earlier selection-stage runs stay under results/final/federated (see its ERRATUM.md).
PROTO = os.path.join(RES, 'protocol_delta1e-7')
FED_ROOT = PROTO if os.path.isdir(os.path.join(PROTO, 'federated')) else RES
FED = os.path.join(FED_ROOT, 'federated')

MAIN_ARMS = ['baseline_dp_fedavg', 'component1_only', 'component2_only', 'full_system', 'component2_benign',
             'full_system_benign']
REF_ARMS = ['fedavg_nonprivate', 'fedprox_dp']


def p(*parts):
    return os.path.join(RES, *parts)


@st.cache_data(show_spinner=False)
def _json(path, mtime):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def J(*parts):
    path = parts[0] if (len(parts) == 1 and os.path.isabs(parts[0])) else p(*parts)
    return _json(path, os.path.getmtime(path)) if os.path.exists(path) else None


@st.cache_data(show_spinner=False)
def _csv(path, mtime):
    return pd.read_csv(path)


def CSV(*parts):
    path = p(*parts)
    return _csv(path, os.path.getmtime(path)) if os.path.exists(path) else None


def text(*parts):
    path = p(*parts)
    return open(path, encoding='utf-8').read() if os.path.exists(path) else None


def selected():
    return J('selected.json') or {}


def run_dirs(name, base=FED):
    return sorted(d for d in glob.glob(os.path.join(base, name, 'seed_*')) if os.path.exists(os.path.join(d, 'summary.json')))


def summaries(name, base=FED):
    return [J(os.path.join(d, 'summary.json')) for d in run_dirs(name, base)]


def history(run_dir):
    h = J(os.path.join(run_dir, 'history.json'))
    return h['history'] if h else []


def convergence_frame(names, base=FED, key='auc_pr'):
    rows = []
    for name in names:
        for d in run_dirs(name, base):
            seed = int(os.path.basename(d).split('_')[1])
            for h in history(d):
                rows.append({'arm': name, 'seed': seed, 'round': h['round'], 'value': h['global'][key]})
    return pd.DataFrame(rows)


def weights_frame(name, base=FED):
    rows = []
    for d in run_dirs(name, base):
        seed = int(os.path.basename(d).split('_')[1])
        for h in history(d)[1:]:
            for i, c in enumerate(h.get('clients', [])):
                rows.append({'seed': seed, 'round': h['round'], 'bank': c['client'],
                             'weight': (h['weights'] or h['size_weights'])[i], 'size_weight': h['size_weights'][i],
                             'uncertainty': c.get('uncertainty'), 'epsilon': c.get('epsilon')})
    return pd.DataFrame(rows)


def diagnostics_frame(name, base=FED):
    """Bank-side research logs (never transmitted): clipping and gradient-signal diagnostics."""
    rows = []
    for d in run_dirs(name, base):
        seed = int(os.path.basename(d).split('_')[1])
        for f in glob.glob(os.path.join(d, 'bank_diagnostics', 'bank_*.jsonl')):
            with open(f, encoding='utf-8') as fh:
                for line in fh:
                    r = json.loads(line)
                    r['seed'] = seed
                    rows.append(r)
    return pd.DataFrame(rows)


def bank_meta():
    sel = selected()
    data_dir = os.path.join(ROOT, sel.get('data_dir', 'data/final/pca72'))
    path = os.path.join(data_dir, 'meta.json')
    return J(path) if os.path.exists(path) else None


def mean_sd(values):
    v = np.asarray([x for x in values if x is not None], dtype=float)
    if not len(v):
        return None, None
    return float(v.mean()), (float(v.std(ddof=1)) if len(v) > 1 else 0.0)


def fmt(m, sd=None, d=4):
    if m is None:
        return '-'
    return f'{m:.{d}f}' if sd is None else f'{m:.{d}f} ± {sd:.{d}f}'
