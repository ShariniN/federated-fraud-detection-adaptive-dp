"""Federated fraud desk: results and live demonstrations for the final-year project.

    streamlit run app/dashboard.py

Reads the artefacts in results/final (it never retrains anything, except the optional
short Flower run on the "Live demo" page, which writes to results/final/live_demo through
experiments/live_demo.py and never loads the frozen hold-out).
"""
import os
import subprocess
import sys
import time

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(__file__))
from data import (ROOT, RES, FED, FED_ROOT, MAIN_ARMS, REF_ARMS, J, CSV, text, p, selected, run_dirs, summaries, history,  # noqa: E402
                  convergence_frame, weights_frame, diagnostics_frame, bank_meta, mean_sd, fmt)
import charts as C  # noqa: E402

st.set_page_config(page_title='Federated fraud desk', layout='wide', initial_sidebar_state='expanded')
with open(os.path.join(os.path.dirname(__file__), 'theme.css'), encoding='utf-8') as _f:
    st.markdown(f'<style>{_f.read()}</style>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- small helpers

def header(question, answer=None):
    st.title(question)
    if answer:
        st.markdown(f'<p class="answer">{answer}</p>', unsafe_allow_html=True)


def statline(items):
    html = ''.join(f'<div class="stat"><div class="v">{v}</div><div class="l">{label}</div></div>' for v, label in items)
    st.markdown(f'<div class="statline">{html}</div>', unsafe_allow_html=True)


def note(md):
    st.markdown(f'<p class="note">{md}</p>', unsafe_allow_html=True)


def pending(what, command):
    st.info(f'{what} has not been produced yet. Run `{command}` from the project folder, then reload this page.')


def chart(c):
    if c is not None:
        st.altair_chart(c, width='stretch', theme=None)


def figure(rel, caption=None):
    path = p(rel)
    if os.path.exists(path):
        st.image(path, caption=caption, width='stretch')


def eval_summary(ema=False):
    return J(os.path.join(FED_ROOT, 'evaluation', 'evaluation_summary_ema.json' if ema else 'evaluation_summary.json'))


def best_arm(ev):
    """The proposed-system arm with the best hold-out AP among those evaluated (for headline display)."""
    cands = [a for a in ('full_system_benign', 'full_system', 'component1_only', 'component2_benign', 'component2_only')
             if ev and a in ev['arms']]
    return max(cands, key=lambda a: ev['arms'][a]['average_precision']['mean']) if cands else None


BANK_COLOR = {i: C.SERIES[i] for i in range(5)}


# --------------------------------------------------------------------------- pages

def overview():
    sel, ev = selected(), eval_summary()
    header('Can five banks catch more fraud together without exposing their customers?')
    A = ev['arms'].get('baseline_dp_fedavg') if ev else None
    best = best_arm(ev)
    if A:
        B = ev['arms'][best]

        def verdict(arm):
            m = ev['paired_vs_reference'].get(arm, {}).get('average_precision')
            if not m:
                return 'not evaluated yet'
            p = m.get('holm_p', m['sign_flip_p'])
            word = 'a reliable improvement' if (p <= 0.05 and m['mean_difference'] > 0) else (
                'a reliable loss' if (p <= 0.05 and m['mean_difference'] < 0) else 'no reliable difference')
            return f"{m['mean_difference']:+.4f} AP over {len(m['differences'])} matched seeds, {word} (Holm p = {p:.3f})"

        st.markdown(
            f'<p class="answer">Five simulated banks trained one fraud model through the Flower framework. Each bank\'s '
            f'training transactions are protected by differential privacy (ε ≤ 3 at δ = 10⁻⁷ per transaction), and the federated '
            f'protocol exchanges only model updates, accounting metadata and, for two arms, one noised statistic. '
            f'On the most recent 10% of transactions, standard private federated averaging reaches average precision '
            f'{A["average_precision"]["mean"]:.3f}. Pre-declared tests against it: the full system as proposed, '
            f'{verdict("full_system")}; adaptive clipping alone, {verdict("component1_only")}. The best variant overall is '
            f'{C.ARM_SHORT[best].split("  ")[-1]} at {B["average_precision"]["mean"]:.3f}.</p>', unsafe_allow_html=True)
        statline([(f'{A["average_precision"]["mean"]:.3f}', 'hold-out average precision, DP-FedAvg'),
                  (f'{B["average_precision"]["mean"]:.3f}', f'hold-out average precision, {C.ARM_SHORT[best].split("  ")[0]}'),
                  (f'{B["frauds_at_budget"]["mean"]:.0f} of {ev["holdout_frauds"]:,}', f'frauds caught when analysts review 2% of transactions'),
                  (f'{100 * B["fraud_dollar_share_at_budget"]["mean"]:.0f}%', 'of fraud dollars inside those alerts')])
    else:
        st.markdown('<p class="answer">Five simulated banks train one fraud model through the Flower framework with '
                    'differential privacy. The federated results appear here once the experiment queue has finished.</p>',
                    unsafe_allow_html=True)

    st.subheader('Privacy ledger: what each bank spent')
    privacy_ledger()

    st.subheader('How the framework works')
    st.graphviz_chart('''
digraph G {
  rankdir=LR; bgcolor="transparent"; node [shape=box, style="rounded,filled", fillcolor="#fcfcfb", color="#c3c2b7", fontname="Segoe UI", fontsize=11, fontcolor="#1b2433"];
  edge [color="#8a919c", fontname="Segoe UI", fontsize=10, fontcolor="#5a6372"];
  subgraph cluster_bank { label="each bank (Flower ClientApp)"; fontname="Segoe UI"; fontcolor="#5a6372"; color="#cfe0d9"; style="rounded";
    data [label="local transactions\\ntrain / validation / calibration / test"];
    dpsgd [label="DP-SGD with adaptive clipping\\nhard (uncertain) rows keep full gradient,\\neasy rows are clipped tighter\\n(Component 1)"];
    unc [label="noised uncertainty statistic\\nLaplace, ε_u per round\\n(Component 2 input)"];
    acct [label="RDP accountant\\nε composes over rounds"];
    data -> dpsgd; dpsgd -> acct; dpsgd -> unc; }
  server [label="Flower ServerApp\\nuncertainty-weighted aggregation\\n(Component 2) + EMA denoising", fillcolor="#eef5f2", color="#2f6f5e"];
  conf [label="conformal review tier\\napprove / block / human review"];
  dpsgd -> server [label="clipped, noised update"]; unc -> server [label="noised statistic"];
  server -> dpsgd [label="global model"]; server -> conf;
}''')
    with st.expander('What was built and where to find it'):
        st.markdown('''
- **Flower federation** (`src/federated/flower_engine.py`, `flower_app/`): one SuperNode per bank, a FedAvg-derived
  strategy with the project's aggregation rules, the bank's privacy accountant kept in Flower's per-node state.
- **Differential privacy** (`src/dp/`): Opacus RDP accounting, budget-first noise calibration per bank, uncertainty-adaptive clipping.
- **Uncertainty** (`src/conformal/`): LAC non-conformity scores, class-conditional (Mondrian) conformal calibration, review tier.
- **Experiments** (`experiments/`): exploratory analysis, centralised studies, federated queue, attacks, evaluation.
- **Results** (`results/final/`): every number on these pages.''')


def privacy_ledger():
    arm = 'full_system_benign' if run_dirs('full_system_benign') else 'baseline_dp_fedavg'
    dirs = run_dirs(arm)
    meta = bank_meta()
    if not dirs or not meta:
        pending('The privacy ledger', 'python experiments/run_queue.py --plan main')
        return
    pr = J(os.path.join(dirs[0], 'privacy.json'))
    budget = 3.0
    rows = []
    biggest = max(b['train']['rows'] for b in meta['banks'])
    for c, b in zip(pr['per_client'], meta['banks']):
        eps = c['epsilon'] or 0.0
        rate = b['train']['frauds'] / b['train']['rows']
        rows.append(
            f"<tr><td><span class='bank-dot' style='background:{BANK_COLOR[c['client']]}'></span>Bank {c['client']}</td>"
            f"<td class='num'>{b['train']['rows']:,}</td>"
            f"<td><div class='sizebar' style='width:{100 * b['train']['rows'] / biggest:.1f}%'></div></td>"
            f"<td class='num'>{100 * rate:.1f}%</td><td class='num'>{c['sigma']:.3f}</td>"
            f"<td class='num'>{c['q']:.4f}</td><td class='num'>{c['steps']:,}</td>"
            f"<td><div class='meter'><span style='width:{min(100, 100 * eps / budget):.1f}%'></span></div></td>"
            f"<td class='num'>{eps:.3f}</td></tr>")
    st.markdown(
        "<table class='ledger'><thead><tr><th>bank</th><th>training rows</th><th>size</th><th>fraud rate</th>"
        "<th>noise σ</th><th>sampling q</th><th>DP-SGD steps</th><th>budget spent</th><th>ε</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>", unsafe_allow_html=True)
    head = (f"From <code>{os.path.relpath(dirs[0], ROOT)}</code>. Every bank solves its own noise multiplier σ so that "
            f"its privacy loss on training transactions reaches ε = {budget:g} at the last round: smaller banks sample a "
            f"larger share of their rows per step and therefore need more noise. ")
    if pr.get('ledger_version', 1) >= 2:
        val = pr['validation_transactions']
        vtxt = {'pure epsilon-DP': f"validation transactions: pure ε-DP, ε = {val.get('epsilon_total', 0):.2f} "
                                   f"(Laplace uncertainty release; {val.get('adjacency', '')})",
                'not released': 'validation transactions: nothing released',
                'none': 'validation transactions: no guarantee (' + val.get('reason', '') + ')'}[val['guarantee']]
        note(head + f"Training transactions: (ε ≤ {pr['training_transactions']['epsilon_max_over_banks']:.3f}, "
                    f"δ = {pr['training_transactions']['delta']:g}), add/remove adjacency. {vtxt[0].upper() + vtxt[1:]}. "
                    f"Federated monitoring {pr['federated_monitoring']}. Per transaction, not per customer; conditional on "
                    f"the centrally fitted preprocessing. The offline evaluator's outputs are outside every guarantee.")
    else:
        note(head + f"Training transactions: (ε ≤ {pr['dp_sgd_epsilon_max']:.3f}, δ = {pr['dp_sgd_delta']:g}). This run "
                    f"predates ledger version 2: its single 'per-transaction' figure did not cover validation transactions, "
                    f"whose scores were sent un-noised (see results/final/federated/dataset_selection/ERRATUM.md).")


def data_page():
    S = J('eda', 'eda_summary.json')
    header('What does the data look like, and what did that decide?')
    if not S:
        return pending('The exploratory analysis', 'python experiments/eda.py')
    st.markdown(f'<p class="answer">IEEE-CIS holds {S["rows_development"] + S["rows_holdout"]:,} real card transactions with '
                f'434 raw columns. Fraud is rare (1 in {S["imbalance_ratio"]:.0f}), almost half of all cells are empty, most '
                f'numeric columns are heavily skewed, and the extreme rows are where fraud concentrates. Each finding below fixed a '
                f'preprocessing decision before any model was trained; all statistics come from the earlier 90% of the timeline.</p>',
                unsafe_allow_html=True)
    statline([(f'{S["rows_development"]:,}', 'development transactions (earlier 90%)'),
              (f'{100 * S["fraud_rate_development"]:.2f}%', 'fraud rate'),
              (f'{100 * S["missing"]["cells_missing_share"]:.0f}%', 'of cells missing'),
              (f'{S["outliers"]["isolation_forest_top_1pct"]["fraud_rate_in"] / S["outliers"]["isolation_forest_top_1pct"]["fraud_rate_out"]:.1f}×',
               'fraud rate among the most anomalous 1% of rows')])
    st.subheader('Findings and the decisions they led to')
    rows = ''.join(f"<tr><td>{f['area']}</td><td>{f['finding']}</td><td>{f['decision']}</td>"
                   f"<td class='small'>{f['support']}</td></tr>" for f in S['findings'])
    st.markdown("<table class='ledger findings'><thead><tr><th style='width:14%'>area</th><th style='width:32%'>finding</th>"
                "<th style='width:34%'>decision</th><th>support</th></tr></thead>"
                f"<tbody>{rows}</tbody></table>", unsafe_allow_html=True)
    wk = pd.DataFrame(S['weekly'])
    wk['fraud rate (%)'] = 100 * wk['fraud_rate']
    wk['period'] = np.where(wk['week'] >= S['weekly']['first_holdout_week'], 'hold-out', 'development')
    chart(C.style(alt.Chart(wk).mark_line(strokeWidth=2, color=C.SERIES[1], point=alt.OverlayMarkDef(size=40, filled=True)).encode(
        x=alt.X('week:Q', title='week'), y=alt.Y('fraud rate (%):Q', scale=alt.Scale(zero=False)),
        tooltip=['week:Q', alt.Tooltip('fraud rate (%):Q', format='.2f'), 'transactions:Q', 'period:N']
    ).properties(title='Weekly fraud rate: the reason the evaluation is chronological'), height=260))
    o = S['outliers']
    od = pd.DataFrame([
        {'rule': lbl, 'group': g, 'fraud rate (%)': 100 * o[k][f'fraud_rate_{s}']}
        for lbl, k in (('amount above IQR fence', 'amount_iqr'), ('any feature |z| > 4', 'z4_any'),
                       ('20+ features |z| > 4', 'z4_ge20'), ('Isolation Forest top 5%', 'isolation_forest_top_5pct'),
                       ('Isolation Forest top 1%', 'isolation_forest_top_1pct'))
        for g, s in (('flagged as outlier', 'in'), ('not flagged', 'out'))])
    chart(C.style(alt.Chart(od).mark_bar(size=14, cornerRadiusEnd=4).encode(
        x=alt.X('fraud rate (%):Q'), y=alt.Y('rule:N', title=None, sort=None), yOffset='group:N',
        color=alt.Color('group:N', scale=alt.Scale(domain=['flagged as outlier', 'not flagged'], range=[C.SERIES[1], C.SERIES[0]]),
                        title=None), tooltip=['rule:N', 'group:N', alt.Tooltip('fraud rate (%):Q', format='.2f')]
    ).properties(title='Outliers carry fraud signal, so they are kept'), height=300))
    cols = st.columns(2)
    for i, (f, cap) in enumerate((('eda/eda_missingness.png', 'Missing values and their fraud rates'),
                                  ('eda/eda_skewness.png', 'Skew before and after Yeo-Johnson'),
                                  ('eda/eda_class_balance.png', 'Fraud rate per simulated bank'),
                                  ('eda/eda_pca_variance.png', 'Redundancy among the 480 scaled features'),
                                  ('eda/eda_correlation.png', 'Strongest single-feature associations'),
                                  ('eda/eda_drift.png', 'Feature drift into the hold-out period'))):
        with cols[i % 2]:
            figure(f, cap)


def preprocessing_page():
    sel = selected()
    header('Which preprocessing and feature representation preserve the fraud signal?')
    ev = sel.get('evidence', {}).get('dataset')
    if ev:
        dims = {'pca72': 72, 'pca128': 128, 'full': 480}
        st.markdown(f'<p class="answer">The federated benchmark uses the <b>{sel["representation"]}</b> representation '
                    f'({sel["input_dim"]} inputs). It was chosen by a rule fixed before the runs: the highest mean validation '
                    f'average precision of private DP-FedAvg over two seeds, with near-ties going to fewer inputs. The hold-out '
                    f'played no part.</p>', unsafe_allow_html=True)
        df = pd.DataFrame([{'representation': f'{k} ({dims[k]} inputs)', 'validation AP': v['mean_validation_auc_pr'], 'sd': v['sd'],
                            'seeds': v['seeds']} for k, v in ev['candidates'].items()])
        chart(C.bars(df, 'validation AP', 'representation', title='Representation selection (DP-FedAvg, ε = 3, 20 rounds)',
                     err='sd', x_title='final-round validation average precision'))
    else:
        pending('The representation selection', 'python experiments/run_queue.py --plan dataset')
    clip = sel.get('evidence', {}).get('clip')
    if clip:
        st.subheader('Clipping bound')
        df = pd.DataFrame([{'clipping bound C': f'C = {k}', 'validation AP': v['mean_validation_auc_pr'], 'sd': v['sd']}
                           for k, v in clip['candidates'].items()])
        chart(C.bars(df, 'validation AP', 'clipping bound C', title=f'Clipping bound selection: C* = {sel["max_grad_norm"]}',
                     err='sd', x_title='final-round validation average precision'))
        note('The noise added to each update is σ·C, so a loose bound adds noise to gradients that are already small. '
             'The bound was tuned once for the baseline and then applied to every arm.')
    st.subheader('Step-by-step preprocessing study (centralised, development window)')
    fs = os.path.join(ROOT, 'results', 'revised', 'feedback', 'feedback_summary.csv')
    if os.path.exists(fs):
        d = pd.read_csv(fs)
        spot = J('feedback_reproducibility.json')
        if spot:
            same = all(v['identical'] or abs(v['stored'] - v['rerun']) < 1e-9
                       for job in spot.values() for k, v in job.items() if isinstance(v, dict))
            check = (f"a re-run of {len(spot)} of its jobs with the unchanged code reproduced "
                     f"{'every metric (ε to 1e-14)' if same else 'different metrics (see results/final/feedback_reproducibility.json)'}")
        else:
            check = 'not re-run'
        note('One preprocessing choice changed at a time from the base pipeline; three seeds each; FraudMLP, logistic '
             'regression and TabularResNet under DP-SGD. Reused from the preprocessing study run on 21-22 Nov 2026 '
             f'(fully seeded; {check}).')
        st.dataframe(d, hide_index=True, width='stretch')
    tables = os.path.join(ROOT, 'results', 'revised', 'feedback', 'FEEDBACK_TABLES.md')
    if os.path.exists(tables):
        with st.expander('Full preprocessing-study tables'):
            st.markdown(open(tables, encoding='utf-8').read())


def central_study(study, question, answer):
    S = J('central', 'central_summary.json')
    header(question, answer)
    if not S or study not in S['studies']:
        return pending(f'The {study} study', f'python experiments/central_study.py run --study {study}')
    rows = []
    for key, a in S['studies'][study].items():
        rows.append({'method': a['label'], 'training': 'DP-SGD' if a['private'] else 'non-private',
                     'AP': a['auc_pr'][0], 'sd': a['auc_pr'][1], 'recall': a['recall'][0], 'precision': a['precision'][0],
                     'recall at 1% FPR': a['recall_at_1pct_fpr'][0], 'frauds in top 2%': a['frauds_in_top2pct'][0],
                     'train-dev AP gap': a['generalisation_gap_ap'][0], 'ε': a['epsilon'], 'seeds': a['seeds'],
                     'parameters': a.get('params')})
    df = pd.DataFrame(rows)
    df['name'] = df['method'] + ' (' + df['training'] + ')'
    sc = alt.Scale(domain=['DP-SGD', 'non-private'], range=[C.SERIES[0], C.SERIES[2]])
    chart(C.style(alt.Chart(df).mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X('AP:Q', title='average precision, development window'), y=alt.Y('name:N', title=None, sort='-x'),
        color=alt.Color('training:N', scale=sc, title=None),
        tooltip=['method:N', 'training:N', alt.Tooltip('AP:Q', format='.4f'), alt.Tooltip('sd:Q', format='.4f'),
                 alt.Tooltip('recall:Q', format='.3f'), alt.Tooltip('precision:Q', format='.3f'), 'seeds:Q']),
        height=max(180, 30 * len(df) + 60)))
    st.dataframe(df.drop(columns=['name']), hide_index=True, width='stretch',
                 column_config={k: st.column_config.NumberColumn(format='%.4f') for k in ('AP', 'sd', 'train-dev AP gap')})
    return S


def models_page():
    S = central_study('models', 'Which detection model should the banks share?',
                      'Three neural detectors trained with the same DP-SGD settings, plus two non-private references: '
                      'gradient-boosted trees (strong on tabular data but without per-sample gradients, so they cannot be '
                      'trained with DP-SGD) and an unsupervised Isolation Forest.')
    if S:
        note('All rows use the development window of the preprocessing study (never the final hold-out), noise multiplier 1.0, '
             'clipping bound 1.0, batch 512, 15 epochs. A larger network spreads the same noise over more weights.')
    fs = os.path.join(ROOT, 'results', 'revised', 'feedback', 'feedback_summary.csv')
    variant = {'full': 'pca_none', 'pca128': 'pca_128', 'pca72': 'base'}.get(selected().get('representation'), 'pca_none')
    if os.path.exists(fs):
        d = pd.read_csv(fs)
        d = d[(d.variant == variant) & (d.resample == 'none')].drop_duplicates(['model', 'privacy'])
        if not d.empty:
            st.subheader('All three architectures under DP-SGD (preprocessing study, same representation)')
            d = d.assign(model=d.model.map({'lr': 'logistic regression', 'mlp': 'FraudMLP', 'resnet': 'TabularResNet'}))
            st.dataframe(d[['model', 'privacy', 'n', 'auc_pr', 'auc_pr_sd', 'auc_roc', 'f1', 'recall', 'precision', 'params',
                            'epsilon']].rename(columns={'n': 'seeds', 'auc_pr': 'AP', 'auc_pr_sd': 'AP sd', 'auc_roc': 'ROC-AUC',
                                                        'params': 'parameters', 'epsilon': 'ε'}),
                         hide_index=True, width='stretch')
            note('Same development window and DP settings, run on 21-22 Nov 2026. A DP-SGD TabularResNet run takes about '
                 '70 minutes on this laptop, so its DP results are taken from that study rather than repeated.')


def imbalance_page():
    S = central_study('imbalance', 'How should a private model handle 1 fraud in 28 transactions?',
                      'Synthetic over-sampling (SMOTE, Borderline-SMOTE, ADASYN) and re-weighting were compared with no '
                      'rebalancing, with and without DP. Synthetic rows are interpolations of real frauds, so one real '
                      'transaction influences many training rows: under DP-SGD that breaks the per-transaction guarantee.')
    if not S:
        return
    figure('central/central_imbalance_curves.png', 'Train (thin) versus development-window (thick) average precision by epoch')
    syn = [(a['label'], 'DP-SGD' if a['private'] else 'non-private', a.get('recall_synthetic_fraud'), a.get('recall_real_training_fraud'),
            a['recall'][0]) for a in S['studies']['imbalance'].values() if a.get('recall_synthetic_fraud') is not None]
    if syn:
        st.subheader('Do models learn the synthetic frauds better than real ones?')
        st.dataframe(pd.DataFrame(syn, columns=['method', 'training', 'recall on synthetic training frauds',
                                                'recall on real training frauds', 'recall on future (dev) frauds']),
                     hide_index=True, width='stretch')
        note('A model that recognises synthetic frauds far more often than real future frauds has learned the interpolation '
             'pattern rather than fraud: the overfitting the midpoint review asked about.')


def noise_page():
    header('What does privacy noise cost, and can any of it be removed?')
    S = J('central', 'central_summary.json')
    st.markdown('<p class="answer">Noise addition: the accounted Gaussian mechanism is compared with Laplace and Uniform noise '
                'of the same standard deviation, and with clipping alone. Noise removal is tested twice: in the data '
                '(dropping outlying training rows) and in the model (server-side averaging of the noisy global models, '
                'which is free under differential privacy because it only post-processes released models).</p>',
                unsafe_allow_html=True)
    tabs = st.tabs(['Noise mechanisms', 'Removing outliers', 'Averaging out DP noise (EMA)'])
    with tabs[0]:
        if S and 'noise' in S['studies']:
            df = pd.DataFrame([{'mechanism': a['label'], 'AP': a['auc_pr'][0], 'sd': a['auc_pr'][1], 'recall': a['recall'][0],
                                'ε': a['epsilon']} for a in S['studies']['noise'].values()])
            chart(C.bars(df, 'AP', 'mechanism', title='Same noise scale, different distributions', err='sd',
                         x_title='average precision, development window'))
            st.dataframe(df, hide_index=True, width='stretch')
            note('Only the Gaussian mechanism is covered by the RDP accountant, so only it has an ε. Laplace and Uniform rows '
                 'show utility at the same per-coordinate standard deviation and carry no privacy guarantee here.')
        else:
            pending('The noise-mechanism study', 'python experiments/central_study.py run --study noise')
    with tabs[1]:
        if S and 'outliers' in S['studies']:
            df = pd.DataFrame([{'training data': a['label'], 'training': 'DP-SGD' if a['private'] else 'non-private',
                                'AP': a['auc_pr'][0], 'sd': a['auc_pr'][1], 'recall': a['recall'][0], 'rows': a['n_train']}
                               for a in S['studies']['outliers'].values()])
            st.dataframe(df, hide_index=True, width='stretch')
            figure('central/central_outliers.png')
        else:
            pending('The outlier-removal study', 'python experiments/central_study.py run --study outliers')
    with tabs[2]:
        ev, ev_ema = eval_summary(), eval_summary(True)
        beta = selected().get('ema_beta')
        if ev and ev_ema:
            rows = [{'arm': C.ARM_SHORT[a], 'last global model': ev['arms'][a]['average_precision']['mean'],
                     f'EMA (β = {beta})': ev_ema['arms'][a]['average_precision']['mean'],
                     'change': ev_ema['arms'][a]['average_precision']['mean'] - ev['arms'][a]['average_precision']['mean']}
                    for a in ev['arms'] if a in ev_ema['arms']]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        ev_sel = selected().get('evidence', {}).get('system', {}).get('ema')
        if ev_sel:
            note('Validation-selected β: ' + ', '.join(f"β={b}: {v['mean_gain_vs_last_iterate']:+.4f} AP over {v['runs']} runs"
                                                       for b, v in sorted(ev_sel.items())))
        df = convergence_frame(['baseline_dp_fedavg'])
        if not df.empty:
            rows = []
            for d in run_dirs('baseline_dp_fedavg'):
                for h in history(d)[1:]:
                    for b, v in (h.get('ema_validation_auc_pr') or {}).items():
                        rows.append({'series': f'EMA β={b}', 'round': h['round'], 'AP': v})
                    rows.append({'series': 'last global model', 'round': h['round'], 'AP': h['global']['auc_pr']})
            e = pd.DataFrame(rows).groupby(['series', 'round'])['AP'].mean().reset_index()
            chart(C.lines(e, 'round', 'AP', 'series', 'DP-FedAvg: validation AP of the model and its moving averages',
                          'federated round', 'validation average precision', point=False))


def federated_page():
    ev = eval_summary()
    header('Does uncertainty-aware privacy beat standard private federated learning?')
    if not ev:
        pending('The federated evaluation', 'python experiments/evaluate_federated.py')
    tabs = st.tabs(['Hold-out results', 'Training curves', 'Bank weights', 'Inside adaptive clipping', 'Sweeps',
                    'Per bank', 'Flower engine check'])
    with tabs[0]:
        if ev:
            rows = []
            for a, s in ev['arms'].items():
                rows.append({'arm': C.ARM_SHORT.get(a, a), 'seeds': len(s['seeds']),
                             'AP': s['average_precision']['mean'], 'AP sd': s['average_precision']['sd'],
                             'F1': s['f1']['mean'], 'recall @1% FPR': s['recall_at_1pct_fpr']['mean'],
                             'frauds in 2% alerts': s['frauds_at_budget']['mean'],
                             'fraud $ in alerts': s['fraud_dollar_share_at_budget']['mean'],
                             'borderline frauds in alerts': s['borderline_frauds_at_budget']['mean'],
                             'borderline recall': s['borderline_recall']['mean']})
            df = pd.DataFrame(rows)
            arms = list(ev['arms'])
            chart(C.style(alt.Chart(df).mark_bar(size=18, cornerRadiusEnd=4).encode(
                x=alt.X('AP:Q', title='hold-out average precision (mean over seeds)', scale=alt.Scale(zero=False)),
                y=alt.Y('arm:N', title=None, sort=None), color=alt.Color('arm:N', scale=C.arm_scale(arms), legend=None),
                tooltip=['arm:N', alt.Tooltip('AP:Q', format='.4f'), alt.Tooltip('AP sd:Q', format='.4f'), 'seeds:Q']
            ) + alt.Chart(df.assign(lo=df['AP'] - df['AP sd'], hi=df['AP'] + df['AP sd'])).mark_rule(color='#52514e').encode(
                x='lo:Q', x2='hi:Q', y=alt.Y('arm:N', sort=None)), height=40 * len(df) + 60))
            st.dataframe(df, hide_index=True, width='stretch',
                         column_config={'AP': st.column_config.NumberColumn(format='%.4f'),
                                        'AP sd': st.column_config.NumberColumn(format='%.4f'),
                                        'fraud $ in alerts': st.column_config.NumberColumn(format='%.3f')})
            st.subheader('Paired comparison with DP-FedAvg (same seeds)')
            pr = []
            for a, r in ev['paired_vs_reference'].items():
                m = r['average_precision']
                pr.append({'arm': C.ARM_SHORT.get(a, a), 'role': r.get('role', 'exploratory'), 'seeds': len(r['seeds']),
                           'mean AP change': m['mean_difference'],
                           'wins / losses': f"{m['wins']} / {m['losses']}", 'sign-flip p': m['sign_flip_p'],
                           'Holm p': m.get('holm_p'),
                           'Wilcoxon p': m['wilcoxon_p'], 'bootstrap 95% CI': f"[{m['bootstrap_ci95'][0]:+.4f}, {m['bootstrap_ci95'][1]:+.4f}]",
                           'borderline frauds change': r['borderline_frauds_at_budget']['mean_difference']})
            st.dataframe(pd.DataFrame(pr), hide_index=True, width='stretch')
            note(f"Borderline transactions: hold-out rows the reference model scores within {ev['borderline_radius']:.3f} of its "
                 f"validation threshold ({ev['borderline_rows']:,} rows, {ev['borderline_frauds']} frauds) - the same rows for every arm. "
                 f"Alerts: the top {100 * ev['alert_fraction']:.0f}% of transactions by score.")
    with tabs[1]:
        df = convergence_frame(MAIN_ARMS + REF_ARMS)
        chart(C.convergence(df, 'Validation average precision by round (mean ± sd over seeds)'))
    with tabs[2]:
        meta = bank_meta()
        for arm in ('component2_only', 'component2_benign'):
            w = weights_frame(arm)
            if w.empty:
                continue
            g = w.groupby(['round', 'bank'])['weight'].mean().reset_index()
            g['bank'] = 'Bank ' + g['bank'].astype(int).astype(str)
            chart(C.lines(g, 'round', 'weight', 'bank', f'{C.ARM_SHORT[arm]}: aggregation weight per bank',
                          'federated round', 'weight in the global model', scale=C.bank_scale(range(5)), point=False))
        if meta:
            rows = []
            for arm in ('baseline_dp_fedavg', 'component2_only', 'component2_benign'):
                w = weights_frame(arm)
                if w.empty:
                    continue
                m = w.groupby('bank')['weight'].mean()
                for b in meta['banks']:
                    rows.append({'arm': C.ARM_SHORT[arm], 'bank': f"Bank {b['bank']}",
                                 'share of all training fraud': b['train']['frauds'] / sum(x['train']['frauds'] for x in meta['banks']),
                                 'mean weight': float(m.get(b['bank'], np.nan))})
            if rows:
                st.subheader('Who loses influence: weight against share of the federation\'s fraud')
                st.dataframe(pd.DataFrame(rows).pivot(index='bank', columns='arm', values='mean weight')
                             .join(pd.DataFrame(rows).groupby('bank')['share of all training fraud'].first()),
                             width='stretch')
                note('The proposed statistic (mean LAC score over all validation rows) rises with a bank\'s fraud prevalence, '
                     'so the bank holding about half of all fraud is down-weighted. A prevalence-neutral variant (uncertainty '
                     'on legitimate transactions only, arms C2/D2) is implemented but has not been run.')
    with tabs[3]:
        rows = []
        for arm in ('baseline_dp_fedavg', 'component1_only') + tuple(f'lambda_{l:g}' for l in (0.25, 0.75, 1.0)):
            d = diagnostics_frame(arm)
            if d.empty or 'fraud_signal_share' not in d:
                continue
            lam = {'baseline_dp_fedavg': 0.0, 'component1_only': 0.5}.get(arm, float(arm.split('_')[-1]) if arm.startswith('lambda') else None)
            rows.append({'λ': lam, 'fraud share of rows': d['fraud_row_share'].mean(),
                         'fraud share of clipped gradient signal': d['fraud_signal_share'].mean(),
                         'same, under uniform clipping': d['fraud_signal_share_uniform'].mean(),
                         'rows whose bound bit': d['clip_frac'].mean(), 'rows the adaptive bound changed': d['adapt_affected_frac'].mean()})
        if rows:
            st.dataframe(pd.DataFrame(rows).sort_values('λ'), hide_index=True, width='stretch')
            note('Under DP-SGD the noise is fixed at σ·C per step. Adaptive clipping shrinks the bound of confidently classified '
                 '(mostly legitimate) rows, so a larger share of every update comes from fraud rows - a higher signal-to-noise '
                 'ratio for them. It can only act on rows whose gradient exceeds the tightened bound.')
        lam = selected().get('evidence', {}).get('lambda')
        if lam:
            df = pd.DataFrame([{'λ': float(k), 'validation AP': v['mean_validation_auc_pr'], 'sd': v['sd']} for k, v in lam['candidates'].items()]
                              + [{'λ': 0.0, 'validation AP': v['mean_validation_auc_pr'], 'sd': v['sd']} for v in lam['reference_lambda0'].values()])
            chart(C.style(alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2,
                                                  color=C.SERIES[1]).encode(
                x=alt.X('λ:Q', title='λ (0 = uniform clipping)'), y=alt.Y('validation AP:Q', scale=alt.Scale(zero=False)),
                tooltip=['λ:Q', alt.Tooltip('validation AP:Q', format='.4f'), alt.Tooltip('sd:Q', format='.4f')]
            ).properties(title=f"Dose-response: λ* = {selected().get('lambda_star')}"), height=260))
    with tabs[4]:
        sweep('Privacy budget', [('ε = 1', '_eps1'), ('ε = 3', ''), ('ε = 8', '_eps8')], 'privacy budget')
        sweep('Bank heterogeneity', [('α = 0.1 (very different banks)', '_alpha0.1'), ('α = 0.5 (main setting)', ''),
                                     ('α = 5 (similar banks)', '_alpha5')], 'Dirichlet α')
    with tabs[5]:
        pb = CSV(os.path.relpath(FED_ROOT, RES), 'evaluation', 'per_bank_ap.csv')
        if pb is not None:
            g = pb.groupby(['arm', 'bank'])['average_precision'].mean().reset_index()
            g['arm'] = g['arm'].map(C.ARM_SHORT)
            g['bank'] = 'Bank ' + g['bank'].astype(str)
            chart(C.style(alt.Chart(g).mark_bar(size=10).encode(
                x=alt.X('average_precision:Q', title='average precision on the bank\'s own test fold'),
                y=alt.Y('bank:N', title=None), yOffset='arm:N',
                color=alt.Color('arm:N', scale=C.arm_scale([a for a in C.ARM_SHORT if C.ARM_SHORT[a] in set(g['arm'])]), title=None),
                tooltip=['bank:N', 'arm:N', alt.Tooltip('average_precision:Q', format='.4f')]), height=520))
        lo = J('baselines', 'baselines.json')
        if lo and lo.get('local_only'):
            d = pd.DataFrame([{'bank': f"Bank {r['client']}", 'training': r['arm'], 'own test AP': r['local_test']['auc_pr'],
                               'hold-out AP': r['holdout']['auc_pr']} for r in lo['local_only']])
            st.subheader('What each bank gets on its own (no federation)')
            st.dataframe(d.groupby(['bank', 'training']).mean().reset_index(), hide_index=True, width='stretch')
    with tabs[6]:
        ec = J(os.path.join(FED_ROOT, 'engine_check', 'ENGINE_CHECK.json'))
        if ec:     # final comparison: a 3-round run of arm D through both engines, before the 12 runs
            base = os.path.join(FED_ROOT, 'engine_check')
            led = {e: J(os.path.join(base, f'check_{e}_full_system', 'seed_0', 'privacy.json')) for e in ('flower', 'inprocess')}
            st.markdown(f"**{sum(c['ok'] for c in ec['checks'])}/{len(ec['checks'])} checks passed** (arm D, seed 0, 3 rounds). "
                        f"Hold-out AP after 3 rounds: Flower {ec['holdout_ap']['flower']:.4f}, "
                        f"in-process {ec['holdout_ap']['inprocess']:.4f}.")
            if all(led.values()):
                st.dataframe(pd.DataFrame([{'bank': a['client'], 'σ': a['sigma'], 'steps Flower': a['steps'],
                                            'steps in-process': b['steps'], 'ε Flower': a['epsilon'], 'ε in-process': b['epsilon']}
                                           for a, b in zip(led['flower']['per_client'], led['inprocess']['per_client'])]),
                             hide_index=True, width='stretch')
            note('The check covers privacy accounting: both engines give identical σ, sampling rate, steps and ε for every bank. '
                 'It does not show that the engines train equivalent models: DP noise and Poisson sampling use fresh '
                 'randomness in every run, and the 3-round AP gap is larger than the differences between arms.')
            return
        eq = []
        for name, flower in (('baseline_dp_fedavg_inprocess', 'baseline_dp_fedavg'), ('component2_only_inprocess', 'component2_only')):
            d_in = run_dirs(name, os.path.join(FED, 'equivalence'))
            d_fl = [d for d in run_dirs(flower) if d.endswith('seed_0')]
            if d_in and d_fl:
                a, b = J(os.path.join(d_in[0], 'privacy.json')), J(os.path.join(d_fl[0], 'privacy.json'))
                sa, sb = J(os.path.join(d_in[0], 'summary.json')), J(os.path.join(d_fl[0], 'summary.json'))
                for ca, cb in zip(a['per_client'], b['per_client']):
                    eq.append({'arm': flower, 'bank': ca['client'], 'ε in-process': ca['epsilon'], 'ε Flower': cb['epsilon'],
                               'steps in-process': ca['steps'], 'steps Flower': cb['steps']})
                st.markdown(f"**{flower}** seed 0 hold-out AP: in-process {sa['auc_pr']:.4f}, Flower {sb['auc_pr']:.4f}")
        if eq:
            st.dataframe(pd.DataFrame(eq), hide_index=True, width='stretch')
            note('Both engines run the same bank code; the privacy ledger must match exactly. Utility can differ within the '
                 'seed spread because DP noise uses fresh randomness in every run.')
        else:
            pending('The engine equivalence check', 'python experiments/run_queue.py --plan equivalence')


def sweep(title, settings, x_title):
    best = selected().get('best_system', 'full_system_benign')
    rows = []
    for label, suffix in settings:
        for arm in ('baseline_dp_fedavg', best):
            s = summaries(arm + suffix)
            if s:
                m, sd = mean_sd([x['auc_pr'] for x in s])
                rows.append({'setting': label, 'arm': C.ARM_SHORT[arm], 'AP': m, 'sd': sd, 'seeds': len(s)})
    if not rows:
        return pending(f'The {title.lower()} sweep', 'python experiments/run_queue.py --plan sweeps')
    df = pd.DataFrame(rows)
    st.subheader(title)
    chart(C.style(alt.Chart(df).mark_bar(size=16, cornerRadiusEnd=4).encode(
        x=alt.X('setting:N', title=x_title, sort=None), xOffset='arm:N', y=alt.Y('AP:Q', title='hold-out average precision'),
        color=alt.Color('arm:N', scale=C.arm_scale(['baseline_dp_fedavg', best]), title=None),
        tooltip=['setting:N', 'arm:N', alt.Tooltip('AP:Q', format='.4f'), alt.Tooltip('sd:Q', format='.4f'), 'seeds:Q']), height=280))


def privacy_page():
    header('Does the privacy guarantee hold up against attacks?',
           'Formal accounting gives each bank\'s ε. Two attacks test it empirically: membership inference (can an attacker '
           'tell whether a transaction was used in training?) and gradient inversion (can a curious server rebuild a '
           'transaction from one gradient?). An AUC of 0.5 means the attacker does no better than a coin flip.')
    privacy_ledger()
    mia = J('attacks', 'mia_results.json')
    if mia:
        rows = [{'target': n, 'ε': r['epsilon'], 'hold-out AP': r['auc_pr'], 'loss attack AUC': r['yeom']['auc'],
                 'LiRA AUC': r['lira']['auc'], 'LiRA TPR @0.1% FPR': r['lira']['tpr_at_fpr_0.001'],
                 'LiRA AUC, frauds only': r['lira_fraud_only']['auc']} for n, r in mia['results'].items()]
        st.subheader('Membership inference on centralised models')
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        figure('attacks/mia_roc_loglog.png', 'LiRA ROC on log-log axes (the low false-positive region is what matters)')
    else:
        pending('The attack evaluation', 'python experiments/run_attacks.py')
    fed = J('attacks', 'mia_federated.json')
    if fed:
        rows = [{'arm': C.ARM_SHORT.get(a, a), 'seeds': len(rs), 'loss attack AUC': np.mean([r['yeom']['auc'] for r in rs]),
                 'LiRA AUC': np.mean([r['lira']['auc'] for r in rs]),
                 'LiRA TPR @0.1% FPR': np.mean([r['lira']['tpr_at_fpr_0.001'] for r in rs]),
                 'LiRA AUC, frauds only': np.mean([r['lira_fraud_only']['auc'] for r in rs])} for a, rs in fed.items()]
        st.subheader('Membership inference on the federated global models')
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
        note('Members are banks\' training rows; non-members are their local test rows from the same period. Adaptive clipping '
             'gives hard (often fraudulent) rows a larger share of each update, so the fraud-only column checks that it does not '
             'expose them more.')
    gi = J('attacks', 'gradient_inversion.json')
    if gi:
        rows = []
        for s in gi['samples']:
            for cond in ('no_protection', 'clip_only', 'clip_plus_noise'):
                rows.append({'transaction': s['index'], 'release': cond.replace('_', ' '), 'reconstruction MSE': s[cond]['mse'],
                             'correlation with the real row': s[cond]['pearson_r']})
        st.subheader('Gradient inversion of single fraud transactions')
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')


def uncertainty_page():
    R = J('conformal', 'conformal_results.json')
    header('When the model is unsure, who decides?',
           'Conformal prediction turns each score into a set of labels that contains the true label with a chosen '
           'probability. A set with one label is decided automatically; a set with both labels goes to a human analyst. '
           'Class-conditional calibration guarantees the coverage for fraud on its own, not just on average.')
    if not R:
        return pending('The conformal evaluation', 'python experiments/run_conformal.py')
    rows, tier = [], []
    for name, res in R.items():
        for a in res['aggregate']:
            rows.append({'arm': C.ARM_SHORT.get(name, name), 'α': a['alpha'], 'calibration': 'class-conditional' if a['mondrian'] else 'marginal',
                         'fraud coverage (same period)': a['client_tests.coverage_fraud'][0],
                         'fraud coverage (hold-out)': a['holdout.coverage_fraud'][0],
                         'legitimate coverage (hold-out)': a['holdout.coverage_benign'][0],
                         'human review rate': a['holdout.rate_human_review'][0],
                         'missed fraud rate': a['holdout.fraud_auto_approved_rate'][0], 'seeds': a['seeds']})
            if a['mondrian'] and abs(a['alpha'] - 0.1) < 1e-9:
                for k, lbl, o in (('rate_auto_approve', 'auto-approve', 0), ('rate_human_review', 'human review', 1),
                                  ('rate_auto_block', 'auto-block', 2)):
                    tier.append({'arm': C.ARM_SHORT.get(name, name), 'decision': lbl, 'share': a[f'holdout.{k}'][0], 'order': o})
    chart(C.stacked_share(pd.DataFrame(tier), 'arm', 'decision', 'share',
                          'Review tier at 90% class-conditional coverage (hold-out)',
                          {'auto-approve': '#0ca30c', 'human review': '#fab219', 'auto-block': '#d03b3b'}))
    st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    note('The same-period test folds are exchangeable with the calibration folds, so coverage there checks the guarantee. '
         'The hold-out is later in time: the gap between the two columns is the price of drift.')


def robustness_page():
    header('What if one bank is malicious?',
           'One bank (the one holding the most fraud) either trains on flipped labels or scales its update five-fold while '
           'reporting zero uncertainty, which is how an attacker would game uncertainty weighting. Five aggregation rules are '
           'compared, each with and without the attack.')
    base = os.path.join(FED, 'robustness')
    rows = []
    for attack in ('clean', 'label_flip', 'model_replacement'):
        for rule in ('size', 'uncertainty', 'uncertainty_clipped', 'trimmed_mean', 'median'):
            s = summaries(f'{attack}__{rule}', base)
            if s:
                rows.append({'attack': attack.replace('_', ' '), 'aggregation': rule.replace('_', ' '), 'hold-out AP': s[0]['auc_pr']})
    if not rows:
        return pending('The robustness grid', 'python experiments/run_queue.py --plan robustness')
    df = pd.DataFrame(rows)
    chart(C.style(alt.Chart(df).mark_bar(size=12, cornerRadiusEnd=3).encode(
        x=alt.X('hold-out AP:Q'), y=alt.Y('aggregation:N', title=None, sort=None), yOffset='attack:N',
        color=alt.Color('attack:N', scale=alt.Scale(domain=['clean', 'label flip', 'model replacement'],
                                                    range=[C.SERIES[0], C.SERIES[3], C.SERIES[7]]), title=None),
        tooltip=['aggregation:N', 'attack:N', alt.Tooltip('hold-out AP:Q', format='.4f')]), height=420))
    st.dataframe(df.pivot(index='aggregation', columns='attack', values='hold-out AP'), width='stretch')


# --------------------------------------------------------------------------- live demo

@st.cache_resource(show_spinner='Loading the hold-out transactions and trained models...')
def triage_assets(data_dir):
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
    from src.utils import load_holdout, load_partitions, pooled
    from src.federated.simulation import load_global_model
    from src.conformal import ConformalCalibrator, predict_proba
    from src.evaluation.metrics import best_f1_threshold
    X, y = load_holdout(os.path.join(ROOT, data_dir))
    parts = load_partitions(os.path.join(ROOT, data_dir), mmap=True)
    Xc, yc = pooled(parts, 'calibration')
    Xv, yv = pooled(parts, 'validation')
    pre = os.path.join(ROOT, 'data', 'final', '_prepca')
    meta = np.load(os.path.join(pre, 'transaction_meta.npz'))
    n_fed = int(J(os.path.join(pre, 'prepca.json'))['n_fed'])
    info = pd.DataFrame({'TransactionID': meta['TransactionID'][n_fed:], 'amount': meta['TransactionAmt'][n_fed:],
                         'product': meta['ProductCD'][n_fed:], 'day': meta['TransactionDT'][n_fed:] / 86400.0, 'is_fraud': y})
    models = {}
    for arm in MAIN_ARMS + REF_ARMS:
        d = os.path.join(FED, arm, 'seed_0')
        if not os.path.exists(os.path.join(d, 'global_model.npz')):
            continue
        m = load_global_model(d, X.shape[1])
        p_ho = predict_proba(m, X)
        cal = ConformalCalibrator(alpha=0.10, mondrian=True).fit(predict_proba(m, Xc), yc)
        tau, _ = best_f1_threshold(yv, predict_proba(m, Xv)[:, 1])
        models[arm] = {'p': p_ho[:, 1], 'sets': cal.prediction_sets(p_ho), 'tau': tau, 'q': cal.q}
    return info, models


def decision(sets_row):
    legit, fraud = bool(sets_row[0]), bool(sets_row[1])
    if legit and not fraud:
        return '<span class="chip approve">Approve automatically</span>', 'prediction set {legitimate}'
    if fraud and not legit:
        return '<span class="chip block">Block automatically</span>', 'prediction set {fraud}'
    return '<span class="chip review">Send to an analyst</span>', ('prediction set {legitimate, fraud}' if legit else 'empty prediction set')


def demo_page():
    header('Try it')
    tabs = st.tabs(['Triage a transaction', 'Run a federation'])
    sel = selected()
    with tabs[0]:
        if not sel.get('data_dir') or not run_dirs('baseline_dp_fedavg'):
            pending('Trained global models', 'python experiments/run_queue.py --plan main')
        else:
            info, models = triage_assets(sel['data_dir'])
            ev = eval_summary()
            st.markdown('<p class="answer">Pick a transaction from the most recent 10% (never used for training or tuning). '
                        'Each federated model scores it, and its conformal calibration decides whether the bank can act '
                        'automatically or must ask an analyst.</p>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1.2, 1, 1])
            kind = c1.radio('Show me', ['a random fraud', 'a random legitimate transaction', 'a borderline case', 'a transaction by row'],
                            horizontal=False)
            ref = models.get('baseline_dp_fedavg')
            if 'random_seed' not in st.session_state:
                st.session_state.random_seed = 0
            if c2.button('Pick another transaction', type='primary'):
                st.session_state.random_seed += 1
            rng = np.random.default_rng(st.session_state.random_seed)
            if kind == 'a random fraud':
                i = int(rng.choice(np.flatnonzero(info['is_fraud'].values == 1)))
            elif kind == 'a random legitimate transaction':
                i = int(rng.choice(np.flatnonzero(info['is_fraud'].values == 0)))
            elif kind == 'a borderline case' and ref is not None and ev:
                band = np.flatnonzero(np.abs(ref['p'] - ev['reference_threshold']) <= ev['borderline_radius'])
                i = int(rng.choice(band))
            else:
                i = int(c3.number_input('hold-out row', min_value=0, max_value=len(info) - 1, value=0, step=1))
            r = info.iloc[i]
            statline([(f'#{int(r.TransactionID)}', 'transaction ID'), (f'${r.amount:,.2f}', 'amount'),
                      (str(r['product']), 'product code'), (f'day {r.day:.1f}', 'time since the reference date'),
                      ('fraud' if r.is_fraud else 'legitimate', 'true label (hidden from the models)')])
            rows = []
            for arm, m in models.items():
                html, why = decision(m['sets'][i])
                rows.append(f"<tr><td><span class='bank-dot' style='background:{C.ARM_COLOR[arm]}'></span>{C.ARM_SHORT[arm]}</td>"
                            f"<td class='num'>{m['p'][i]:.4f}</td><td class='num'>{m['tau']:.4f}</td>"
                            f"<td>{'alert' if m['p'][i] >= m['tau'] else 'no alert'}</td><td>{html}</td><td class='small'>{why}</td></tr>")
            st.markdown("<table class='ledger'><thead><tr><th>federated model (seed 0)</th><th>fraud probability</th>"
                        "<th>alert threshold</th><th>threshold decision</th><th>conformal decision (90% per class)</th><th>why</th>"
                        f"</tr></thead><tbody>{''.join(rows)}</tbody></table>", unsafe_allow_html=True)
            note('The alert threshold maximises F1 on validation data. The conformal decision is stricter: it only automates a '
                 'decision when the model is confident enough to keep the error rate for each class at 10% or below.')
    with tabs[1]:
        live_run()


SECURE_ARMS = ('baseline_dp_fedavg', 'component1_only')   # size-weighted averaging; the others need each bank's statistic


def live_run():
    st.markdown('<p class="answer">Start a short federation on this machine. Five Flower SuperNodes train with differential '
                'privacy while the chart and the privacy ledger update after every round. Each run takes about a minute '
                'per round plus a minute to start.</p>', unsafe_allow_html=True)
    note('The demo never loads the frozen final test period: the chart shows the shared model on the banks\' validation '
         'data, and demo runs are never used as results.')
    sel = selected()
    out = os.path.join(RES, 'live_demo')
    state = st.session_state
    running = state.get('proc') is not None and state['proc'].poll() is None
    c1, c2, c3 = st.columns(3)
    arm = c1.selectbox('Arm', MAIN_ARMS, format_func=lambda a: C.ARM_SHORT[a], disabled=running)
    rounds = c2.slider('Rounds', 2, 6, 3, disabled=running)
    seed = c3.number_input('Seed', 0, 99, 0, disabled=running)
    secure = st.toggle('Secure aggregation: the server sees only the sum of the banks\' updates', value=False,
                       disabled=running or arm not in SECURE_ARMS,
                       help='Available for arms that average by bank size. Uncertainty weighting needs each bank\'s '
                            'own statistic, so it cannot run with masked uploads.')
    secure = secure and arm in SECURE_ARMS
    if not running and st.button('Start the federation', type='primary'):
        name = f"demo_{arm}{'_secure' if secure else ''}"
        cmd = [sys.executable, '-u', os.path.join(ROOT, 'experiments', 'live_demo.py'), '--arm', arm, '--seed', str(seed),
               '--rounds', str(rounds), '--results', out,
               '--data', sel.get('data_dir', 'data/final/full'), '--max-grad-norm', str(sel.get('max_grad_norm', 1.0))]
        if arm == 'full_system_benign' and sel.get('lambda_star') is not None:
            cmd += ['--lambda-adapt', str(sel['lambda_star'])]
        if secure:
            cmd.append('--secure')
        env = dict(os.environ, PYTHONPATH=ROOT, PYTHONUTF8='1', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1')
        os.makedirs(out, exist_ok=True)
        state['log_path'] = os.path.join(out, f'{name}_stdout.log')
        state['run_dir'] = os.path.join(out, name, f'seed_{seed}')
        state['proc'] = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=open(state['log_path'], 'w'), stderr=subprocess.STDOUT)
        state['started'] = time.time()
        st.rerun()
    if state.get('run_dir'):
        rd = state['run_dir']
        hist = history(rd) if os.path.exists(os.path.join(rd, 'history.json')) else []
        status = 'running' if running else ('finished' if os.path.exists(os.path.join(rd, 'summary.json')) else 'stopped')
        st.markdown(f"Federation **{status}** · {time.time() - state.get('started', time.time()):.0f} s elapsed")
        if hist:
            df = pd.DataFrame([{'round': h['round'], 'validation AP': h['global']['auc_pr']} for h in hist])
            chart(C.style(alt.Chart(df).mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2, color=C.SERIES[0]).encode(
                x=alt.X('round:Q', axis=alt.Axis(tickMinStep=1)), y=alt.Y('validation AP:Q', scale=alt.Scale(zero=False)),
                tooltip=['round:Q', alt.Tooltip('validation AP:Q', format='.4f')]).properties(title='Global model after each round'), height=240))
            last = hist[-1]
            sa_info = last.get('secure_aggregation')
            if sa_info:
                note(f"Secure aggregation on: each bank uploaded one masked vector of {sa_info['bytes_per_upload']:,} bytes, "
                     f"and the server could read only their sum.")
            if last.get('clients'):
                st.dataframe(pd.DataFrame([{'bank': c['client'], 'rows': c['n_train'], 'ε spent': c.get('epsilon'),
                                            'noised uncertainty': c.get('uncertainty'), 'weight': (last.get('weights') or last['size_weights'])[i]}
                                           for i, c in enumerate(last['clients'])]), hide_index=True, width='stretch')
        if os.path.exists(state.get('log_path', '')):
            lines = [l.rstrip() for l in open(state['log_path'], encoding='utf-8', errors='ignore')
                     if l.startswith('[') and ('val AUC-PR' in l or 'done' in l or 'Flower' in l or 'secure' in l)]
            if lines:
                st.code('\n'.join(lines[-12:]), language=None)
        if running:
            if st.button('Stop'):
                subprocess.run(['taskkill', '/F', '/T', '/PID', str(state['proc'].pid)], capture_output=True)
                state['proc'] = None
                st.rerun()
            time.sleep(2)
            st.rerun()


def status_page():
    header('Experiment status')
    sel = selected()
    if sel:
        st.json({k: v for k, v in sel.items() if k != 'evidence'})
    rows = []
    for base in dict.fromkeys([os.path.join(RES, 'federated'), FED]):   # earlier protocols, then the final comparison
        for d in sorted(os.listdir(base)) if os.path.exists(base) else []:
            full = os.path.join(base, d)
            if not os.path.isdir(full):
                continue
            label = os.path.relpath(full, RES).replace(os.sep, '/')
            nested = [x for x in os.listdir(full) if x.startswith('seed_')]
            if nested:
                rows.append({'run': label, 'finished seeds': len(run_dirs(d, base)), 'started seeds': len(nested)})
            else:
                for sub in sorted(os.listdir(full)):
                    if os.path.isdir(os.path.join(full, sub)):
                        rows.append({'run': f'{label}/{sub}', 'finished seeds': len(run_dirs(sub, full)),
                                     'started seeds': len([x for x in os.listdir(os.path.join(full, sub)) if x.startswith('seed_')])})
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width='stretch')
    logs = sorted(f for f in os.listdir(p('logs')) if f.startswith('queue_')) if os.path.exists(p('logs')) else []
    for f in logs:
        with st.expander(f):
            st.code(''.join(open(p('logs', f), encoding='utf-8', errors='ignore').readlines()[-25:]), language=None)


pages = [
    st.Page(overview, title='Overview', url_path='overview', default=True),
    st.Page(data_page, title='Data and its problems', url_path='data'),
    st.Page(preprocessing_page, title='Preprocessing', url_path='preprocessing'),
    st.Page(models_page, title='Detection models', url_path='models'),
    st.Page(imbalance_page, title='Class imbalance', url_path='imbalance'),
    st.Page(noise_page, title='Noise: added and removed', url_path='noise'),
    st.Page(federated_page, title='Federated results (Flower)', url_path='federated'),
    st.Page(privacy_page, title='Privacy and attacks', url_path='privacy'),
    st.Page(uncertainty_page, title='Uncertainty and review', url_path='uncertainty'),
    st.Page(robustness_page, title='Malicious banks', url_path='robustness'),
    st.Page(demo_page, title='Live demo', url_path='demo'),
    st.Page(status_page, title='Experiment status', url_path='status'),
]
PAGE_FUNCS = {'overview': overview, 'data': data_page, 'preprocessing': preprocessing_page, 'models': models_page,
              'imbalance': imbalance_page, 'noise': noise_page, 'federated': federated_page, 'privacy': privacy_page,
              'uncertainty': uncertainty_page, 'robustness': robustness_page, 'demo': demo_page, 'status': status_page}
if os.environ.get('FYP_DASH_PAGE'):            # headless tests render one page directly
    PAGE_FUNCS[os.environ['FYP_DASH_PAGE']]()
else:
    st.sidebar.markdown('**Federated fraud desk**  \nUncertainty-aware differential privacy for five simulated banks')
    st.navigation(pages).run()
