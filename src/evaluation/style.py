"""One figure style for every final-phase chart (matplotlib) and the dashboard (Altair).

Colours follow a validated colour-vision-deficiency-safe categorical order; categories
keep their colour across every chart (a bank or an experiment arm is always the same hue).
Text uses ink colours, never series colours. Grids are solid hairlines. One y-axis per chart.
"""

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
SEQUENTIAL = ['#cde2fb', '#b7d3f6', '#9ec5f4', '#86b6ef', '#6da7ec', '#5598e7', '#3987e5', '#2a78d6',
              '#256abf', '#1c5cab', '#184f95', '#104281', '#0d366b']
DIVERGING = {'neg': '#2a78d6', 'mid': '#f0efec', 'pos': '#e34948'}
STATUS = {'good': '#0ca30c', 'warning': '#fab219', 'serious': '#ec835a', 'critical': '#d03b3b'}
SURFACE, PAGE = '#fcfcfb', '#f9f9f7'
INK, INK2, MUTED = '#0b0b0b', '#52514e', '#898781'
GRID, BASELINE = '#e1e0d9', '#c3c2b7'

# Fixed identities used across the whole project.
CLASS_COLORS = {'legitimate': SERIES[0], 'fraud': SERIES[1]}
BANK_COLORS = {i: SERIES[i] for i in range(5)}
ARM_COLORS = {
    'baseline_dp_fedavg': SERIES[0],     # A
    'component1_only': SERIES[1],        # B
    'component2_only': SERIES[2],        # C
    'full_system': SERIES[3],            # D
    'component2_benign': SERIES[4],      # C2
    'full_system_benign': SERIES[6],     # D2
    'fedavg_nonprivate': MUTED,
    'fedprox_dp': SERIES[5],
}
ARM_LABELS = {
    'baseline_dp_fedavg': 'A  DP-FedAvg (uniform clipping, size weights)',
    'component1_only': 'B  + adaptive clipping (Component 1)',
    'component2_only': 'C  + uncertainty weights (Component 2, as proposed)',
    'full_system': 'D  full system (as proposed)',
    'component2_benign': 'C2 + prevalence-neutral uncertainty weights',
    'full_system_benign': 'D2 full system, corrected',
    'fedavg_nonprivate': 'FedAvg without DP (reference)',
    'fedprox_dp': 'FedProx with DP (reference)',
}
ARM_SHORT = {'baseline_dp_fedavg': 'A', 'component1_only': 'B', 'component2_only': 'C', 'full_system': 'D',
             'component2_benign': 'C2', 'full_system_benign': 'D2', 'fedavg_nonprivate': 'FedAvg (no DP)',
             'fedprox_dp': 'FedProx (DP)'}


def apply():
    plt.rcParams.update({
        'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
        'font.family': ['Segoe UI', 'DejaVu Sans', 'sans-serif'], 'font.size': 10,
        'text.color': INK, 'axes.labelcolor': INK2, 'axes.titlecolor': INK, 'axes.titlesize': 11.5,
        'axes.titleweight': 'semibold', 'axes.titlelocation': 'left', 'axes.titlepad': 10,
        'axes.edgecolor': BASELINE, 'axes.linewidth': 0.8, 'axes.grid': True, 'axes.axisbelow': True,
        'grid.color': GRID, 'grid.linewidth': 0.6, 'grid.linestyle': '-',
        'axes.spines.top': False, 'axes.spines.right': False,
        'xtick.color': MUTED, 'ytick.color': MUTED, 'xtick.labelcolor': INK2, 'ytick.labelcolor': INK2,
        'xtick.major.size': 0, 'ytick.major.size': 0,
        'lines.linewidth': 2.0, 'lines.markersize': 6, 'patch.linewidth': 0,
        'legend.frameon': False, 'legend.fontsize': 9, 'legend.labelcolor': INK2,
        'axes.prop_cycle': matplotlib.cycler(color=SERIES), 'figure.dpi': 110,
    })


def save(fig, path, dpi=160):
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi, bbox_inches='tight')
    plt.close(fig)
    return path


def bar_gap(ax):
    """2px surface gap between adjacent filled bars."""
    for p in ax.patches:
        p.set_edgecolor(SURFACE)
        p.set_linewidth(1.5)


apply()
