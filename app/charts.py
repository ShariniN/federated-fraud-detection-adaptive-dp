"""Altair chart helpers: validated categorical palette, fixed colour per arm and per bank, hover tooltips."""
import altair as alt
import pandas as pd

SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
MUTED = '#898781'
ARM_SHORT = {'baseline_dp_fedavg': 'A  DP-FedAvg', 'component1_only': 'B  + adaptive clipping',
             'component2_only': 'C  + uncertainty weights', 'full_system': 'D  full system',
             'component2_benign': 'C2 + prevalence-neutral weights', 'full_system_benign': 'D2 full system, corrected',
             'fedavg_nonprivate': 'FedAvg without DP', 'fedprox_dp': 'FedProx with DP'}
ARM_COLOR = {'baseline_dp_fedavg': SERIES[0], 'component1_only': SERIES[1], 'component2_only': SERIES[2],
             'full_system': SERIES[3], 'component2_benign': SERIES[4], 'full_system_benign': SERIES[6],
             'fedavg_nonprivate': MUTED, 'fedprox_dp': SERIES[5]}
BANK_COLOR = {i: SERIES[i] for i in range(5)}


def arm_scale(arms):
    arms = [a for a in ARM_SHORT if a in set(arms)]
    return alt.Scale(domain=[ARM_SHORT[a] for a in arms], range=[ARM_COLOR[a] for a in arms])


def bank_scale(banks):
    banks = sorted(set(int(b) for b in banks))
    return alt.Scale(domain=[f'Bank {b}' for b in banks], range=[BANK_COLOR[b] for b in banks])


def style(chart, height=320):
    return (chart.properties(height=height, background='transparent')
            .configure_view(stroke=None)
            .configure_axis(labelColor='#52514e', titleColor='#52514e', gridColor='#e1e0d9', gridWidth=0.6,
                            domainColor='#c3c2b7', tickSize=0, labelFont='IBM Plex Sans', titleFont='IBM Plex Sans',
                            titleFontWeight='normal', labelFontSize=11, titleFontSize=11.5, labelLimit=320)
            .configure_legend(labelColor='#52514e', titleColor='#52514e', labelFont='IBM Plex Sans',
                              titleFont='IBM Plex Sans', titleFontWeight='normal', orient='bottom', columns=3,
                              symbolStrokeWidth=2)
            .configure_title(font='IBM Plex Sans Condensed', fontSize=14, fontWeight=600, color='#1b2433', anchor='start'))


def convergence(df, title, y_title='validation average precision'):
    """df: arm, seed, round, value -> mean line per arm + band of +/- 1 sd across seeds."""
    if df is None or df.empty:
        return None
    g = df.groupby(['arm', 'round'])['value'].agg(['mean', 'std', 'count']).reset_index()
    g['std'] = g['std'].fillna(0.0)
    g['lo'], g['hi'] = g['mean'] - g['std'], g['mean'] + g['std']
    g['label'] = g['arm'].map(ARM_SHORT)
    sc = arm_scale(g['arm'].unique())
    base = alt.Chart(g).encode(x=alt.X('round:Q', title='federated round', axis=alt.Axis(tickMinStep=1)))
    band = base.mark_area(opacity=0.14).encode(y='lo:Q', y2='hi:Q', color=alt.Color('label:N', scale=sc, title=None))
    hover = alt.selection_point(fields=['round'], nearest=True, on='pointerover', empty=False)
    line = base.mark_line(strokeWidth=2).encode(
        y=alt.Y('mean:Q', title=y_title, scale=alt.Scale(zero=False)),
        color=alt.Color('label:N', scale=sc, title=None))
    points = base.mark_point(size=60, filled=True, opacity=0).encode(
        y='mean:Q', color=alt.Color('label:N', scale=sc, title=None)).add_params(hover)
    rule = base.mark_rule(color='#c3c2b7').encode(
        tooltip=[alt.Tooltip('round:Q')] + [alt.Tooltip('label:N', title='arm'), alt.Tooltip('mean:Q', format='.4f'),
                                            alt.Tooltip('std:Q', title='sd', format='.4f'), alt.Tooltip('count:Q', title='seeds')]
    ).transform_filter(hover)
    shown = base.mark_point(size=60, filled=True).encode(
        y='mean:Q', color=alt.Color('label:N', scale=sc, title=None),
        tooltip=['label:N', 'round:Q', alt.Tooltip('mean:Q', format='.4f'), alt.Tooltip('std:Q', title='sd', format='.4f')]
    ).transform_filter(hover)
    return style(alt.layer(band, line, points, rule, shown).properties(title=title), height=340)


def bars(df, x, y, color=None, title='', x_title=None, y_title=None, err=None, horizontal=True, scale=None,
         tooltip=None, height=None, fmt='.4f'):
    """Bar chart with optional sd whiskers; one colour per category from the supplied scale."""
    if df is None or df.empty:
        return None
    df = df.copy()
    enc_val = alt.X(f'{x}:Q', title=x_title) if horizontal else alt.Y(f'{y}:Q', title=y_title)
    enc_cat = alt.Y(f'{y}:N', title=y_title, sort=None) if horizontal else alt.X(f'{x}:N', title=x_title, sort=None)
    col = alt.Color(f'{color}:N', scale=scale, legend=None) if color else alt.value(SERIES[0])
    tip = tooltip or [alt.Tooltip(f'{y}:N' if horizontal else f'{x}:N'),
                      alt.Tooltip(f'{x}:Q' if horizontal else f'{y}:Q', format=fmt)]
    chart = alt.Chart(df).mark_bar(cornerRadiusEnd=4, size=18 if horizontal else 26).encode(
        **({'x': enc_val, 'y': enc_cat} if horizontal else {'x': enc_cat, 'y': enc_val}), color=col, tooltip=tip)
    layers = [chart]
    if err:
        val = x if horizontal else y
        df['lo'], df['hi'] = df[val] - df[err], df[val] + df[err]
        e = alt.Chart(df).mark_rule(color='#52514e', strokeWidth=1.2).encode(
            **({'x': 'lo:Q', 'x2': 'hi:Q', 'y': alt.Y(f'{y}:N', sort=None)} if horizontal
               else {'y': 'lo:Q', 'y2': 'hi:Q', 'x': alt.X(f'{x}:N', sort=None)}))
        layers.append(e)
    h = height or (max(160, 34 * len(df) + 40) if horizontal else 320)
    return style(alt.layer(*layers).properties(title=title), height=h)


def lines(df, x, y, color, title, x_title, y_title, scale=None, height=320, point=True, fmt='.4f', zero=False):
    if df is None or df.empty:
        return None
    sc = scale or alt.Scale(range=SERIES)
    base = alt.Chart(df).encode(x=alt.X(f'{x}:Q', title=x_title),
                                y=alt.Y(f'{y}:Q', title=y_title, scale=alt.Scale(zero=zero)),
                                color=alt.Color(f'{color}:N', scale=sc, title=None),
                                tooltip=[alt.Tooltip(f'{color}:N'), alt.Tooltip(f'{x}:Q'), alt.Tooltip(f'{y}:Q', format=fmt)])
    layer = base.mark_line(strokeWidth=2)
    if point:
        layer = layer + base.mark_point(size=70, filled=True, stroke='#fcfcfb', strokeWidth=1.5)
    return style(layer.properties(title=title), height=height)


def stacked_share(df, cat, part, value, title, colors):
    """Horizontal 100% bars (e.g. auto-approve / auto-block / human review)."""
    if df is None or df.empty:
        return None
    order = list(colors)
    return style(alt.Chart(df).mark_bar(size=20, stroke='#fcfcfb', strokeWidth=2).encode(
        x=alt.X(f'{value}:Q', stack='normalize', title='share of hold-out transactions', axis=alt.Axis(format='%')),
        y=alt.Y(f'{cat}:N', title=None, sort=None),
        color=alt.Color(f'{part}:N', scale=alt.Scale(domain=order, range=[colors[k] for k in order]), title=None),
        order=alt.Order('order:Q'),
        tooltip=[f'{cat}:N', f'{part}:N', alt.Tooltip(f'{value}:Q', format='.2%')]).properties(title=title),
        height=max(140, 36 * df[cat].nunique() + 60))
