"""CASF benchmark figure: training-set comparison for DESPOT / DESPOT-screen.

Design goals
------------
* The comparison of interest is *training set*, so training set is the single
  consistent visual encoding (colour + row label) in every panel, and the two
  scoring functions are separated into labelled row groups.
* All dot/forest panels share one row layout, so the reader can scan one row
  across the whole figure. Row labels appear only in the left column.
* A dashed line marks the CROWN (min.) reference estimate inside each group,
  so "better / worse than CROWN" is readable without comparing numbers.
* Models are compared with src.casf.stats.friedman_nemenyi (Nemenyi post-hoc
  on the Friedman test, blocked on the bootstrap replicates). Two models share
  at least one letter exactly when they are NOT significantly different
  (p > 0.10); a letter marks one maximal set of mutually indistinguishable
  models, so a model can carry several letters.
* Every number on the figure, plus the full test output, is written to CSV.

Outputs (for ``output_path = 'fig/casf.pdf'``)
  fig/casf.pdf, fig/casf.png
  fig/casf_stats.csv      long table: every estimate, CI and CLD letter
  fig/casf_nemenyi.csv    all pairwise Nemenyi p-values
  fig/casf_friedman.csv   Friedman omnibus chi-square per metric
  fig/casf_summary.csv    manuscript-ready "0.60 [0.53, 0.66] a" strings
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import matplotlib.colors as mcolors
from matplotlib.transforms import blended_transform_factory
from scipy import stats as sps

from src.casf.stats import bca_pearson_ci, bca_mean_ci, friedman_nemenyi

# ============================================================================
# Configuration
# ============================================================================

# Training-set codes as they appear in the clean names, e.g. "DESPOT (C-xtal)".
# Order here = row order within each scoring-function group.
TRAINSET_ORDER = ['C', 'C-xtal', 'H', 'P', 'S']
TRAINSET_LABELS = {
    'C': 'CROWN (min.)',
    'C-xtal': 'CROWN (xtal)',
    'H': 'HiQBind',
    'P': 'PDBbind',
    'S': 'SPINDR',
}
# Okabe-Ito hues, validated for CVD separation. Warm = CROWN, cool = external.
TRAINSET_COLORS = {
    'C': '#D55E00',
    'C-xtal': '#E69F00',
    'H': '#0072B2',
    'P': '#56B4E9',
    'S': '#009E73',
}
REFERENCE_SET = 'C'        # training set marked by the dashed reference line

INK = '#1A1A1A'
MUTED = '#6B6B6B'
GRID = '#D9D9D9'

CI_LEVEL = 0.90            # reported by src.casf.stats (bootstrap default 0.90)
NS_ALPHA = 0.10            # Nemenyi p > NS_ALPHA  ->  statistically indistinguishable

# Number of items behind each success rate (CASF-2016 defaults); only
# reported in the 'n' column of the stats CSV.
N_ITEMS = {'docking': 285, 'forward': 57, 'reverse': 285}

# Corner (right side) for the scoring-function label in each funnel sub-panel
FUNNEL_LABEL_CORNER = {'DESPOT': 'upper', 'DESPOT-screen': 'lower'}

GROUP_GAP = 1.7            # vertical gap (in rows) between scoring functions

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 7,
    'axes.titlesize': 8.5,
    'axes.labelsize': 7,
    'xtick.labelsize': 6.5,
    'ytick.labelsize': 7,
    'legend.fontsize': 6.5,
    'axes.linewidth': 0.6,
    'axes.edgecolor': INK,
    'xtick.major.width': 0.6,
    'xtick.major.size': 2.5,
    'xtick.color': INK,
    'ytick.color': INK,
    'pdf.fonttype': 42,    # embed TrueType: editable text, ACS-friendly
    'ps.fonttype': 42,
    'savefig.dpi': 600,
})


# ============================================================================
# Name handling
# ============================================================================

_NAME_RE = re.compile(r'^\s*(.*?)\s*\((.+)\)\s*$')


def _parse_methods(raw_names, clean_names):
    """'DESPOT-screen (C-xtal)' -> scoring_function='DESPOT-screen', ts='C-xtal'."""
    rows = []
    for raw, clean in zip(raw_names, clean_names):
        m = _NAME_RE.match(clean)
        if m is None or m.group(2) not in TRAINSET_LABELS:
            raise ValueError(f"Cannot parse '{clean}' as 'Scoring function (training set)'; "
                             f"known training sets: {list(TRAINSET_LABELS)}")
        rows.append({'key': f'{raw}_score', 'method': clean,
                     'scoring_function': m.group(1), 'training_set': m.group(2),
                     'training_set_label': TRAINSET_LABELS[m.group(2)]})
    meta = pd.DataFrame(rows)
    meta['idx'] = np.arange(len(meta))     # row index into the input arrays
    return meta


# ============================================================================
# Statistics
# ============================================================================

def _maximal_cliques(adj):
    """Bron-Kerbosch over a small boolean adjacency matrix."""
    n = len(adj)
    cliques = []

    def expand(r, p, x):
        if not p and not x:
            cliques.append(sorted(r))
            return
        pivot = max(p | x, key=lambda v: len(p & adj[v]))
        for v in sorted(p - adj[pivot]):
            expand(r | {v}, p & adj[v], x & adj[v])
            p = p - {v}
            x = x | {v}

    expand(set(), set(range(n)), set())
    return cliques


def compact_letters(pairwise, estimates, alpha=NS_ALPHA):
    """Compact letter display over a Nemenyi p-value matrix.

    Two methods share at least one letter exactly when they are NOT
    significantly different (p > alpha). Each letter marks one maximal set of
    mutually indistinguishable methods, so overlapping sets are expected and a
    method can carry several letters. Letters run a, b, c... from the best
    (largest) estimate.
    """
    labels = list(pairwise.index)
    ns = (pairwise.values > alpha)           # True = indistinguishable
    np.fill_diagonal(ns, True)
    adj = [set(np.flatnonzero(row)) - {i} for i, row in enumerate(ns)]
    cliques = _maximal_cliques(adj)
    cliques.sort(key=lambda c: -max(estimates[labels[i]] for i in c))

    letters = {m: '' for m in labels}
    for letter, clique in zip('abcdefghijklmnopqrstuvwxyz', cliques):
        for i in clique:
            letters[labels[i]] += letter
    return letters


def compute_statistics(meta_s, meta_d, score_df, spearman_arr, dock_top_arr,
                       dock_spearman_thresholds, forward_top_arr,
                       reverse_top_arr, ef_arr, n_items):
    """Return (stats_long, comparisons, omnibus, letters). No plotting."""
    y = score_df['logKa'].values
    rows = []

    def add(meta_row, panel, metric, level, est, lo, hi, ci_method, n):
        rows.append({**meta_row[['method', 'scoring_function', 'training_set',
                                 'training_set_label']].to_dict(),
                     'panel': panel, 'metric': metric, 'level': level,
                     'estimate': est, 'ci_low': lo, 'ci_high': hi,
                     'ci_level': CI_LEVEL if np.isfinite(lo) else np.nan,
                     'ci_method': ci_method, 'n': n})

    # Bootstrap distributions per metric, kept for the Friedman-Nemenyi tests.
    boot = {}          # (metric, level) -> {method: {'dist': ...}}
    est = {}           # (metric, level) -> {method: point estimate}

    def record(meta_row, panel, metric, level, res, key, n):
        add(meta_row, panel, metric, level, res[key], res['ci_low'],
            res['ci_high'], 'BCa bootstrap', n)
        boot.setdefault((metric, level), {})[meta_row.method] = {'dist': res['dist']}
        est.setdefault((metric, level), {})[meta_row.method] = res[key]

    # (a) scoring power, (b) ranking power -------------------------------
    for _, m in meta_s.iterrows():
        record(m, 'a', 'scoring_pearson_r', '',
               bca_pearson_ci(score_df[m.key].values, y), 'estimate', len(y))
        sp = spearman_arr[m.idx]
        record(m, 'b', 'ranking_mean_spearman', '', bca_mean_ci(sp), 'mean',
               int(np.isfinite(sp).sum()))

    # (c) docking, (d) forward, (e) reverse success rates ----------------
    for panel, metric, arr, levels, nkey in [
            ('c', 'docking_success', dock_top_arr, ['Top-1', 'Top-2', 'Top-3'], 'docking'),
            ('d', 'forward_screening_success', forward_top_arr, ['Top 2%', 'Top 5%', 'Top 10%'], 'forward'),
            ('e', 'reverse_screening_success', reverse_top_arr, ['Top 2%', 'Top 5%', 'Top 10%'], 'reverse')]:
        n = n_items[nkey]
        for _, m in meta_d.iterrows():
            for j, lev in enumerate(levels):
                add(m, panel, metric, lev, float(arr[m.idx, j]), np.nan, np.nan, '', n)

    # (f) binding funnel ---------------------------------------------------
    thresholds = list(range(2, 2 + dock_spearman_thresholds.shape[1]))
    for _, m in meta_d.iterrows():
        for j, t in enumerate(thresholds):
            add(m, 'f', 'funnel_mean_neg_spearman', f'{t} A',
                float(dock_spearman_thresholds[m.idx, j]), np.nan, np.nan, '', np.nan)

    # (g-i) enrichment factors --------------------------------------------
    for k, (panel, lev) in enumerate(zip('ghi', ['2%', '5%', '10%'])):
        for _, m in meta_d.iterrows():
            ef = ef_arr[m.idx, :, k]
            record(m, panel, 'enrichment_factor', lev, bca_mean_ci(ef), 'mean',
                   int(np.isfinite(ef).sum()))

    # ---------------------------------------- Friedman + Nemenyi comparisons
    # src.casf.stats.friedman_nemenyi blocks on the bootstrap replicates, so
    # only the bootstrapped metrics are tested. Docking and screening success
    # rates are single aggregate rates with no bootstrap distribution.
    omnibus_rows, pair_rows, letters_all = [], [], {}
    for (metric, level), stats_dict in boot.items():
        labels = list(stats_dict)
        pairwise = friedman_nemenyi(stats_dict)
        letters = compact_letters(pairwise, est[(metric, level)], alpha=NS_ALPHA)
        for m in labels:
            letters_all[(metric, level, m)] = letters[m]

        X = np.vstack([stats_dict[m]['dist'] for m in labels])     # [S, N]
        chi2, p_omni = sps.friedmanchisquare(*X)
        omnibus_rows.append({
            'metric': metric, 'level': level, 'friedman_chi2': chi2,
            'df': len(labels) - 1, 'p_value': p_omni, 'n_methods': len(labels),
            'n_bootstrap_blocks': X.shape[1], 'alpha': NS_ALPHA})

        for i, a in enumerate(labels):
            for b in labels[i + 1:]:
                pv = float(pairwise.loc[a, b])
                pair_rows.append({
                    'metric': metric, 'level': level, 'method_a': a,
                    'method_b': b, 'estimate_a': est[(metric, level)][a],
                    'estimate_b': est[(metric, level)][b],
                    'difference': est[(metric, level)][a] - est[(metric, level)][b],
                    'p_nemenyi': pv, 'indistinguishable': bool(pv > NS_ALPHA)})

    stats_long = pd.DataFrame(rows)
    stats_long['cld_group'] = [
        letters_all.get((r.metric, r.level, r.method), '')
        for r in stats_long.itertuples()]
    stats_long = stats_long[[
        'panel', 'metric', 'level', 'scoring_function', 'training_set',
        'training_set_label', 'method', 'estimate', 'ci_low', 'ci_high',
        'ci_level', 'ci_method', 'cld_group', 'n']]
    comparisons = pd.DataFrame(pair_rows)
    omnibus = pd.DataFrame(omnibus_rows)
    return stats_long, comparisons, omnibus, letters_all


def summary_table(stats_long, decimals=2):
    """Wide, manuscript-ready table: one row per method, 'est [lo, hi]' cells."""
    df = stats_long[stats_long.panel != 'f'].copy()
    fmt = f'{{:.{decimals}f}}'

    def cell(r):
        s = fmt.format(r.estimate)
        if np.isfinite(r.ci_low):
            s += f' [{fmt.format(r.ci_low)}, {fmt.format(r.ci_high)}]'
        if getattr(r, 'cld_group', ''):
            s += f' {r.cld_group}'
        return s

    df['value'] = df.apply(cell, axis=1)
    df['column'] = df.metric + np.where(df.level != '', ' @ ' + df.level, '')
    col_order = list(dict.fromkeys(df.column))
    wide = df.pivot_table(index=['scoring_function', 'training_set_label'],
                          columns='column', values='value', aggfunc='first',
                          sort=False)
    return wide[col_order].reset_index()


# ============================================================================
# Plot helpers
# ============================================================================

def _row_layout(meta):
    """y position per (scoring_function, training_set) + group header positions."""
    pos, headers = {}, {}
    y = 0.0
    for sf in meta.scoring_function.drop_duplicates():
        present = set(meta.loc[meta.scoring_function == sf, 'training_set'])
        ts_list = [t for t in TRAINSET_ORDER if t in present]
        headers[sf] = (y - 1.0, y, y + len(ts_list) - 1)   # header, first, last
        for j, ts in enumerate(ts_list):
            pos[(sf, ts)] = y + j
        y += len(ts_list) + GROUP_GAP
    ylim = (y - GROUP_GAP - 1 + 0.6, -1.6)                 # inverted
    return pos, headers, ylim


def _style_dot_axis(ax, layout, xlabel, show_labels):
    pos, headers, ylim = layout
    ax.set_ylim(*ylim)
    ax.set_yticks(list(pos.values()))
    ax.set_yticklabels([TRAINSET_LABELS[ts] for (_, ts) in pos] if show_labels else [])
    ax.tick_params(axis='y', length=0, pad=3)
    if show_labels:
        tr = blended_transform_factory(ax.transAxes, ax.transData)
        for sf, (yh, _, _) in headers.items():
            ax.text(-0.035, yh, sf, transform=tr, ha='right', va='center',
                    fontweight='bold', fontsize=7.5, color=INK)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x', color=GRID, lw=0.5, ls='-')
    ax.set_xlabel(xlabel)


def _reference_lines(ax, layout, est_by_key):
    """Dashed line at the reference training set's estimate within each group."""
    _, headers, _ = layout
    for sf, (_, y0, y1) in headers.items():
        x = est_by_key.get((sf, REFERENCE_SET))
        if x is not None:
            ax.plot([x, x], [y0 - 0.5, y1 + 0.5], color=TRAINSET_COLORS[REFERENCE_SET],
                    lw=0.7, ls=(0, (2.5, 2)), alpha=0.8, zorder=1)


_LABEL_BOX = dict(boxstyle='square,pad=0.08', fc='white', ec='none')


def _label_pad(ax):
    lo, hi = ax.get_xlim()
    return 0.02 * (hi - lo)


def plot_forest(ax, df, layout, xlabel, xlim, show_labels=True, decimals=2):
    """Point estimate + CI per row, coloured by training set. The compact
    letter display (cld_group) is printed after each value."""
    pos = layout[0]
    ax.set_xlim(*xlim)
    pad = _label_pad(ax)
    est = {}
    for r in df.itertuples():
        key = (r.scoring_function, r.training_set)
        if key not in pos:
            continue
        y, c = pos[key], TRAINSET_COLORS[r.training_set]
        est[key] = r.estimate
        ax.plot([r.ci_low, r.ci_high], [y, y], color=c, lw=2.4, alpha=0.45,
                solid_capstyle='round', zorder=3)
        ax.plot(r.estimate, y, 'o', ms=4, mfc=c, mec=INK, mew=0.5, zorder=4)
        cld = getattr(r, 'cld_group', '') or ''
        txt = ax.text(r.ci_high + pad, y, f'{r.estimate:.{decimals}f}',
                      va='center', ha='left', fontsize=6, color=INK, zorder=5,
                      bbox=_LABEL_BOX)
        if cld:
            ax.annotate(cld, xycoords=txt, xy=(1, 0), xytext=(3, 0),
                        textcoords='offset points', va='bottom', ha='left',
                        fontsize=6, style='italic', color=MUTED, zorder=5)
    _reference_lines(ax, layout, est)
    _style_dot_axis(ax, layout, xlabel, show_labels)


def _tint(color, amount):
    """Blend a colour toward white; amount=0 -> original, 1 -> white."""
    rgb = np.array(mcolors.to_rgb(color))
    return tuple(rgb + (1 - rgb) * amount)


BAR_TINTS = (0.0, 0.45, 0.75)   # strictest -> loosest cutoff


def plot_bars(ax, df, layout, levels, xlabel, show_labels=True):
    """Nested success-rate bars (strict <= middle <= loose), drawn loosest
    first so all three read as one bar. Hue = training set, tint = cutoff."""
    pos = layout[0]
    ax.set_xlim(0, 1.12)
    ax.set_xticks(np.linspace(0, 1, 6))
    pad = _label_pad(ax)
    for (sf, ts), g in df.groupby(['scoring_function', 'training_set'], sort=False):
        if (sf, ts) not in pos:
            continue
        vals = g.set_index('level').loc[levels, 'estimate'].values
        y, c = pos[(sf, ts)], TRAINSET_COLORS[ts]
        for v, tint in zip(vals[::-1], BAR_TINTS[::-1]):
            ax.barh(y, v, height=0.72, color=_tint(c, tint), edgecolor='white',
                    linewidth=0.5, zorder=3)
        ax.text(vals.max() + pad, y, f'{vals.max():.2f}', va='center',
                ha='left', fontsize=6, color=INK, zorder=5)
    _style_dot_axis(ax, layout, xlabel, show_labels)
    ax.spines['left'].set_visible(True)
    # Cutoff key in neutral grey, centred in the gap between the two groups
    _, headers, _ = layout
    firsts = sorted(y0 for (_, y0, _) in headers.values())
    lasts = sorted(y1 for (_, _, y1) in headers.values())
    handles = [Patch(facecolor=_tint(MUTED, t), edgecolor='none') for t in BAR_TINTS]
    if len(firsts) > 1:
        ax.legend(handles, levels, loc='center right', ncol=3, frameon=False,
                  bbox_to_anchor=(1.0, (lasts[0] + firsts[1]) / 2),
                  bbox_transform=blended_transform_factory(ax.transAxes, ax.transData),
                  handlelength=1.0, handleheight=0.8, handletextpad=0.3,
                  columnspacing=0.8, borderpad=0, fontsize=6)


def plot_funnel(axes, df, scoring_functions):
    """One small line chart per scoring function, shared y scale."""
    ymin, ymax = df.estimate.min(), df.estimate.max()
    span = ymax - ymin
    for ax, sf in zip(axes, scoring_functions):
        sub = df[df.scoring_function == sf]
        for ts in TRAINSET_ORDER:
            g = sub[sub.training_set == ts]
            if g.empty:
                continue
            x = g.level.str.replace(' A', '').astype(float)
            ax.plot(x, g.estimate, '-o', color=TRAINSET_COLORS[ts], lw=1.2,
                    ms=2.2, mew=0, zorder=3 if ts in ('C', 'C-xtal') else 2)
        ax.set_ylim(ymin - 0.08 * span, ymax + 0.08 * span)
        ax.set_xlim(1.6, 10.4)
        ax.set_xticks(range(2, 11, 2))
        corner = FUNNEL_LABEL_CORNER.get(sf, 'upper')
        ax.text(0.98, 0.95 if corner == 'upper' else 0.05, sf,
                transform=ax.transAxes, ha='right',
                va='top' if corner == 'upper' else 'bottom',
                fontsize=6.5, fontweight='bold', color=INK, zorder=6,
                bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none', alpha=0.85))
        ax.grid(axis='y', color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        for side in ('top', 'right'):
            ax.spines[side].set_visible(False)
        ax.tick_params(axis='y', labelsize=6.5, length=2.5, width=0.6)
    axes[0].tick_params(axis='x', labelbottom=False)
    axes[-1].set_xlabel('RMSD threshold (Å)')


def _title(ax, letter, text):
    ax.set_title(f'({letter}) {text}', loc='left', fontweight='bold',
                 fontsize=8.5, pad=4)


def _nice_xlim(df, lo=0.0, label_room=0.22):
    """Axis from 0 to the largest CI bound, plus room for the value labels."""
    hi = df.ci_high.max()
    return lo, hi + label_room * (hi - lo)


# ============================================================================
# Main entry point
# ============================================================================

def generate_combined_figure(output_path, score_name_list, score_name_list_clean,
                             score_df, spearman_arr, dock_name_list,
                             dock_name_list_clean, dock_top_arr,
                             dock_spearman_thresholds, forward_top_arr,
                             reverse_top_arr, ef_arr, n_items=None):
    """Compute statistics, write CSVs, and draw the combined CASF figure.

    Arguments are as before. Clean names must look like
    'Scoring function (training-set code)', e.g. 'DESPOT-screen (C-xtal)'.
    Returns dict of DataFrames: stats, comparisons, summary.
    """
    n_items = {**N_ITEMS, **(n_items or {})}
    out = Path(output_path)
    stem = out.with_suffix('')

    meta_s = _parse_methods(score_name_list, score_name_list_clean)
    meta_d = _parse_methods(dock_name_list, dock_name_list_clean)

    print('Computing statistics...')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', category=sps.DegenerateDataWarning)
        stats_long, comparisons, omnibus, _ = compute_statistics(
            meta_s, meta_d, score_df, spearman_arr, dock_top_arr,
            dock_spearman_thresholds, forward_top_arr, reverse_top_arr, ef_arr,
            n_items)
    summary = summary_table(stats_long)

    stats_long.to_csv(f'{stem}_stats.csv', index=False, float_format='%.6g')
    comparisons.to_csv(f'{stem}_nemenyi.csv', index=False, float_format='%.6g')
    omnibus.to_csv(f'{stem}_friedman.csv', index=False, float_format='%.6g')
    summary.to_csv(f'{stem}_summary.csv', index=False)
    print(f'Statistics written to {stem}_stats.csv, _nemenyi.csv, '
          f'_friedman.csv, _summary.csv')

    def panel(p):
        return stats_long[stats_long.panel == p]

    # ------------------------------------------------------------ layout
    print('Creating figure...')
    lay_s, lay_d = _row_layout(meta_s), _row_layout(meta_d)
    fig = plt.figure(figsize=(7.0, 7.9))
    gs = gridspec.GridSpec(3, 3, figure=fig, left=0.165, right=0.985,
                           top=0.915, bottom=0.06, wspace=0.30, hspace=0.50)
    ax_a, ax_b, ax_c = (fig.add_subplot(gs[0, j]) for j in range(3))
    ax_d, ax_e = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    gs_f = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 2], hspace=0.12)
    ax_f = [fig.add_subplot(gs_f[0])]
    ax_f.append(fig.add_subplot(gs_f[1], sharex=ax_f[0]))
    ax_g, ax_h, ax_i = (fig.add_subplot(gs[2, j]) for j in range(3))

    ci_txt = f'{int(CI_LEVEL * 100)}% CI'

    # (a) scoring, (b) ranking
    plot_forest(ax_a, panel('a'), lay_s, f'Pearson r ({ci_txt})',
                _nice_xlim(panel('a')))
    _title(ax_a, 'a', 'Scoring power')
    plot_forest(ax_b, panel('b'), lay_s, f'Mean Spearman ρ ({ci_txt})',
                _nice_xlim(panel('b')), show_labels=False)
    _title(ax_b, 'b', 'Ranking power')

    # (c) docking, (d) forward, (e) reverse
    plot_bars(ax_c, panel('c'), lay_d, ['Top-1', 'Top-2', 'Top-3'],
              'Success rate', show_labels=False)
    _title(ax_c, 'c', 'Docking power')
    plot_bars(ax_d, panel('d'), lay_d, ['Top 2%', 'Top 5%', 'Top 10%'],
              'Success rate', show_labels=True)
    _title(ax_d, 'd', 'Forward screening')
    plot_bars(ax_e, panel('e'), lay_d, ['Top 2%', 'Top 5%', 'Top 10%'],
              'Success rate', show_labels=False)
    _title(ax_e, 'e', 'Reverse screening')

    # (f) binding funnel
    plot_funnel(ax_f, panel('f'), list(meta_d.scoring_function.drop_duplicates()))
    _title(ax_f[0], 'f', 'Binding funnel')
    ax_f[1].set_ylabel('Mean −ρ(RMSD, score)')
    ax_f[1].yaxis.set_label_coords(-0.17, 1.06)

    # (g-i) enrichment factors
    for ax, letter, lev, show in zip((ax_g, ax_h, ax_i), 'ghi',
                                     ['2%', '5%', '10%'], (True, False, False)):
        df = panel(letter)
        plot_forest(ax, df, lay_d, f'Mean EF ({ci_txt})', _nice_xlim(df),
                    show_labels=show)
        _title(ax, letter, f'Enrichment factor, top {lev}')

    # Shared training-set legend
    handles = [Line2D([], [], marker='o', ls='-', lw=2.4, ms=4,
                      color=TRAINSET_COLORS[t], mfc=TRAINSET_COLORS[t], mec=INK,
                      mew=0.5, alpha=1.0) for t in TRAINSET_ORDER]
    fig.legend(handles, [TRAINSET_LABELS[t] for t in TRAINSET_ORDER],
               loc='center left', bbox_to_anchor=(0.175, 0.972), ncol=5,
               frameon=False, fontsize=7, handlelength=1.6, columnspacing=1.4,
               handletextpad=0.5)
    fig.text(0.175, 0.972, 'Training set', ha='right', va='center',
             fontweight='bold', fontsize=7.5)

    # ---------------------------------------------------------------- save
    fig.savefig(out, bbox_inches='tight', facecolor='white')
    png = out.with_suffix('.png')
    fig.savefig(png, bbox_inches='tight', facecolor='white')

    tif = out.with_suffix('.tif')
    fig.savefig(tif, dpi=300, bbox_inches='tight', facecolor='white', format='tiff')

    print(f'Figure saved to {out} and {png}')
    plt.close(fig)

    return {'stats': stats_long, 'nemenyi': comparisons, 'friedman': omnibus,
            'summary': summary}
