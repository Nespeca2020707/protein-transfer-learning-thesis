import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / 'data' / 'reference'
OUT = ROOT / 'outputs' / 'figures'
CELLS = ['allo_mcsa', 'allo_ss3', 'mcsa_ss3', 'melt_ss3', 'aav_melt', 'aav_ss3']
COLORS = {1: '#8c8c8c', 2: '#4477aa', 3: '#228833', 4: '#ee9933', 5: '#aa3377'}
plt.rcParams.update({'font.size': 14, 'axes.titlesize': 16, 'axes.labelsize': 14, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 13, 'figure.titlesize': 18})

def boxes(ax, values, labels, colors, positions=None):
    if positions is None:
        positions = list(range(1, len(labels) + 1))
    for pos, vals, color in zip(positions, values, colors):
        vals = np.asarray(vals)
        if len(vals) > 1:
            result = ax.boxplot([vals], positions=[pos], widths=0.45, patch_artist=True, showfliers=False, medianprops={'color': 'black'})
            result['boxes'][0].set(facecolor=color, alpha=0.3)
        jitter = np.linspace(-0.065, 0.065, len(vals)) if len(vals) > 1 else [0]
        ax.scatter(pos + np.asarray(jitter), vals, color=color, s=28, zorder=3)
    ax.set_xticks(positions, labels)
    ax.grid(axis='y', alpha=0.2)

def save(fig, dest):
    for ax in fig.axes:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    fig.tight_layout()
    fig.savefig(dest.with_suffix('.pdf'), bbox_inches='tight', metadata={'CreationDate': None})
    plt.close(fig)

def make_cell(runs, shuffled, probes, cell):
    directory = OUT / cell
    directory.mkdir(parents=True, exist_ok=True)
    run = runs[runs.cell == cell]
    label = run.label.iloc[0].replace('allostery', 'Allostery').replace('<-', '←')
    metric = 'Spearman' if run.metric.iloc[0].lower() == 'spearman' else run.metric.iloc[0].upper()
    unit_name = 'fold' if run.fold.nunique() > 1 else 'seed'
    shuf = shuffled[shuffled.cell == cell]
    sse = probes[probes.cell == cell]
    for side, conditions, basename in [('frozen', [1, 2, 4], '01_feature_extraction'), ('warm', [3, 5], '02_sequential_fine_tuning')]:
        fig, axes = plt.subplots(1, 3 if side == 'frozen' else 2, figsize=(14, 4.7) if side == 'frozen' else (10, 4.7), gridspec_kw={'width_ratios': [1, 1, 1.25]} if side == 'frozen' else None)
        values = [run[(run.condition == c) & (run.fraction == '100pct')].sort_values(['fold', 'seed']).value for c in conditions]
        compact = side == 'warm' and max((len(value) for value in values)) == 1
        main_positions = [0.85, 1.15] if compact else None
        boxes(axes[0], values, [f'C{c}' for c in conditions], [COLORS[c] for c in conditions], positions=main_positions)
        if compact:
            axes[0].set_xlim(0.5, 1.5)
        axes[0].set_title('Main conditions, 100% of X')
        row = shuf[shuf.side == side].iloc[0]
        control_positions = [0.75, 1, 1.25] if compact else list(range(3))
        axes[1].scatter(control_positions, [row.baseline, row.shuffled, row.transfer], color=[COLORS[conditions[-2]], '#777777', COLORS[conditions[-1]]], s=65)
        axes[1].set_xticks(control_positions, [row.baseline_condition.replace('cond', 'C'), 'Shuffled\n$Y$ labels', row.transfer_condition.replace('cond', 'C')])
        if compact:
            axes[1].set_xlim(0.5, 1.5)
        axes[1].set_title('Shuffled-label control')
        axes[1].grid(axis='y', alpha=0.2)
        if side == 'frozen':
            boxes(axes[2], [sse[sse.arm == arm].sort_values('split').value for arm in 'ABCD'], ['A\nembedding\npretrained', 'B\nembedding +\npredictions $Y$', 'C\nembedding\nadapted to $Y$', 'D\npredictions\n$Y$'], ['#4477aa', '#66ccee', '#ee9933', '#999999'])
            axes[2].tick_params(axis='x', labelsize=10)
            axes[2].set_title('Transfer through donor predictions\nSSE control')
        displayed = [float(v) for group in values for v in group]
        displayed += [row.baseline, row.shuffled, row.transfer]
        if side == 'frozen':
            displayed += sse.value.tolist()
        for ax in axes:
            ax.set_ylabel(metric)
            ax.set_ylim(min(0, min(displayed) - 0.03), min(1, max(0.1, max(displayed) * 1.16)))
        fig.suptitle(label + (', feature extraction' if side == 'frozen' else ', sequential fine tuning'))
        save(fig, directory / basename)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fractions = ['20pct', '50pct', '100pct']
    percentages = [20, 50, 100]
    performances = {condition: [run[(run.condition == condition) & (run.fraction == fraction)].groupby(unit_name).value.mean() for fraction in fractions] for condition in (3, 5)}
    replicated = max((len(u) for units in performances.values() for u in units)) > 1
    for condition, units in performances.items():
        axes[0].errorbar(percentages, [u.mean() for u in units], yerr=[u.std() for u in units] if replicated else None, marker='o', capsize=4, color=COLORS[condition], label=f'C{condition}')
    axes[0].set_title('Performance: mean ± SD' if replicated else 'Performance')
    axes[0].set_ylabel(metric)
    axes[0].legend()
    differences = []
    for fraction, pct in zip(fractions, percentages):
        part = run[run.fraction == fraction]
        paired = part[part.condition == 3].merge(part[part.condition == 5], on=['fold', 'seed'], suffixes=('_b', '_t'), validate='one_to_one')
        if len(paired) != len(part[part.condition == 3]) or len(paired) != len(part[part.condition == 5]):
            raise ValueError(f'Incomplete pairing: {cell}, {fraction}')
        paired['delta'] = paired.value_t - paired.value_b
        delta = paired.groupby(unit_name).delta.mean()
        differences.append(delta)
        if replicated:
            axes[1].scatter(pct + np.linspace(-1.5, 1.5, len(delta)), delta, color='#555555', s=24, zorder=3)
    axes[1].errorbar(percentages, [d.mean() for d in differences], yerr=[d.std() for d in differences] if replicated else None, marker='o', capsize=4, color=COLORS[5], label='Mean ± SD' if replicated else None)
    axes[1].axhline(0, color='black', linewidth=1)
    if replicated:
        axes[1].set_title('Gain C5−C3: mean ± SD')
        axes[1].legend()
    else:
        axes[1].set_title('Gain C5−C3')
    axes[1].set_ylabel('Delta ' + metric)
    for ax in axes:
        ax.set_xticks(percentages)
        ax.set_xlabel('Training data from X (%)')
        ax.grid(alpha=0.2)
    fig.suptitle(label + ', data scarcity')
    save(fig, directory / '03_data_scarcity')

def main():
    selected = parse_cells()
    runs = pd.read_csv(SOURCE / 'performance_tutte_le_run.csv')
    shuffled = pd.read_csv(SOURCE / 'B2_y_shuffled_sintesi.csv')
    probes = pd.read_csv(SOURCE / 'B2_sse_tutte_le_righe.csv')
    if len(runs) != 342 or len(shuffled) != 12 or len(probes) != 72:
        raise ValueError('Conteggi delle fonti inattesi')
    if runs.duplicated(['cell', 'condition', 'fraction', 'fold', 'seed']).any():
        raise ValueError('Run duplicate')
    for cell in selected:
        make_cell(runs, shuffled, probes, cell)
    print(f'Rigenerate {3 * len(selected)} figure PDF con statistiche descrittive.')
