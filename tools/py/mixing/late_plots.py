"""Matched tree traces, every-batch logs and exploratory topology contrasts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator

plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['ps.fonttype'] = 42
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams.update({"font.size": 9, "text.color": "#172D45", "axes.labelcolor": "#172D45",
                     "xtick.color": "#486178", "ytick.color": "#486178", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#BFCED9", "axes.linewidth": .55,
                     "axes.formatter.useoffset": False, "svg.hashsalt": "delphy-b"})

BLUE, TEAL, RED, DARK = '#375D87', '#007D79', '#BB471E', '#172D45'


def frame(title, detail, page):
    fig = plt.figure(figsize=(11.7, 8.3))
    fig.text(.057, .946, title, size=18, weight='bold')
    fig.text(.058, .914, detail, size=10, color='#486178')
    fig.text(.94, .952, f'chrY     /     {page:02d}', ha='right', color=BLUE, weight='bold')
    fig.text(.057, .027, 'Delphy  2a2e037     /     Single thread per chain     /     Retained states 45,010,980 to 150,036,600',
             color='#486178')
    return fig


def traces(df, specs, title, subtitle, page):
    fig = frame(title, subtitle, page)
    axes = fig.subplots(7, len(specs), sharex=True, sharey='col')
    fig.subplots_adjust(left=.102, right=.96, bottom=.106, top=.846, wspace=.28, hspace=.31)
    for i, (seed, s) in enumerate(df.groupby('seed')):
        color = {4: TEAL, 6: RED}.get(seed, BLUE)
        for j, (key, label, factor) in enumerate(specs):
            ax = axes[i, j]
            y = s[key]*factor
            ax.plot(s.state/1e6, y, lw=.43, color=color)
            ax.axhline(y.mean(), ls=(0, (4, 3)), lw=.72, color=DARK)
            ax.set_xlim(45, 150.1)
            ax.set_xticks([50, 75, 100, 125, 150])
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=page == 1))
            ax.tick_params(labelsize=8, length=2, pad=3)
            if not i:
                ax.set_title(label, weight='bold', pad=10, size=11, color=DARK)
            if not j:
                ax.text(-.22 if page == 2 else -.2, .5, f'S{seed}', weight='bold',
                        color=color, transform=ax.transAxes, va='center', ha='right', size=11)
    fig.text(.53, .06, 'State (millions of steps)', ha='center')
    return fig


def matrix(ax, data, labels, title, fmt):
    a = np.array(data, dtype=float)
    lo, hi = min(0, a.min()) if fmt == '.2f' else a.min(), max(a.max(), .01)
    if fmt == '.2f':
        hi = 1.
    palette = LinearSegmentedColormap.from_list("bluegreen", ['#F4F8FA', '#98D1CC', '#08666B'])
    ax.pcolormesh(a, cmap=palette, vmin=lo, vmax=hi, edgecolors='white', linewidth=1.8)
    ax.set_xticks(np.arange(7)+.5, [f'S{i}' for i in range(1, 8)])
    ax.set_yticks(np.arange(len(a))+.5, labels)
    ax.invert_yaxis()
    for i, line in enumerate(a):
        for j, v in enumerate(line):
            ax.text(j+.5, i+.5, format(v, fmt), ha='center', va='center',
                    color='white' if v > lo+.7*(hi-lo) else DARK, size=9)
    ax.set_title(title, size=11, pad=12, weight='bold', color=DARK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.tick_params(length=0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tables", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--splits", type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=False)
    def read(name):
        return pd.read_table(a.tables / f"{name}.tsv")
    with PdfPages(a.out/'traces.pdf') as pdf:
        def save(fig, name):
            pdf.savefig(fig)
            fig.savefig(a.out/(name+'.svg'))
            plt.close(fig)
        save(traces(read('tree_traces'), [('numMuts', 'M  /  non-root events', 1),
             ('S', 'S  /  Fitch minimum', 1), ('excess', 'E  /  additional events', 1),
             ('appendedEvents', 'Appended constant events', 1)], 'Mutation histories at the same tree states',
             '360 trees per chain, 291,900 steps apart. Dashed lines show chain means. Each column uses a common scale.', 1),
             'events')
        save(traces(read('batch_traces'), [('clock.rate', 'Clock (per 10⁹ sites per yr)', 1e9),
             ('rootHeight', 'Calendar root height (kyr)', .001), ('calAge(NO)', 'NO (kyr before 2020)', .001),
             ('calAge(GT)', 'GT (kyr before 2020)', .001)], 'Clock and age trajectories',
             '2,519 logs per chain, 41,700 steps apart. Calibration ages use 365 days per year. Dashed lines show chain means.', 2),
             'ages')
        fig = frame("Non-mandatory clades and topology distances",
                    "Exploratory clades selected for large frequency differences. NO and GT are excluded. Each chain contributes 360 trees.", 3)
        subset = read('selected')
        subset = subset.loc[subset.period == 'retained']
        labels = [f'{r.label}  ({r.size})' for r in subset.itertuples()]
        matrix(fig.add_axes([.117, .53, .345, .295]), subset[[f'p{i}' for i in range(1,8)]], labels,
               'Clade frequency   /   size in parentheses', '.2f')
        matrix(fig.add_axes([.568, .53, .345, .295]), subset[[f'changes{i}' for i in range(1,8)]], labels,
               'Observed switches   /   359 intervals', '.0f')
        rf = np.zeros((7, 7))
        for row in read('rf_pairs').itertuples():
            rf[row.seedA-1, row.seedB-1] = rf[row.seedB-1, row.seedA-1] = row.RF
        matrix(fig.add_axes([.117, .112, .345, .295]), rf, [f'S{i}' for i in range(1, 8)],
               'Mean rooted RF   /   within-chain diagonal', '.1f')
        ax = fig.add_axes([.568, .112, .345, .295])
        d = read('six_minus_four')
        d = d.loc[d.window.str.startswith("block")]
        for key, color, label in zip(('numMuts','S','excess'), (DARK,TEAL,RED), ('M','S','E')):
            ax.plot(np.arange(1,7), d[key], marker='o', ms=4.5, lw=1.4, color=color, label=label)
        ax.axhline(0, color='#A5B9C5', lw=.75)
        ax.set_xlabel('Consecutive blocks of 60 trees')
        ax.set_ylabel('Difference in mean counts')
        ax.set_title('Seed 6 minus seed 4', size=11, weight='bold', color=DARK, pad=12)
        ax.legend(ncols=3, frameon=False)
        save(fig, 'topology')
        if a.splits:
            columns = pd.read_table(a.splits/'binary_columns.tsv')
            x = columns.loc[columns.s6minus4 != 0].sort_values(['s6minus4','site'], ascending=[False,True])
            comp = pd.read_table(a.splits/'compatibility.tsv')
            freq = comp.pivot(index='site', columns='seed', values='oneStepTrees').loc[x.site]
            fig = frame("Which alignment columns separate seeds 6 and 4?",
                        "Only sites with different mean Fitch scores are shown. Each cell reports the number of trees compatible with one change.", 4)
            y = np.arange(len(x))+.5
            ax = fig.add_axes([.12,.212,.314,.578])
            ax.axvline(0, color='#8597A7', lw=.7)
            ax.barh(y,x.s6minus4,height=.57,color=[RED if v > 0 else TEAL for v in x.s6minus4])
            for h, v in zip(y,x.s6minus4):
                ax.text(v+(.04 if v > 0 else -.04),h,f'{v:+.3f}',ha='left' if v>0 else 'right',
                        va='center',size=9,color=DARK)
            ax.set_yticks(y, [f'{i:,}' for i in x.site])
            ax.set_xticks([-1, -.5, 0, .5, 1])
            ax.set_xlim(-1.43,1.43)
            ax.set_ylim(len(x),0)
            ax.set_title('Mean Fitch score   /   seed 6 minus seed 4',size=11,pad=12,weight='bold',color=DARK)
            ax.set_ylabel('Alignment column (1-based)')
            ax.tick_params(length=0,pad=5)
            matrix(fig.add_axes([.54,.212,.39,.578]), freq, [f'{i:,}' for i in x.site],
                   'One-change compatibility   /   360 trees per chain', '.0f')
            fig.text(.084,.119, 'A column is compatible if a single edge separates the two observed alleles after missing tips are ignored.',
                     size=10,weight='bold',color=DARK)
            fig.text(.084,.089, 'Columns with the same pattern can reflect the same split. The appended constant sites have zero Fitch cost on every tree.',
                     size=10,color='#486178')
            save(fig,'columns')


if __name__ == '__main__':
    main()
