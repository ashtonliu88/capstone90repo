"""Plot the held-out timing response and the delayed stockout."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

OUT = Path(__file__).resolve().parent / 'results'


def main():
    results = json.loads((OUT / 'pilot.json').read_text())
    offset = results['selected_offset']
    timing = pd.read_csv(OUT / 'timing.csv')
    trace = pd.read_csv(OUT / 'trace.csv')
    colors = {'zero': '#a33b21', 'mean': '#076b72'}
    names = {'zero': 'Skip shipment', 'mean': 'Use normal demand'}
    ink = '#152e44'
    plt.rcParams.update({'font.size': 10, 'text.color': ink, 'axes.labelcolor': ink,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.spines.left': False, 'axes.edgecolor': '#9fb0b8',
                         'xtick.color': ink, 'ytick.color': ink, 'axes.titlelocation': 'left'})
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4))
    fig.subplots_adjust(left=.065, right=.97, top=.70, bottom=.22, wspace=.25)
    fig.text(.05, .9, 'When a warehouse misses two requests', fontsize=20, weight='bold')
    fig.text(.05, .832, 'Five stores   /   1,024 held-out demand paths   /   Same ten extra units of demand in every combined shock', fontsize=11)
    a, b = axes
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y', color='#dae1e4', linewidth=.8)
        ax.tick_params(length=0, pad=6)
    for k, color in colors.items():
        x = timing[(timing.split == 'evaluation') & (timing.missing_request == k)]
        y = trace[(trace.missing_request == k) & trace.period.between(46, 56)]
        for ax, xx, yy in [(a, x.offset, x.interaction), (b, y.period, y.lost)]:
            ax.plot(xx, yy, color=color, linewidth=2.4, marker='o' if k == 'zero' else 's',
                    markersize=5, markeredgewidth=.8, markeredgecolor='white', label=names[k])
    a.axhline(0, color=ink, lw=.8, zorder=0)
    a.axvline(offset, linestyle='--', c=ink, lw=1, zorder=0)
    a.set_title('Extra shortage cost from the interaction', pad=16, weight='bold')
    a.set(xticks=range(-6, 7), ylim=(-10, 40), xlabel='First missed request relative to surge start (periods)')
    a.text(offset + .2, 35, f'Selected {offset:+d}', fontsize=10)
    b.set_title('Units lost at store 0 under the selected timing', pad=16, weight='bold')
    b.set(xticks=range(46, 57), ylim=(-.15, 5.5), xlabel='Simulation period')
    b.axvspan(47.5, 49.5, color='#f7df9c', alpha=.47, lw=0, zorder=-1)
    b.text(48.5, 5, 'Surge', ha='center', color='#755910', weight='bold')
    b.plot([49, 50], [4.78, 4.78], color=ink, marker='|', linewidth=1.6)
    b.text(50.22, 4.68, 'Requests lost', fontsize=10)
    b.annotate('Delayed stockout', (52, 3.58), (53.0, 4.05), ha='left', color=colors['zero'],
               arrowprops={'arrowstyle':'->', 'color':colors['zero']})
    handles = [Line2D([], [], color=colors[k], lw=2, marker=m, label=names[k])
               for k, m in [('zero', 'o'), ('mean', 's')]]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .015))
    fig.savefig(OUT / 'timing.png', dpi=160)


if __name__ == '__main__':
    main()
