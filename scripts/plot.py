"""Render the timing comparison from the four full Qwen V3 summaries."""
import csv
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

root = Path(__file__).resolve().parents[1]
fig, ax = plt.subplots(figsize=(10, 4.8))
fig.subplots_adjust(left=.17, right=.96, bottom=.16, top=.79)
fig.text(.033, .91, 'Time to complete 18 requests', size=17, weight='bold', color='#162843')
for i, (gpu, dtype) in enumerate([('L4','FP16'), ('L4','BF16'), ('A100','FP16'), ('A100','BF16')]):
    path = root/'benchmarks'/'v3'/f'qwen7-{gpu.lower()}-{dtype.lower()}'/'summary.csv'
    with path.open() as f:
        rows = {r['method']: r for r in csv.DictReader(f)}
    for method, y, color in [('hf_greedy', 3-i+.17, '#526b89'), ('v3_guard', 3-i-.17, '#08796b')]:
        total, setup = (float(rows[method][k]) for k in ('total_s','setup_s'))
        ax.barh(y,total-setup,height=.28,color=color)
        ax.barh(y,setup,left=total-setup,height=.28,color='#edaa43')
        ax.text(total+1,y,f'{total:.1f} s',va='center',fontsize=10)
ax.set_yticks([3,2,1,0], ['L4   FP16','L4   BF16','A100   FP16','A100   BF16'])
ax.set_xlim(0,104)
ax.set_xlabel('Elapsed seconds · lower is better')
ax.spines[:].set_visible(False)
ax.tick_params(length=0,pad=7)
ax.grid(axis='x',alpha=.2)
ax.set_axisbelow(True)
fig.legend(handles=[Patch(color=c,label=l) for c,l in [
    ('#526b89','HF greedy'),('#08796b','V3 Guard incl. restarts'),('#edaa43','V3 setup')]],
    loc='upper left',bbox_to_anchor=(.023,.9),ncol=3,frameon=False)
fig.savefig(root/'assets'/'timing.png',dpi=160)
