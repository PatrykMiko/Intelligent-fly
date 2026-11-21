"""Regenerate presentation evidence and SVG figures from the completed local runs."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'prezentacja2/public'
FILES = {
    'pilot': 'runs/connectome_pilot_v2/rate_full_malecns_pilot/seed0/results.json',
    'history': 'runs/connectome_followup_v1/fit/history.json',
    'fit': 'runs/connectome_followup_v1/fit/results.json',
    'benchmark': 'runs/connectome_followup_v1/benchmark.json',
    'validation': 'runs/connectome_pilot_v2/rate_full_malecns_pilot/seed0/metrics.csv',
}
raw = {key: (ROOT / path).read_bytes() for key, path in FILES.items()}
d = {key: json.loads(value) for key, value in raw.items() if key != 'validation'}
assert d['fit']['memorization_passed'] and d['fit']['steps'] == 575
assert d['benchmark']['gradient_equivalent'] and d['benchmark']['instructions_per_update'] == 1024
snapshot = {
    'date': '2026-11-21',
    'sources': {key: {'path': path, 'sha256': hashlib.sha256(raw[key]).hexdigest()} for key, path in FILES.items()},
    'pilot': d['pilot']['final']['val'],
    'fit': {'step': d['fit']['steps'], 'final': d['fit']['final_fixed'], 'checks': d['history'][-3:],
            'probe': d['fit']['probe_after']['metrics']['original']},
    'benchmark': {key: d['benchmark'][key] for key in ['rows', 'speedup_32_over_128', 'instructions_per_update']},
}
(OUT / 'evidence.json').write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + '\n')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 15, 'text.color': '#1c1b18',
    'axes.labelcolor': '#57534a', 'xtick.color': '#57534a', 'ytick.color': '#57534a',
    'axes.edgecolor': '#ddd7ca', 'svg.fonttype': 'path', 'svg.hashsalt': 'intelligent-fly-checkpoint2'})

def chart():
    fig, ax = plt.subplots(figsize=(9.1, 4.3))
    fig.patch.set_alpha(0); ax.patch.set_alpha(0)
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y', color='#ddd7ca', linewidth=.8, zorder=0)
    ax.set_axisbelow(True)
    return fig, ax

def save(fig, name):
    fig.tight_layout(pad=1)
    fig.savefig(OUT / name, transparent=True, metadata={'Date': None})
    plt.close(fig)

fig, ax = chart()
h = d['history']; xs = [r['step'] for r in h]; ys = [100*r['fixed']['exact'] for r in h]
ax.plot(xs, ys, color='#3546c4', linewidth=3, marker='o', markersize=4, zorder=3)
ax.axhline(95, color='#1d6b3a', linestyle='--', linewidth=1.5)
ax.text(14, 97, 'próg 95%', color='#1d6b3a', fontsize=12)
ax.axvline(300, color='#9b9588', linestyle=':', linewidth=1.5)
ax.text(308, 10, 'kontynuacja', fontsize=12, color='#57534a')
ax.scatter(xs[-3:], ys[-3:], color='#1d6b3a', s=60, zorder=4)
ax.set(xlabel='Aktualizacje na 32 stałych przykładach', ylabel='Poprawne całe odpowiedzi [%]', ylim=(0,106), xlim=(0,600))
ax.set_yticks([0,25,50,75,100]); ax.set_xticks([0,100,200,300,400,500,575])
save(fig, 'memorization.svg')

fig, ax = chart()
rows = d['benchmark']['rows']; vals = [r['step_seconds_median'] for r in rows]
ax.barh(['Porcja 32','Porcja 128'], vals, color=['#3546c4','#c6c0b3'], height=.5, zorder=3)
for i,v in enumerate(vals): ax.text(v+2, i, f'{v:.2f} s'.replace('.',','), va='center', fontweight='bold', fontsize=19)
for i,r in enumerate(rows): ax.scatter(r['step_seconds_samples'], [i]*3, color='#1c1b18', s=15, zorder=4)
ax.invert_yaxis(); ax.set(xlim=(0,105), xlabel='Czas pełnej aktualizacji 1024 instrukcji [s]')
ax.grid(False); ax.grid(axis='x', color='#ddd7ca', linewidth=.8, zorder=0)
save(fig, 'throughput.svg')

fig, ax = chart()
v=[r for r in csv.DictReader(raw['validation'].decode().splitlines()) if r['split']=='val']
ax.plot([int(r['step']) for r in v], [100*float(r['exact']) for r in v], color='#3546c4',linewidth=3,marker='o',markersize=5)
ax.axhline(100/64, color='#9b9588',linestyle='--',linewidth=1.5)
ax.text(27,1.72,'losowanie 6 bitów: 1,56%',fontsize=12,color='#57534a')
ax.set(xlabel='Aktualizacje pilotażu',ylabel='Walidacja — całe odpowiedzi [%]',ylim=(0,5),xlim=(20,205))
ax.set_xticks([25,50,75,100,125,150,175,200])
save(fig,'pilot.svg')
print('Generated three figures and evidence.json from frozen run artifacts.')
