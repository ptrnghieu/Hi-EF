"""Builds the data figures of the report from the saved predictions.

usage: python make_figures.py DATA_DIR OUT_DIR
DATA_DIR holds the prediction archives of the experiments (seed x sample x class probabilities):
  hief_test_all.npz   Hi-EF test, ViT configurations (row5..row11), PartiSet, Qwen2.5-VL
  meld_test_all.npz   MELD test, same models
  g41_oof_probs.npz   development CV, PartiSet and the Baseline with original / PartiSet features (5 seeds)
  g14_oof_probs.npz   development CV, PartiSet and matched variants (10 seeds)
  controls_full.npz, controls_b.npz, controls_c.npz   development CV, input controls (10 seeds)
  cg_g41.csv, t2_groups.csv   subgroup tables of the development CV
Intervals: 95% percentile bootstrap over whole episodes (dialogues for MELD), 2,000 draws, on the seed ensembles,
as in experiments/rtt/analysis/episode_ci.py. Values printed by the script are the ones used in the text."""
import json
import sys

import numpy as np
import pandas as pd

from style import (BL, BLF, BLUES, CLASSES, FULL_W, GREY, GRID, INK, INK2, LLM, PS, RULE, plt, save)
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

D, OUT = sys.argv[1], sys.argv[2]
K = 7
SPLIT_DEV, SPLIT_TEST = '#1757ac', BL   # partition colours, as in the protocol diagram (development blue, test orange)
LOG = {}


def load(name):
    return np.load(f'{D}/{name}', allow_pickle=True)


# ---------------------------------------------------------------- metrics and episode bootstrap
def metrics(pred, y, w=None):
    w = np.ones(len(y)) if w is None else w
    war = (w * (pred == y)).sum() / w.sum() * 100
    rec = [(w * (y == c) * (pred == y)).sum() / (w * (y == c)).sum() * 100 for c in range(K) if (w * (y == c)).sum() > 0]
    return float(np.mean(rec)), float(war)


def recall(pred, y):
    return np.array([(pred[y == c] == c).mean() * 100 if (y == c).any() else np.nan for c in range(K)])


def ens(P):
    return P.mean(0).argmax(1)


def paired(z, a, b, n_boot=2000):
    """Same procedure as analysis/episode_ci.py: point difference, cluster bootstrap over episodes, episodes a better."""
    y, src = z['y'].astype(int), z['src']
    eps = np.unique(src)
    idx = [np.where(src == e)[0] for e in eps]
    ea, eb = ens(z[a]), ens(z[b])

    def diff(w):
        ua, wa = metrics(ea, y, w); ub, wb = metrics(eb, y, w)
        return ua - ub, wa - wb

    def wts(c):
        w = np.zeros(len(y))
        for ci, ix in zip(c, idx):
            w[ix] = ci
        return w

    d = diff(np.ones(len(y)))
    rng = np.random.default_rng(0)
    cl = np.array([diff(wts(np.bincount(rng.integers(0, len(eps), len(eps)), minlength=len(eps)))) for _ in range(n_boot)])
    per_ep = np.array([diff(wts((np.arange(len(eps)) == i).astype(float))) for i in range(len(eps))])
    lo, hi = np.percentile(cl, [2.5, 97.5], axis=0)
    return dict(dU=d[0], dW=d[1], loU=lo[0], hiU=hi[0], loW=lo[1], hiW=hi[1],
                epU=int((per_ep[:, 0] > 0).sum()), n_ep=len(eps), per_ep_U=per_ep[:, 0])


def fmt(r):
    return f"{r['dU']:+.2f} [{r['loU']:.2f}, {r['hiU']:.2f}]"


# ---------------------------------------------------------------- data
HT, MT = load('hief_test_all.npz'), load('meld_test_all.npz')
G41, G14 = load('g41_oof_probs.npz'), load('g14_oof_probs.npz')
CA, CB, CC = load('controls_full.npz'), load('controls_b.npz'), load('controls_c.npz')
VIT = [('row5', 'ViT F,B,S'), ('row6', 'ViT F,B,S,A'), ('row7', 'ViT F,B,S,T'), ('row8', 'ViT Avg/Avg'),
       ('row9', 'ViT Trans/Avg'), ('row10', 'ViT Avg/LSTM+Trans'), ('row11', 'ViT Baseline')]
for z, tag in ((HT, 'hief'), (MT, 'meld')):
    LOG[tag] = {k: metrics(ens(z[k]), z['y']) for k in z.files if z[k].ndim == 3}

# ================================================================ Fig: class distributions
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.25), gridspec_kw=dict(width_ratios=[1.25, 1], wspace=0.28))
x = np.arange(K)
dev = np.bincount(G41['y'], minlength=K) / len(G41['y']) * 100
tst = np.bincount(HT['y'], minlength=K) / len(HT['y']) * 100
mld = np.bincount(MT['y'], minlength=K) / len(MT['y']) * 100
ax = axes[0]
ax.bar(x - 0.2, dev, 0.38, color=SPLIT_DEV, label=f'Development (n = {len(G41["y"]):,})')
ax.bar(x + 0.2, tst, 0.38, color=SPLIT_TEST, label=f'Test (n = {len(HT["y"])})')
ax.set_title('(a) Hi-EF'); ax.set_ylabel('% of samples'); ax.set_ylim(0, 34); ax.legend(loc='upper left', ncol=2, fontsize=8)
ax = axes[1]
ax.bar(x, mld, 0.6, color=SPLIT_TEST, label='Test (n = 1,341)')
ax.set_title('(b) MELD (forecasting windows)'); ax.set_ylim(0, 58); ax.legend(loc='upper left', fontsize=8)
for ax in axes:
    ax.set_xticks(x, CLASSES, rotation=35, ha='right'); ax.grid(axis='y'); ax.set_axisbelow(True)
save(fig, 'fig_data_classes', OUT)

# ================================================================ Fig: participant statistics (dataset diagnostics)
stats = [('Three or more people in the sample', 47.2), ('B seen in clips I–III', 87.9),
         ('B listening on screen in clip III', 47.9), ('B spoke in clip I or II', 50.2),
         ('Clip I/II speaker is a third person', 38.6), ('A and B in the same frame (clip III)', 0.7)]
fig, ax = plt.subplots(figsize=(FULL_W * 0.78, 2.0))
yy = np.arange(len(stats))[::-1]
ax.barh(yy, [s[1] for s in stats], 0.6, color=SPLIT_DEV)
for yi, (_, v) in zip(yy, stats):
    ax.text(v + 1.2, yi, f'{v:.1f}', va='center', fontsize=8.5, color=INK)
ax.set_yticks(yy, [s[0] for s in stats]); ax.set_xlim(0, 100); ax.set_xlabel('% of development samples')
ax.grid(axis='x'); ax.set_axisbelow(True)
save(fig, 'fig_participants', OUT)

# ================================================================ Fig: forest plot of the main comparisons
rows = []
for k, lab in [('row11', 'ViT Baseline'), ('row9', 'ViT Trans/Avg'), ('row8', 'ViT Avg/Avg'), ('row6', 'ViT F,B,S,A'),
               ('row5', 'ViT F,B,S'), ('row7', 'ViT F,B,S,T'), ('row10', 'ViT Avg/LSTM+Trans'),
               ('zero_shot', 'Qwen2.5-VL (zero-shot)')]:
    rows.append(('test', lab, paired(HT, 'PartiSet', k)))
rows.append(('cv', 'Baseline, original features', paired(G41, 'RoleNet', 'PaperBest')))
rows.append(('cv', 'Baseline, PartiSet features', paired(G41, 'RoleNet', 'PaperBest_FM')))
LOG['forest'] = {f'{g}:{l}': {k: v for k, v in r.items() if k != 'per_ep_U'} for g, l, r in rows}

fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.7), sharey=True, gridspec_kw=dict(wspace=0.16))
ypos, y0 = [], 0
for i, (g, _, _) in enumerate(rows):
    if i == 0 or g != rows[i - 1][0]:
        y0 += 1.0
    ypos.append(-(i + y0))
for ax, (m, lo, hi, title) in zip(axes, (('dU', 'loU', 'hiU', r'(a) $\Delta$UAR (points)'),
                                         ('dW', 'loW', 'hiW', r'(b) $\Delta$WAR (points)'))):
    ax.axvline(0, color=RULE, lw=0.8, ls=(0, (3, 2)))
    for yp, (g, lab, r) in zip(ypos, rows):
        sig = r[lo] > 0
        ax.plot([r[lo], r[hi]], [yp, yp], color=PS, lw=1.6, solid_capstyle='round')
        ax.plot(r[m], yp, 'o', ms=6, mfc=PS if sig else 'white', mec=PS, mew=1.4, zorder=3)
        ax.annotate(f'{r[m]:+.2f}', (1.01, yp), xycoords=('axes fraction', 'data'), va='center', ha='left',
                    fontsize=8, color=INK2, annotation_clip=False)
    ax.set_xlim(-5, 20); ax.set_ylim(ypos[-1] - 0.7, 0.2); ax.set_title(title); ax.grid(axis='x'); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
axes[0].set_yticks(ypos, [r[1] for r in rows])
axes[0].text(-4.8, ypos[0] + 1.0, 'Hi-EF test set (8 episodes)', fontsize=8.5, style='italic', color=INK2, va='center')
axes[0].text(-4.8, ypos[8] + 1.0, 'Hi-EF development CV (45 episodes)', fontsize=8.5, style='italic', color=INK2, va='center')
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc=PS, mec=PS, label='95% CI excludes 0'),
                    Line2D([], [], marker='o', ls='', mfc='white', mec=PS, label='95% CI includes 0')],
           loc='lower center', ncol=2, fontsize=8, bbox_to_anchor=(0.55, -0.06))
save(fig, 'fig_forest_main', OUT)

# ================================================================ Fig: class recall and confusion matrix (Hi-EF test)
y = HT['y']
rp, rb = recall(ens(HT['PartiSet']), y), recall(ens(HT['row11']), y)
LOG['recall_test'] = dict(PartiSet=rp.round(1).tolist(), Baseline=rb.round(1).tolist())
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.75), gridspec_kw=dict(width_ratios=[1, 1.08], wspace=0.55))
ax = axes[0]
yy = np.arange(K)[::-1]
for yi, a, b in zip(yy, rb, rp):
    ax.plot([a, b], [yi, yi], color='#d0d0d0', lw=2.2, zorder=1)
ax.scatter(rb, yy, s=34, color=BL, zorder=2, label='ViT Baseline')
ax.scatter(rp, yy, s=34, color=PS, zorder=3, label='PartiSet')
n = np.bincount(y, minlength=K)
ax.set_yticks(yy, [f'{c} ({k})' for c, k in zip(CLASSES, n)]); ax.set_xlim(-3, 75)
ax.set_xlabel('Recall (%)'); ax.set_title('(a) Recall per class'); ax.grid(axis='x'); ax.set_axisbelow(True)
ax.legend(loc='upper center', fontsize=8, ncol=2, bbox_to_anchor=(0.45, -0.2))
ax = axes[1]
pred = ens(HT['PartiSet'])
C = np.zeros((K, K))
for t, p in zip(y, pred):
    C[t, p] += 1
C = C / C.sum(1, keepdims=True) * 100
cmap = LinearSegmentedColormap.from_list('blues', ['#ffffff'] + BLUES[1:])
ax.imshow(C, cmap=cmap, vmin=0, vmax=70)
for i in range(K):
    for j in range(K):
        if C[i, j] >= 0.5:
            ax.text(j, i, f'{C[i, j]:.0f}', ha='center', va='center', fontsize=7.5, color='white' if C[i, j] > 38 else INK)
short = ['ang', 'dis', 'fea', 'hap', 'neu', 'sad', 'sur']
ax.set_xticks(range(K), short, rotation=45, ha='right'); ax.set_yticks(range(K), short)
ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title('(b) Confusion matrix of PartiSet (%)')
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0)
save(fig, 'fig_class_recall', OUT)

# ================================================================ Fig: per-episode differences and seed spread (dev CV)
r = paired(G41, 'RoleNet', 'PaperBest_FM')
pe = np.sort(r['per_ep_U'])[::-1]
y = G41['y']
seedP = [metrics(p.argmax(1), y)[0] for p in G41['RoleNet']]
seedB = [metrics(p.argmax(1), y)[0] for p in G41['PaperBest_FM']]
seedB0 = [metrics(p.argmax(1), y)[0] for p in G41['PaperBest']]
LOG['episodes'] = dict(better=r['epU'], n=r['n_ep'], median=float(np.median(pe)),
                       seeds=dict(PartiSet=np.round(seedP, 2).tolist(), Baseline_PF=np.round(seedB, 2).tolist(),
                                  Baseline=np.round(seedB0, 2).tolist()))
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.45), gridspec_kw=dict(width_ratios=[1.8, 1.25], wspace=0.3))
ax = axes[0]
ax.bar(np.arange(len(pe)), pe, 0.78, color=[PS if v > 0 else GREY for v in pe])
ax.axhline(0, color=RULE, lw=0.8)
ax.set_xticks([]); ax.set_xlabel('45 development episodes, sorted by difference')
ax.set_ylabel(r'$\Delta$UAR within episode (points)')
ax.set_title(f'(a) PartiSet better in {r["epU"]} of {r["n_ep"]} episodes'); ax.grid(axis='y'); ax.set_axisbelow(True)
ax = axes[1]
rng = np.random.default_rng(3)
for i, (v, c, lab) in enumerate(((seedB0, BL, 'Baseline\noriginal'), (seedB, BLF, 'Baseline\nPartiSet feat.'),
                                 (seedP, PS, 'PartiSet'))):
    ax.scatter(np.full(len(v), i) + rng.uniform(-0.12, 0.12, len(v)), v, s=22, color=c, zorder=3)
    ax.plot([i - 0.25, i + 0.25], [np.mean(v)] * 2, color=INK, lw=1.2)
ax.set_xticks(range(3), ['Baseline\n(original)', 'Baseline\n(PS feat.)', 'PartiSet'], fontsize=8)
ax.set_ylabel('UAR of each seed (%)'); ax.set_title('(b) Seed variation'); ax.grid(axis='y'); ax.set_axisbelow(True)
ax.set_xlim(-0.6, 2.6)
save(fig, 'fig_episodes', OUT)

# ================================================================ Fig: source-preservation and role controls (10 seeds)
groups = [('Source preservation', [
    (G14, 'Full', 'noRole', 'All faces pooled per clip (no slots)'),
    (CC, 'Full', 'replicated_pooling', 'Pooled evidence replicated in all slots'),
    (CC, 'Full', 'random_grouping', 'Faces assigned to slots at random')]),
    ('Role labels and slot positions', [
        (CB, 'Full', 'no_slot_embeddings', 'Without slot embeddings'),
        (CB, 'Full', 'A_L_swapped_half', 'A and L swapped in half of the samples'),
        (CA, 'Full', 'global_permutation', 'One slot permutation for all turns'),
        (CA, 'Full', 'continuity_broken', 'Slot continuity across turns broken')]),
    ('Read-out', [(G14, 'Full', 'Q_meanpool', 'Mean pooling instead of the query token')])]
items, ypos, y0 = [], [], 0
for gi, (gname, lst) in enumerate(groups):
    y0 += 1.0
    for (z, a, b, lab) in lst:
        rr = paired(z, a, b)
        rr['var'] = metrics(ens(z[b]), z['y'])[0]
        items.append((gname, lab, rr)); ypos.append(-(len(items) - 1 + y0))
LOG['source'] = {lab: {k: v for k, v in rr.items() if k != 'per_ep_U'} for _, lab, rr in items}
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 3.6), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, (m, lo, hi, title) in zip(axes, (('dU', 'loU', 'hiU', r'(a) $\Delta$UAR: full PartiSet $-$ variant'),
                                         ('dW', 'loW', 'hiW', r'(b) $\Delta$WAR: full PartiSet $-$ variant'))):
    ax.axvline(0, color=RULE, lw=0.8, ls=(0, (3, 2)))
    for yp, (g, lab, rr) in zip(ypos, items):
        sig = rr[lo] > 0 or rr[hi] < 0
        col = PS if rr[m] > 0 else GREY
        ax.plot([rr[lo], rr[hi]], [yp, yp], color=col, lw=1.6, solid_capstyle='round')
        ax.plot(rr[m], yp, 'o', ms=6, mfc=col if sig else 'white', mec=col, mew=1.4, zorder=3)
    ax.set_xlim(-3.2, 3.6); ax.set_ylim(ypos[-1] - 0.7, 0.2); ax.set_title(title, fontsize=9); ax.grid(axis='x'); ax.set_axisbelow(True)
    ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
axes[0].set_yticks(ypos, [it[1] for it in items])
seen = set()
for yp, (g, _, _) in zip(ypos, items):
    if g not in seen:
        axes[0].text(-3.1, yp + 1.0, g, fontsize=8.5, style='italic', color=INK2, va='center'); seen.add(g)
fig.legend(handles=[Line2D([], [], marker='o', ls='', mfc=PS, mec=PS, label='full model better, 95% CI excludes 0'),
                    Line2D([], [], marker='o', ls='', mfc='white', mec=PS, label='full model better, CI includes 0'),
                    Line2D([], [], marker='o', ls='', mfc='white', mec=GREY, label='variant better, CI includes 0')],
           loc='lower center', ncol=3, fontsize=7.5, bbox_to_anchor=(0.5, -0.07))
save(fig, 'fig_source_controls', OUT)

# ================================================================ Fig: listener controls (10 seeds)
arms = [('Full', 'Own listener slot (PartiSet)'), ('listener_off_masked', 'Listener slot emptied'),
        ('listener_from_others', 'Listener slot replaced by O'), ('listener_from_other_sample', 'Listener from another sample')]
y = CA['y']
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1.1, 1], wspace=0.95))
ax = axes[0]
yy = np.arange(len(arms))[::-1]
rng = np.random.default_rng(5)
LOG['listener'] = {}
for yi, (k, lab) in zip(yy, arms):
    col = PS if k == 'Full' else GREY
    e = metrics(ens(CA[k]), y)
    s = [metrics(p.argmax(1), y)[0] for p in CA[k]]
    LOG['listener'][k] = dict(ens=e, seed_mean=float(np.mean(s)), seed_sd=float(np.std(s, ddof=1)))
    ax.barh(yi, e[0], 0.62, color=col, alpha=0.9)
    ax.scatter(s, yi + rng.uniform(-0.17, 0.17, len(s)), s=9, color='white', edgecolor=INK, linewidth=0.5, zorder=3)
    ax.text(27.2, yi, f'{e[0]:.2f}', va='center', fontsize=8)
ax.set_yticks(yy, [a[1] for a in arms]); ax.set_xlim(20, 28.5); ax.set_xlabel('UAR (%)')
ax.set_title('(a) Ensemble UAR (bar) and seeds (dots)'); ax.grid(axis='x'); ax.set_axisbelow(True)
ax = axes[1]
cmp = [('Full', 'listener_off_masked', 'Full $-$ emptied'), ('Full', 'listener_from_others', 'Full $-$ replaced by O'),
       ('Full', 'listener_from_other_sample', 'Full $-$ other sample'),
       ('listener_from_other_sample', 'listener_off_masked', 'Other sample $-$ emptied')]
yy = np.arange(len(cmp))[::-1]
ax.axvline(0, color=RULE, lw=0.8, ls=(0, (3, 2)))
LOG['listener_cmp'] = {}
for yi, (a, b, lab) in zip(yy, cmp):
    rr = paired(CA, a, b)
    LOG['listener_cmp'][lab] = {k: v for k, v in rr.items() if k != 'per_ep_U'}
    col = PS if rr['dU'] > 0 else GREY
    ax.plot([rr['loU'], rr['hiU']], [yi, yi], color=col, lw=1.6, solid_capstyle='round')
    ax.plot(rr['dU'], yi, 'o', ms=6, color=col, zorder=3)
ax.set_yticks(yy, [c[2] for c in cmp]); ax.set_xlabel(r'$\Delta$UAR (points)'); ax.set_xlim(-3, 5)
ax.set_title('(b) Paired differences, 95% CI'); ax.grid(axis='x'); ax.set_axisbelow(True)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
save(fig, 'fig_listener', OUT)

# ================================================================ Fig: temporal evidence (5-seed setting, reported values)
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.4), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=0.6))
ax = axes[0]
lst = [('No listener tokens', 24.04), ('Listener from clip III only', 24.86), ('Listener from clips I/II only', 25.15), ('Listener from all clips', 26.62)]
yy = np.arange(len(lst))[::-1]
ax.barh(yy, [v for _, v in lst], 0.62, color=[GREY, GREY, GREY, PS])
for yi, (_, v) in zip(yy, lst):
    ax.text(v + 0.2, yi, f'{v:.2f}', va='center', fontsize=8)
ax.axvline(23.25, color=BLF, lw=1.2, ls=(0, (4, 2)))
ax.text(23.1, -0.62, 'Baseline, PartiSet feat.', color=INK2, fontsize=7.5, ha='right', va='center')
ax.set_ylim(-0.9, 3.5)
ax.set_yticks(yy, [l for l, _ in lst]); ax.set_xlim(20, 28.5); ax.set_xlabel('UAR (%)')
ax.set_title('(a) Listener evidence by turn'); ax.grid(axis='x'); ax.set_axisbelow(True)
ax = axes[1]
xs, vs = [100, 80, 60], [26.62, 25.73, 25.08]
ax.plot(xs, vs, '-o', color=PS, lw=2, ms=6, label='PartiSet')
for xv, v in zip(xs, vs):
    ax.text(xv, v + 0.35, f'{v:.2f}', ha='center', fontsize=8)
ax.axhline(23.25, color=BLF, lw=1.2, ls=(0, (4, 2)))
ax.axhline(21.27, color=BL, lw=1.2, ls=(0, (1.5, 1.5)))
ax.text(103, 23.45, 'Baseline, PartiSet features (full clip)', fontsize=7.5, color=INK2)
ax.text(103, 21.47, 'Baseline, original features (full clip)', fontsize=7.5, color=INK2)
ax.set_xlim(105, 55); ax.set_ylim(20, 28.5); ax.set_xticks(xs, ['100%', '80%', '60%'])
ax.set_xlabel('Observed portion of clip III'); ax.set_ylabel('UAR (%)')
ax.set_title('(b) Truncating the last observed turn'); ax.grid(axis='y'); ax.set_axisbelow(True)
save(fig, 'fig_temporal', OUT)

# ================================================================ Fig: responder groups
T2 = pd.read_csv(f'{D}/t2_groups.csv')
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.6), gridspec_kw=dict(wspace=1.25))
ax = axes[0]
lst = [('All samples (2,421)', 2.58), ('Proxy is B (990)', 5.19), ('Proxy is not B (1,114)', 0.03),
       ('B in clip III, not proxy (215)', -1.67), ('B unseen (225)', 4.28)]
yy = np.arange(len(lst))[::-1]
ax.barh(yy, [v for _, v in lst], 0.6, color=[PS if v > 0 else GREY for _, v in lst])
for yi, (_, v) in zip(yy, lst):
    ax.text(v + (0.15 if v >= 0 else -0.15), yi, f'{v:+.2f}', va='center',
            ha='left' if v >= 0 else 'right', fontsize=8)
ax.axvline(0, color=RULE, lw=0.8)
ax.set_yticks(yy, [l for l, _ in lst]); ax.set_xlim(-5, 7.5); ax.set_xlabel(r'$\Delta$UAR from keeping listener tokens')
ax.set_title('(a) Contribution of listener tokens'); ax.grid(axis='x'); ax.set_axisbelow(True)
ax = axes[1]
names = {'B seen = proxy': 'B is the proxy', 'B seen ≠ proxy': 'B seen, not proxy',
         'B not seen': 'B unseen', 'uncertain': 'B uncertain'}
sub = T2[T2.group.isin(names)].set_index('group').loc[list(names)]
LOG['responder'] = sub[['n', 'dUAR_vs_Baseline-PartiSet-features', 'lo_Baseline-PartiSet-features',
                        'hi_Baseline-PartiSet-features']].round(2).to_dict('index')
yy = np.arange(len(sub))[::-1]
ax.axvline(0, color=RULE, lw=0.8, ls=(0, (3, 2)))
for yi, (g, row) in zip(yy, sub.iterrows()):
    lo_, hi_, d_ = row['lo_Baseline-PartiSet-features'], row['hi_Baseline-PartiSet-features'], row['dUAR_vs_Baseline-PartiSet-features']
    ax.plot([lo_, hi_], [yi, yi], color=PS, lw=1.6, solid_capstyle='round')
    ax.plot(d_, yi, 'o', ms=6, mfc=PS if lo_ > 0 else 'white', mec=PS, mew=1.4, zorder=3)
ax.set_yticks(yy, [f'{names[g]} ({int(n_):,})' for g, n_ in zip(sub.index, sub.n)])
ax.set_xlabel(r'$\Delta$UAR vs. Baseline (PartiSet feat.)'); ax.set_xlim(-4, 16)
ax.set_title('(b) Advantage by responder group'); ax.grid(axis='x'); ax.set_axisbelow(True)
ax.spines['left'].set_visible(False); ax.tick_params(axis='y', length=0)
save(fig, 'fig_responder', OUT)

# ================================================================ Fig: number of people and emotional dynamics
CG = pd.read_csv(f'{D}/cg_g41.csv')
fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.45), gridspec_kw=dict(wspace=0.3))
ax = axes[0]
grp = [('$\\leq$2 people\n(1,510 samples)', 25.96, 22.76), ('$\\geq$3 people\n(911 samples)', 27.57, 24.07)]
x = np.arange(2)
ax.bar(x - 0.19, [g[2] for g in grp], 0.36, color=BLF, label='Baseline, PartiSet features')
ax.bar(x + 0.19, [g[1] for g in grp], 0.36, color=PS, label='PartiSet')
for xi, g in zip(x, grp):
    ax.text(xi - 0.19, g[2] + 0.3, f'{g[2]:.2f}', ha='center', fontsize=8)
    ax.text(xi + 0.19, g[1] + 0.3, f'{g[1]:.2f}', ha='center', fontsize=8)
ax.set_xticks(x, [g[0] for g in grp]); ax.set_ylim(0, 37); ax.set_ylabel('UAR (%)')
ax.set_title('(a) By number of visible people'); ax.legend(loc='upper left', fontsize=8); ax.grid(axis='y')
ax.set_axisbelow(True)
ax = axes[1]
gm = {'mirror (target = A emotion)': 'Mirror\n(860 samples)', 'non-mirror': 'Non-mirror\n(1,561 samples)'}
models = [('PaperBest', BL, 'Baseline, original features'), ('PaperBest_FM', BLF, 'Baseline, PartiSet features'),
          ('RoleNet', PS, 'PartiSet')]
x = np.arange(2)
LOG['mirror'] = {}
for j, (mk, col, lab) in enumerate(models):
    vals = [float(CG[(CG.group == g) & (CG.model == mk)].uar.iloc[0]) for g in gm]
    LOG['mirror'][mk] = vals
    ax.bar(x + (j - 1) * 0.26, vals, 0.25, color=col, label=lab)
    for xi, v in zip(x, vals):
        ax.text(xi + (j - 1) * 0.26, v + 0.3, f'{v:.1f}', ha='center', fontsize=7.5)
ax.set_xticks(x, list(gm.values())); ax.set_ylim(0, 52); ax.set_ylabel('UAR (%)')
ax.set_title('(b) By emotional dynamics'); ax.legend(loc='upper right', fontsize=7.5, ncol=1); ax.grid(axis='y')
ax.set_axisbelow(True)
save(fig, 'fig_people_dynamics', OUT)

# ================================================================ Fig: MELD (class recall) and UAR-WAR plane
y = MT['y']
mm = [('row11', 'ViT Baseline'), ('row9', 'ViT Trans/Avg'), ('PartiSet', 'PartiSet'), ('zero_shot', 'Qwen2.5-VL (zero-shot)')]
R = np.array([recall(ens(MT[k]), y) for k, _ in mm])
neu = np.array([(ens(MT[k]) == 4).mean() * 100 for k, _ in mm])
LOG['meld_recall'] = {lab: dict(recall=r_.round(1).tolist(), neutral_share=round(float(nv), 1)) for (k, lab), r_, nv in zip(mm, R, neu)}
fig = plt.figure(figsize=(FULL_W, 4.6))
gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.62, wspace=0.28)
ax = fig.add_subplot(gs[0, :])
M = np.c_[R, neu]
cmap = LinearSegmentedColormap.from_list('blues', ['#ffffff'] + BLUES[1:])
ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect='auto')
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        ax.text(j, i, f'{M[i, j]:.1f}', ha='center', va='center', fontsize=8,
                color='white' if M[i, j] > 55 else INK)
ax.axvline(6.5, color='white', lw=3)
ax.set_xticks(range(8), CLASSES + ['% predicted\nneutral']); ax.set_yticks(range(len(mm)), [l for _, l in mm])
for s in ax.spines.values():
    s.set_visible(False)
ax.tick_params(length=0); ax.set_title('(a) MELD: recall per class (%) and share of neutral predictions')
fam = {'row11': BL, 'PartiSet': PS, 'zero_shot': LLM, 'few': LLM}
for col_i, (z, tag, title) in enumerate(((HT, 'hief', '(b) Hi-EF test set'), (MT, 'meld', '(c) MELD test set'))):
    ax = fig.add_subplot(gs[1, col_i])
    pts = [(k, LOG[tag][k]) for k, _ in VIT if k != 'row11']
    ax.scatter([p[1][0] for p in pts], [p[1][1] for p in pts], s=26, color=GREY, label='ViT (6 other configurations)', zorder=2)
    ax.scatter(*LOG[tag]['row11'], s=36, color=BL, label='ViT Baseline', zorder=3)
    ax.scatter(*LOG[tag]['PartiSet'], s=40, color=PS, label='PartiSet', zorder=4)
    ax.scatter(*LOG[tag]['zero_shot'], s=32, color=LLM, label='Qwen2.5-VL zero-shot', zorder=3)
    if tag == 'hief':
        fs = np.mean([LOG['hief'][f'few_shot_{i}'] for i in range(3)], axis=0)
        ax.scatter(*fs, s=32, facecolor='white', edgecolor=LLM, linewidth=1.4, label='Qwen2.5-VL few-shot', zorder=3)
        ax.set_xlim(13, 27); ax.set_ylim(19, 39)
    else:
        ax.scatter(24.85, 23.19, s=32, facecolor='white', edgecolor=LLM, linewidth=1.4, zorder=3)
        ax.scatter(100 / 7, 47.80, s=40, marker='x', color=INK, linewidth=1.2, label='Always neutral', zorder=3)
        ax.set_xlim(10, 27); ax.set_ylim(18, 52)
    ax.set_xlabel('UAR (%)'); ax.set_ylabel('WAR (%)'); ax.set_title(title); ax.grid(); ax.set_axisbelow(True)
h1, l1 = fig.axes[1].get_legend_handles_labels()
h2, l2 = fig.axes[2].get_legend_handles_labels()
fig.legend(h1 + h2[-1:], l1 + l2[-1:], loc='lower center', ncol=3, fontsize=8, bbox_to_anchor=(0.5, -0.09))
save(fig, 'fig_meld', OUT)

# ================================================================ Fig: efficiency of the fusion stage
eff = [('Trainable parameters', 34.057 / 0.709, None, '34.1M → 0.71M'),
       ('FLOPs per sample', 1.886 / 0.030, 1.886 / 0.017, '1.9G → 17–30M'),
       ('Forward time', 0.643 / 0.042, None, '0.64 → 0.04 ms'),
       ('Forward + backward time', 2.130 / 0.162, None, '2.13 → 0.16 ms'),
       ('Peak training GPU memory', 977 / 239, None, '977 → 239 MiB')]
fig, ax = plt.subplots(figsize=(FULL_W * 0.85, 2.1))
yy = np.arange(len(eff))[::-1]
for yi, (lab, r_, r2, txt) in zip(yy, eff):
    ax.barh(yi, r_, 0.58, color=PS)
    if r2:
        ax.plot([r_, r2], [yi, yi], color=PS, lw=1.6); ax.plot(r2, yi, '|', color=PS, ms=9, mew=1.6)
    ax.text((r2 or r_) * 1.15, yi, f'{r_:.0f}×' + (f'–{r2:.0f}×' if r2 else '') + f'   ({txt})', va='center', fontsize=8)
ax.set_xscale('log'); ax.set_xlim(1, 4000); ax.set_yticks(yy, [e[0] for e in eff])
ax.set_xlabel('Reduction relative to the ViT Baseline (times, log scale)'); ax.grid(axis='x', which='both'); ax.set_axisbelow(True)
save(fig, 'fig_efficiency', OUT)

json.dump(LOG, open(f'{OUT}/src/figure_values.json', 'w'), indent=1, ensure_ascii=False, default=float)
print('forest', {k: (round(v['dU'], 2), round(v['loU'], 2), round(v['hiU'], 2), v['epU']) for k, v in LOG['forest'].items()})
print('source', {k: (round(v['dU'], 2), round(v['loU'], 2), round(v['hiU'], 2), round(v['dW'], 2), round(v['loW'], 2), round(v['hiW'], 2), v['epU'], round(v['var'], 2)) for k, v in LOG['source'].items()})
print('listener', LOG['listener'])
print('episodes', LOG['episodes'])
print('recall', LOG['recall_test'])
print('meld', LOG['meld_recall'])
