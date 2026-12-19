"""Writes demo_partiset.ipynb: the notebook used to record the demo video (Kaggle, GPU)."""
import json
import os

def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip('\n').splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip('\n').splitlines(True)}

cells = [
md("""
# PartiSet demo: forecasting the next speaker's emotion from participant-level evidence

This notebook is the script of the demo video. It retrains the final PartiSet model with the protocol and seeds of the
held-out test run (fit on 40 development episodes, early stopping on 5, never trained on the test episodes), then walks
through four scenes on test samples:

1. **The sample**: three observed clips, their subtitles, and the faces grouped into the participant slots A, L and O.
2. **PartiSet vs. the ViT Baseline**: the predicted distributions over the seven emotions.
3. **What if we change the listener?** The same sample with the listener slot emptied, replaced by the other participants,
   or taken from another conversation (applied at inference to the trained model).
4. **Where does the model look?** Attention of the query token over the participant, speech and scene tokens.

and closes with an honest failure case.

**Inputs to attach** (the same as for the experiments): the code package (folder `partiset/`), `hi-ef-dataset` (video and
annotation), `hi-ef-features-v2` (clip features), `source_folder_split_seed42.csv`, and the participant-feature shards
(`shard_*.pkl`). Turn the GPU on. Training the five seeds takes a few minutes; checkpoints are cached in
`/kaggle/working/ckpt`, so re-running the scenes is instant. Figures are also saved as PNG in `/kaggle/working/demo_figs`.
"""),
code("""
# ======== SETUP ========
import glob, os, sys, random
import numpy as np, pandas as pd, torch, cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Patch

CODE_SRC = next(p for p in glob.glob('/kaggle/input/**/partiset', recursive=True) if os.path.isdir(p))
sys.path.insert(0, os.path.dirname(CODE_SRC))
from partiset import FULL, HP, PartiSetCore, war_uar, seed_all, predict
from partiset.config import EMO
from partiset.cv import test_protocol_rows
from partiset.pipeline import prepare

def find(pattern, d=False):
    hits = [p for p in sorted(glob.glob(f'/kaggle/input/**/{pattern}', recursive=True)) if (os.path.isdir(p) if d else True)]
    assert hits, f'attach the dataset holding {pattern}'
    return hits[0]

DATASET_DIR = find('hi-ef-dataset', d=True)
FEATURES_DIR = find('hi-ef-features-v2', d=True)
SPLIT_CSV = find('source_folder_split_seed42.csv')
SHARD_DIR = os.path.dirname(find('shard_*.pkl'))
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
CKPT, FIGS = '/kaggle/working/ckpt', '/kaggle/working/demo_figs'
os.makedirs(CKPT, exist_ok=True); os.makedirs(FIGS, exist_ok=True)
print('code:', os.path.dirname(CODE_SRC), '| device:', DEV)
"""),
code("""
# ======== CONFIG ========
MAIN = 'sample01332'      # PartiSet right (happy, p = 0.87), ViT Baseline wrong (neutral)
FAIL = 'sample01308'      # both models predict happy; the responder is sad
SEEDS = [42, 123, 456, 789, 1024]          # seeds of the held-out test run
QUICK = False                              # True: one seed only (faster, probabilities differ from the paper's ensemble)
if QUICK:
    SEEDS = SEEDS[:1]

# ViT Baseline (full-modality ViT, retrained on the same split): seed-ensemble test probabilities from the saved predictions
BASELINE = {
    'sample01332': [0.067, 0.058, 0.007, 0.286, 0.332, 0.056, 0.192],
    'sample01305': [0.043, 0.045, 0.005, 0.054, 0.622, 0.025, 0.207],
    'sample01312': [0.347, 0.092, 0.020, 0.201, 0.050, 0.242, 0.048],
    'sample01081': [0.268, 0.190, 0.026, 0.116, 0.100, 0.183, 0.116],
    'sample00225': [0.244, 0.087, 0.016, 0.226, 0.057, 0.318, 0.050],
    'sample01308': [0.100, 0.135, 0.013, 0.370, 0.154, 0.100, 0.128],
    'sample02815': [0.063, 0.024, 0.004, 0.712, 0.042, 0.108, 0.047],
}
# PartiSet seed-ensemble probabilities of the paper's test run, to check that the retrained models reproduce them
PAPER_PARTISET = {'sample01332': [0.033, 0.018, 0.003, 0.872, 0.029, 0.026, 0.019],
                  'sample01308': [0.022, 0.025, 0.003, 0.858, 0.034, 0.032, 0.027]}
# colours of the report: slots A / L / O, PartiSet, ViT Baseline
COL = {'A': '#1757ac', 'L': '#519ced', 'O': '#b6d5f8', 'ps': '#257de0', 'bl': '#f47230', 'grey': '#a6a6a6'}
plt.rcParams.update({'figure.dpi': 120, 'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 11})
"""),
md("## Data and participant grouping (the same pipeline as the test run)"),
code("""
sp, B, X = prepare(DATASET_DIR, FEATURES_DIR, SPLIT_CSV, SHARD_DIR, DEV)
src, y = sp.source_folder.values, sp.yB.values
fit, dv, te, sel = test_protocol_rows(src, (sp.split == 'test').values)
trr = np.where(sp.split.values != 'test')[0]
X.set_faces(*B.build_face_tensors(sorted(set(sp.iloc[trr][['clip1', 'clip2', 'clip3']].values.ravel())), DEV)[:2])
T = lambda r: torch.tensor(r, device=DEV)
row_of = {s: i for i, s in enumerate(sp.sample_id.values)}
ann = pd.read_csv(glob.glob(os.path.join(DATASET_DIR, '*', 'Hi-EF', 'annotation.csv'))[0], header=None, dtype=str).set_index(0)
print(f'{len(fit)} fit / {len(dv)} early-stopping / {len(te)} test samples; early-stopping episodes {sel}')
"""),
md("## Train (or load) the final models"),
code("""
import torch.nn.functional as F

def train_model(seed):
    # identical to partiset.train.train_eval, but returns the selected model
    seed_all(seed)
    model = PartiSetCore(FULL, B.FDIM, 9).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=HP['lr'], weight_decay=HP['wd'])
    tr, dev_ = T(fit), T(dv)
    y_dev = X.yb[dev_].cpu().numpy()
    best, best_state, bad = -1, None, 0
    for ep in range(HP['epochs']):
        model.train()
        perm = tr[torch.randperm(len(tr), device=DEV)]
        for i in range(0, len(perm), HP['batch']):
            j = perm[i:i + HP['batch']]
            logits, aux = model(X.index(j), train=True)
            loss = F.cross_entropy(logits, X.yb[j])
            for l, t, w in aux.values():
                if (t >= 0).any():
                    loss = loss + w * F.cross_entropy(l, t, ignore_index=-100)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        u = war_uar(predict(model, X, dev_).argmax(1), y_dev, 7)[1]
        if u > best:
            best, bad = u, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= HP['patience']:
                break
    model.load_state_dict(best_state)
    return model.eval()

MODELS = []
for s in SEEDS:
    path = f'{CKPT}/partiset_test_seed{s}.pt'
    if os.path.exists(path):
        m = PartiSetCore(FULL, B.FDIM, 9).to(DEV); m.load_state_dict(torch.load(path, map_location=DEV)); m.eval()
    else:
        m = train_model(s); torch.save(m.state_dict(), path)
    MODELS.append(m); print('seed', s, 'ready')

P_TEST = np.mean([predict(m, X, T(te)) for m in MODELS], 0)
w, u = war_uar(P_TEST.argmax(1), y[te])
print(f'test UAR {u:.2f}  WAR {w:.2f}   (paper: 25.24 / 36.43 with five seeds)')
for s, ref in PAPER_PARTISET.items():
    got = P_TEST[list(te).index(row_of[s])]
    print(s, 'max |difference| to the paper run:', np.abs(got - np.array(ref)).max().round(3))
"""),
md("## Helpers: inference with a modified listener slot, attention of the query, frames with the slot of every face"),
code("""
def batch_of(rows):
    return X.index(T(np.atleast_1d(rows)))

def modify(b, kind, donor=None):
    # kind: None | 'listener emptied' | 'listener = others' | 'listener from another sample'
    if kind is None:
        return b
    face, fmask, voi = b.face.clone(), b.fmask.clone(), b.voi.clone()
    if kind == 'listener emptied':
        fmask[:, 1] = False; voi[..., 2:4] = 0
    elif kind == 'listener = others':
        face[:, 1], fmask[:, 1], voi[..., 2:4] = face[:, 2], fmask[:, 2], voi[..., 4:6]
    elif kind == 'listener from another sample':
        face[:, 1], fmask[:, 1], voi[..., 2:4] = donor.face[:, 1], donor.fmask[:, 1], donor.voi[..., 2:4]
    return b._replace(face=face, fmask=fmask, voi=voi)

@torch.no_grad()
def probs(b):
    return np.mean([F.softmax(m(b)[0], -1).cpu().numpy() for m in MODELS], 0)

@torch.no_grad()
def query_attention(b):
    # attention of the query token over the 15 evidence tokens in the last encoder layer, averaged over heads and seeds
    out = []
    for m in MODELS:
        cap = {}
        h = m.enc.layers[-1].register_forward_pre_hook(lambda mod, a, kw: cap.update(x=a[0], kpm=kw.get('src_key_padding_mask')), with_kwargs=True)
        m(b); h.remove()
        lay = m.enc.layers[-1]
        xn = lay.norm1(cap['x'])
        _, att = lay.self_attn(xn, xn, xn, key_padding_mask=cap['kpm'], need_weights=True, average_attn_weights=True)
        out.append(att[:, 0, 1:].cpu().numpy())
    return np.mean(out, 0)            # [B, 15]: 9 face tokens (slot r, turn k at 3r+k), 3 speech, 3 scene

ROOTS = [os.path.join(r, 'video') for r in sorted(glob.glob(os.path.join(DATASET_DIR, '*', 'Hi-EF')))]
def video_of(clip):
    ep, num = clip.split('/')
    return next((p for r in ROOTS for p in [os.path.join(r, ep, num + '.mp4')] if os.path.exists(p)), None)

def frame_at(path, t):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * fps))); ok, fr = cap.read(); cap.release()
    return cv2.cvtColor(fr, cv2.COLOR_BGR2RGB) if ok else None

def slot_faces(n):
    # {(turn k, face index j): slot name} from the grouping of sample row n
    return {(k, j): 'ALO'[r] for (nn, r, k), (_, idx) in B.SLOT.items() if nn == n for j in idx}

def show_sample(sample, n_frames=3, save=None):
    n = row_of[sample]; r = sp.iloc[n]; sl = slot_faces(n)
    clips = [r.clip1, r.clip2, r.clip3]
    fig, axes = plt.subplots(3, n_frames, figsize=(4.2 * n_frames, 8.4))
    for k, c in enumerate(clips):
        faces = B.SH[c]['faces']; path = video_of(c)
        frames = sorted({faces[j]['frame'] for (kk, j) in sl if kk == k})
        pick = [frames[i] for i in np.linspace(0, len(frames) - 1, min(n_frames, len(frames))).astype(int)] if frames else []
        for i in range(n_frames):
            ax = axes[k, i]; ax.axis('off')
            if i >= len(pick) or path is None:
                continue
            fi = pick[i]
            js = [j for (kk, j) in sl if kk == k and faces[j]['frame'] == fi]
            img = frame_at(path, faces[js[0]]['t'])
            if img is None:
                continue
            H, W = img.shape[:2]; ax.imshow(img)
            for j in js:
                x1, y1, x2, y2 = faces[j]['box'] * np.array([W, H, W, H])
                s = sl[(k, j)]
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=3, ec=COL[s]))
                ax.text(x1, y1 - 6, s, color='white', fontsize=12, weight='bold', bbox=dict(fc=COL[s], ec='none', pad=1.5))
        sub = ann.at[c, 1] if c in ann.index else ''
        axes[k, 0].set_title(f'clip {"I II III".split()[k]}: "{sub}"', loc='left', fontsize=11)
    fig.legend(handles=[Patch(color=COL[s], label=l) for s, l in (('A', 'A: most visible in clip III'), ('L', 'L: second most visible (listener proxy)'), ('O', 'O: other participants'))],
               loc='lower center', ncol=3, frameon=False)
    fig.suptitle(f'{sample}: next speaker B in clip IV feels "{EMO[y[n]]}"  (hidden from the model)', x=0.01, ha='left', fontsize=13)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    if save: fig.savefig(f'{FIGS}/{save}.png', dpi=160)
    plt.show()

def bars(series, true, title, save=None):
    fig, ax = plt.subplots(figsize=(10, 3.6))
    x = np.arange(7); wdt = 0.8 / len(series)
    for i, (lab, p, c) in enumerate(series):
        ax.bar(x + (i - (len(series) - 1) / 2) * wdt, p, wdt * 0.95, color=c, label=lab)
    ax.set_xticks(x, [e + (' (true)' if i == true else '') for i, e in enumerate(EMO)])
    ax.get_xticklabels()[true].set_fontweight('bold')
    ax.set_ylabel('probability'); ax.set_ylim(0, 1); ax.legend(frameon=False); ax.set_title(title, loc='left')
    fig.tight_layout()
    if save: fig.savefig(f'{FIGS}/{save}.png', dpi=160)
    plt.show()
"""),
md("## Scene 1: the sample and its participants"),
code("""
show_sample(MAIN, save='scene1_sample')
"""),
md("## Scene 2: PartiSet vs. the ViT Baseline"),
code("""
n = row_of[MAIN]
p_ps = probs(batch_of(n))[0]
bars([('ViT Baseline (clip-level fusion)', np.array(BASELINE[MAIN]), COL['bl']), ('PartiSet (participant-level)', p_ps, COL['ps'])],
     y[n], f'{MAIN}: predicted emotion of the next speaker', save='scene2_compare')
print('ViT Baseline ->', EMO[int(np.argmax(BASELINE[MAIN]))], '| PartiSet ->', EMO[int(p_ps.argmax())], f'(p = {p_ps.max():.2f})', '| true:', EMO[y[n]])
"""),
md("## Scene 3: what if we change the listener?"),
code("""
# donor for the swap: a test sample from another episode whose listener slot is visible in clip III (fixed choice)
cand = [i for i in te if src[i] != src[n] and B.VIS[i]]
donor = random.Random(0).choice(cand)
b = batch_of(n); bd = batch_of(donor)
kinds = [None, 'listener emptied', 'listener = others', 'listener from another sample']
P = {k: probs(modify(b, k, bd))[0] for k in kinds}
bars([('own listener (PartiSet)', P[None], COL['ps']), ('listener emptied', P['listener emptied'], '#7f7f7f'),
      ('listener = others', P['listener = others'], COL['grey']), ('listener from another sample', P['listener from another sample'], '#d9d9d9')],
     y[n], f'{MAIN}: changing only the listener slot at inference', save='scene3_listener')
for k in kinds:
    print(f'{str(k or "own listener"):30s} -> {EMO[P[k].argmax()]:8s}  p(true = {EMO[y[n]]}) = {P[k][y[n]]:.2f}')
print('donor sample:', sp.sample_id.values[donor], '(episode', src[donor] + ')')
"""),
code("""
# the same changes on the whole test set (not only the demo sample); swaps use a fixed derangement of the test rows
from partiset.controls import _derangement
perm = np.array(te)[_derangement(len(te), 0)]
rows = []
for k in kinds:
    pk = []
    for i in range(0, len(te), 128):
        bt = batch_of(np.array(te[i:i + 128])); bdn = batch_of(perm[i:i + 128])
        pk.append(probs(modify(bt, k, bdn)))
    w_, u_ = war_uar(np.concatenate(pk).argmax(1), y[te])
    rows.append(dict(change=k or 'none (PartiSet)', UAR=round(u_, 2), WAR=round(w_, 2)))
print(pd.DataFrame(rows).to_string(index=False))
print('Note: these changes are applied to a model trained with the true listener; the report retrains a model under each change.')
"""),
md("## Scene 4 (optional): where does the model look?\n\nOn sample01332 the attention of the query is almost uniform over the tokens (0.04 to 0.08), so this scene shows little; the listener what-if of scene 3 is the clearer explanation."),
code("""
att = query_attention(b)[0]
face = att[:9].reshape(3, 3); ctx = att[9:].reshape(2, 3)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw=dict(width_ratios=[1, 1]))
for a, M, rl, t in ((ax[0], face, ['A', 'L', 'O'], 'participant tokens'), (ax[1], ctx, ['speech', 'scene'], 'context tokens')):
    im = a.imshow(M, cmap='Blues', vmin=0, vmax=att.max())
    a.set_xticks(range(3), ['clip I', 'clip II', 'clip III']); a.set_yticks(range(len(rl)), rl); a.set_title(t, loc='left')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            a.text(j, i, f'{M[i, j]:.2f}', ha='center', va='center', color='white' if M[i, j] > att.max() * 0.6 else 'black')
fig.suptitle(f'{MAIN}: attention of the query token (last layer, mean over heads and seeds)', x=0.01, ha='left')
fig.tight_layout(); fig.savefig(f'{FIGS}/scene4_attention.png', dpi=160); plt.show()
"""),
md("## Closing: an honest failure"),
code("""
show_sample(FAIL, save='scene5_failure_sample')
nf = row_of[FAIL]
p_f = probs(batch_of(nf))[0]
bars([('ViT Baseline', np.array(BASELINE[FAIL]), COL['bl']), ('PartiSet', p_f, COL['ps'])], y[nf],
     f'{FAIL}: both models predict happy; the responder is sad', save='scene5_failure')
"""),
]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'demo_partiset.ipynb')
json.dump(nb, open(out, 'w'), indent=1)
print('written', out)
