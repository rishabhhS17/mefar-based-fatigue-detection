"""Result figures for Chapter 4."""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve, confusion_matrix
from style import plt, save, PALETTE, MODEL_ORDER, MODEL_COLOR, TEXT, TEXT2

FIG = 'out/figs'
res = pd.read_json('out/results.jsonl', lines=True)
main = res[res.tag == 'main']


def preds(proto, m):
    if proto == 'P1':
        z = np.load(f'out/preds/pred_main_P1_{m}_f0.npz')
        return z['y'], z['p']
    ys, ps = [], []
    for k in range(5):
        z = np.load(f'out/preds/pred_main_P2_{m}_f{k}.npz')
        ys.append(z['y']); ps.append(z['p'])
    return np.concatenate(ys), np.concatenate(ps)


# ---- Fig: P1 vs P2 comparison ----
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.7))
x = np.arange(len(MODEL_ORDER))
for ax, met, lab, scale in [(axes[0], 'f1', 'F1-score (%)', 100), (axes[1], 'auc', 'AUC', 1)]:
    for j, (proto, col) in enumerate([('P1', PALETTE[0]), ('P2', PALETTE[1])]):
        g = main[main.protocol == proto].groupby('model')[met]
        mu = g.mean().reindex(MODEL_ORDER) * scale
        sd = g.std(ddof=0).reindex(MODEL_ORDER) * scale
        ax.bar(x + (j - 0.5) * 0.38, mu, 0.36, color=col, label=f'{proto}', yerr=sd,
               error_kw=dict(ecolor=TEXT2, lw=0.8, capsize=2))
    ax.axhline(50 * scale / 100 if met == 'f1' else 0.5, color=TEXT2, lw=0.9, ls='--')
    ax.set_xticks(x)
    ax.set_xticklabels(MODEL_ORDER, rotation=40, ha='right')
    ax.set_ylabel(lab)
    ax.set_ylim(0, 100 if met == 'f1' else 1.0)
axes[0].text(-0.45, 51, 'chance', fontsize=8, color=TEXT2, ha='left', va='bottom')
axes[0].legend(loc='upper left', ncol=2, bbox_to_anchor=(0.0, 1.16))
fig.tight_layout()
save(fig, f'{FIG}/fig_compare.png')

# ---- Fig: confusion matrices ----
fig, axes = plt.subplots(1, 4, figsize=(6.8, 2.0))
cases = [('P1', '1D-CNN'), ('P1', 'CNN-BiLSTM-Att'), ('P2', '1D-CNN'), ('P2', 'CNN-BiLSTM-Att')]
for ax, (proto, m) in zip(axes, cases):
    y, p = preds(proto, m)
    cm = confusion_matrix(y, (p >= 0.5).astype(int))
    rowp = cm / cm.sum(1, keepdims=True)
    ax.imshow(rowp, cmap='Blues', vmin=0, vmax=1)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f'{cm[i, j]}\n{100 * rowp[i, j]:.0f}%', ha='center', va='center', fontsize=7.5,
                    color='white' if rowp[i, j] > 0.6 else TEXT)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(['Not fat.', 'Fatigued'], fontsize=7.5)
    ax.set_yticklabels(['Not fat.', 'Fatigued'] if ax is axes[0] else ['', ''], fontsize=7.5)
    ax.set_title(f'{m}\n{proto}', fontsize=8.5)
    ax.set_xlabel('Predicted', fontsize=8)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
axes[0].set_ylabel('Actual', fontsize=8)
fig.tight_layout()
save(fig, f'{FIG}/fig_confusion.png')

# ---- Fig: ROC curves ----
fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for ax, proto in zip(axes, ['P1', 'P2']):
    for m in MODEL_ORDER:
        y, p = preds(proto, m)
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=MODEL_COLOR[m], lw=1.4, label=m)
    ax.plot([0, 1], [0, 1], color=TEXT2, lw=0.9, ls='--')
    ax.set_title('P1: random split' if proto == 'P1' else 'P2: participants held out (pooled folds)', fontsize=9.5)
    ax.set_xlabel('False positive rate')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
axes[0].set_ylabel('True positive rate')
axes[1].legend(loc='lower right', fontsize=7.5)
fig.tight_layout()
save(fig, f'{FIG}/fig_roc.png')

# ---- Fig: training curves of the proposed model ----
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.4))
for ax, (fname, title) in zip(axes, [('hist_main_P1_CNN-BiLSTM-Att_s0_f0.npz', 'P1: random split'),
                                     ('hist_main_P2_CNN-BiLSTM-Att_s0_f0.npz', 'P2: fold 1')]):
    h = np.load(f'out/preds/{fname}')
    ep = np.arange(1, len(h['loss']) + 1)
    ax.plot(ep, h['loss'], color=PALETTE[0], label='training loss')
    ax.plot(ep, h['val_loss'], color=PALETTE[1], label='validation loss')
    best = int(np.argmin(h['val_loss'])) + 1
    ax.axvline(best, color=TEXT2, lw=0.8, ls=':')
    top = max(h['val_loss'].max(), h['loss'].max()) * 1.08
    ax.set_ylim(0, top)
    ax.text(best + 0.2, top * 0.97, f'best epoch {best}', fontsize=8, color=TEXT2, va='top')
    ax.set_title(title, fontsize=9.5)
    ax.set_xlabel('Epoch')
axes[0].set_ylabel('Binary cross-entropy')
axes[1].legend(loc='center right', fontsize=8)
fig.tight_layout()
save(fig, f'{FIG}/fig_curves.png')

# ---- Fig: AUC per P2 fold ----
fig, ax = plt.subplots(figsize=(6.4, 2.4))
f = main[main.protocol == 'P2'].groupby(['model', 'fold']).auc.mean().unstack()
for k in range(5):
    ax.scatter(x + (k - 2) * 0.1, f.reindex(MODEL_ORDER)[k], s=22, color=PALETTE[k],
               label=f'Fold {k + 1}', edgecolor='white', linewidth=0.6, zorder=3)
ax.axhline(0.5, color=TEXT2, lw=0.9, ls='--')
ax.set_xticks(x)
ax.set_xticklabels(MODEL_ORDER, rotation=30, ha='right')
ax.set_ylabel('AUC on held-out participants')
ax.set_ylim(0.25, 0.95)
ax.legend(ncol=5, loc='upper center', bbox_to_anchor=(0.5, 1.2), fontsize=8)
save(fig, f'{FIG}/fig_folds.png')
print('result figures done')
