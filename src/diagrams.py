"""Block diagrams for the methodology chapter (drawn, not copied from papers)."""
import sys
from matplotlib.patches import FancyBboxPatch, Rectangle
from style import plt, save, PALETTE, TEXT, TEXT2

FIG = sys.argv[1]
BLUE, ORANGE, AQUA, GREY = PALETTE[0], PALETTE[1], PALETTE[2], '#9a9a9a'


def box(ax, x, y, w, h, text, fc='#eef4fc', ec=BLUE, fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.02,rounding_size=0.08',
                                fc=fc, ec=ec, lw=1.1))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs, color=TEXT,
            fontweight='bold' if bold else 'normal', linespacing=1.25)


def arrow(ax, x1, y1, x2, y2):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='-|>', color=TEXT2, lw=1.1, shrinkA=0, shrinkB=0))


def blank(w, h):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis('off')
    return fig, ax


# ---- 1. system architecture -------------------------------------------------
fig, ax = blank(6.6, 3.3)
top = [('MEFAR raw files\n23 participants\n46 sessions', '#f6f6f6', GREY),
       ('Align E4 + EEG\nto a 1 Hz grid\n(per session)', '#eef4fc', BLUE),
       ('Clean & scale\ninterpolate gaps,\nlog1p, z-score', '#eef4fc', BLUE),
       ('Sliding windows\n30 s, stride 10 s\n8,900 windows', '#eef4fc', BLUE)]
bot = [('Evaluation protocol\nP1: random split\nP2: by participant', '#fff3ec', ORANGE),
       ('Seven DL models\nDNN, 1D-CNN, LSTM,\nGRU, CNN-LSTM,\nCNN-BiLSTM-Att,\nTransformer', '#e8f8f4', AQUA),
       ('Metrics\nAccuracy, Precision,\nRecall, F1,\nROC-AUC', '#eef4fc', BLUE),
       ('Comparison,\nablation and\ncost analysis', '#f6f6f6', GREY)]
w, h, gap = 1.42, 1.0, 0.25
for i, (t, fc, ec) in enumerate(top):
    x = 0.1 + i * (w + gap)
    box(ax, x, 2.05, w, h, t, fc, ec)
    if i < 3:
        arrow(ax, x + w, 2.55, x + w + gap, 2.55)
for i, (t, fc, ec) in enumerate(bot):
    x = 0.1 + i * (w + gap)
    box(ax, x, 0.15, w, 1.15, t, fc, ec, fs=8)
    if i < 3:
        arrow(ax, x + w, 0.75, x + w + gap, 0.75)
xr = 0.1 + 3 * (w + gap) + w / 2
xl = 0.1 + w / 2
ax.plot([xr, xr, xl], [2.05, 1.67, 1.67], color=TEXT2, lw=1.1)
arrow(ax, xl, 1.67, xl, 1.32)
save(fig, f'{FIG}/fig_architecture.png')

# ---- 2. sliding windows -----------------------------------------------------
fig, ax = blank(6.6, 1.9)
ax.add_patch(Rectangle((0.3, 1.25), 6.0, 0.3, fc='#f2f2f2', ec=GREY))
ax.text(3.3, 1.4, 'One session (about 33 min at 1 Hz, label taken from that session\'s Chalder score)',
        ha='center', va='center', fontsize=8.5)
scale = 6.0 / 120
for k, c in enumerate([BLUE, ORANGE, AQUA, PALETTE[6]]):
    x0 = 0.3 + k * 10 * scale
    y0 = 0.95 - k * 0.2
    ax.add_patch(Rectangle((x0, y0), 30 * scale, 0.14, fc=c, ec='white', lw=0.8, alpha=0.9))
    ax.text(x0 + 30 * scale + 0.06, y0 + 0.07, f'window {k + 1}', va='center', fontsize=8)
ax.text(4.1, 0.55, '... continues to the end of the session\n(windows never cross into another session)',
        fontsize=8, va='center', color=TEXT2)
ax.annotate('', xy=(0.3, 0.12), xytext=(0.3 + 30 * scale, 0.12), arrowprops=dict(arrowstyle='<->', color=TEXT2, lw=0.9))
ax.text(0.3 + 15 * scale, 0.0, '30 s window', ha='center', va='center', fontsize=8)
ax.annotate('', xy=(0.3 + 30 * scale + 0.2, 0.12), xytext=(0.3 + 40 * scale + 0.2, 0.12), arrowprops=dict(arrowstyle='<->', color=TEXT2, lw=0.9))
ax.text(0.3 + 35 * scale + 0.2, 0.0, '10 s stride', ha='center', va='center', fontsize=8)
save(fig, f'{FIG}/fig_windows.png')

# ---- 3. evaluation protocols ------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
import numpy as np
rng = np.random.default_rng(3)
ax = axes[0]
ax.set_title('P1: random window split', fontsize=10)
for p in range(23):
    test = rng.random(12) < 0.2
    for j in range(12):
        ax.add_patch(Rectangle((j, 22 - p), 0.9, 0.8, fc=ORANGE if test[j] else BLUE, ec='white', lw=0.3))
ax.set_xlim(0, 12); ax.set_ylim(0, 23); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_xlabel('windows of each participant'); ax.set_ylabel('participant')
for s in ax.spines.values(): s.set_visible(False)
ax = axes[1]
ax.set_title('P2: participants held out (one fold)', fontsize=10)
test_p = {1, 6, 11, 16, 21}
for p in range(23):
    for j in range(12):
        ax.add_patch(Rectangle((j, 22 - p), 0.9, 0.8, fc=ORANGE if p in test_p else BLUE, ec='white', lw=0.3))
ax.set_xlim(0, 12); ax.set_ylim(0, 23); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.set_xlabel('windows of each participant')
for s in ax.spines.values(): s.set_visible(False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=BLUE, label='training'), Patch(color=ORANGE, label='testing')],
           loc='lower center', ncol=2, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout()
save(fig, f'{FIG}/fig_protocols.png')

# ---- 4. proposed CNN-BiLSTM-Attention model ---------------------------------
fig, ax = blank(6.6, 1.9)
blocks = [('Input\n30 × 17', '#f6f6f6', GREY),
          ('Conv1D\n32 filters, k=5\nBN + ReLU', '#eef4fc', BLUE),
          ('Conv1D\n64 filters, k=3\nBN + ReLU\nMaxPool', '#eef4fc', BLUE),
          ('BiLSTM\n2 × 32 units\n15 × 64', '#e8f8f4', AQUA),
          ('Additive\nattention\npooling', '#fff3ec', ORANGE),
          ('Dropout\nDense 32\nSigmoid', '#f6f6f6', GREY)]
w, gap = 1.0, 0.1
for i, (t, fc, ec) in enumerate(blocks):
    x = 0.05 + i * (w + gap)
    box(ax, x, 0.45, w, 1.15, t, fc, ec, fs=7.8)
    if i < len(blocks) - 1:
        arrow(ax, x + w, 1.02, x + w + gap, 1.02)
ax.text(3.3, 0.12, 'local patterns  →  temporal context in both directions  →  weighting of informative seconds',
        ha='center', fontsize=8, color=TEXT2)
save(fig, f'{FIG}/fig_proposed.png')
print('diagrams done')
