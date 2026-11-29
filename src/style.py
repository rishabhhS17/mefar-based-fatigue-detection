"""Shared matplotlib style for report figures (print, light background)."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PALETTE = ['#257de0', '#f47230', '#00b894', '#f2a600', '#ee7fac', '#008a17', '#6a4ce2', '#ec4647']
TEXT, TEXT2, GRID = '#191919', '#666666', '#e6e6e6'
MODEL_ORDER = ['DNN', '1D-CNN', 'LSTM', 'GRU', 'CNN-LSTM', 'CNN-BiLSTM-Att', 'Transformer']
MODEL_COLOR = dict(zip(MODEL_ORDER, PALETTE))

plt.rcParams.update({
    'font.family': 'Liberation Serif', 'font.size': 10, 'axes.titlesize': 11,
    'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 9,
    'axes.edgecolor': TEXT2, 'axes.labelcolor': TEXT, 'xtick.color': TEXT2, 'ytick.color': TEXT2,
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True,
    'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'legend.frameon': False, 'figure.dpi': 200, 'savefig.dpi': 200, 'savefig.bbox': 'tight',
    'lines.linewidth': 2,
})


def save(fig, path):
    fig.savefig(path, facecolor='white')
    plt.close(fig)
