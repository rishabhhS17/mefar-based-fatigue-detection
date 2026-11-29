"""Render numbered equations as PNG images (STIX math font, close to Times)."""
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'mathtext.fontset': 'stix', 'font.family': 'STIXGeneral'})
OUT = sys.argv[1]

EQS = {
    'eq_log': r'$x^{\prime} = \ln(1 + x)$',
    'eq_z': r'$z = \dfrac{x - \mu_{train}}{\sigma_{train}}$',
    'eq_conv': r'$h_t^{(f)} = \mathrm{ReLU}\left(\sum_{i=0}^{k-1}\sum_{c=1}^{C} w_{i,c}^{(f)}\, x_{t+i,\,c} + b^{(f)}\right)$',
    'eq_gates': r'$f_t = \sigma(W_f[h_{t-1}, x_t] + b_f),\quad i_t = \sigma(W_i[h_{t-1}, x_t] + b_i),\quad o_t = \sigma(W_o[h_{t-1}, x_t] + b_o)$',
    'eq_cell': r'$c_t = f_t \odot c_{t-1} + i_t \odot \tanh(W_c[h_{t-1}, x_t] + b_c)$',
    'eq_hidden': r'$h_t = o_t \odot \tanh(c_t)$',
    'eq_score': r'$e_t = v^{\top} \tanh(W h_t + b)$',
    'eq_alpha': r'$\alpha_t = \dfrac{\exp(e_t)}{\sum_{j=1}^{T} \exp(e_j)}$',
    'eq_context': r'$c = \sum_{t=1}^{T} \alpha_t\, h_t$',
    'eq_selfatt': r'$\mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\dfrac{Q K^{\top}}{\sqrt{d_k}}\right) V$',
    'eq_acc': r'$\mathrm{Accuracy} = \dfrac{TP + TN}{TP + TN + FP + FN}$',
    'eq_prec': r'$\mathrm{Precision} = \dfrac{TP}{TP + FP}$',
    'eq_rec': r'$\mathrm{Recall} = \dfrac{TP}{TP + FN}$',
    'eq_f1': r'$F_1 = \dfrac{2 \times \mathrm{Precision} \times \mathrm{Recall}}{\mathrm{Precision} + \mathrm{Recall}}$',
}

for name, tex in EQS.items():
    fig = plt.figure(figsize=(0.01, 0.01))
    fig.text(0, 0, tex, fontsize=13)
    fig.savefig(f'{OUT}/{name}.png', dpi=300, bbox_inches='tight', pad_inches=0.03, transparent=False, facecolor='white')
    plt.close(fig)
print('equations done')
