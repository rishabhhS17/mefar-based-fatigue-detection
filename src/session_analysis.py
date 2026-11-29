"""Session-level view of the P2 predictions (seed 0): session accuracy and within-person ranking."""
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ORDER = ['DNN', '1D-CNN', 'LSTM', 'GRU', 'CNN-LSTM', 'CNN-BiLSTM-Att', 'Transformer']
out = {}
for m in ORDER:
    d = pd.concat([pd.DataFrame({k: v for k, v in np.load(f'out/preds/pred_main_P2_{m}_f{f}.npz').items()}) for f in range(5)])
    s = d.groupby('sess').agg(y=('y', 'first'), p=('p', 'mean'), subj=('subj', 'first')).reset_index()
    s['tod'] = s.sess.str.split('_').str[1]
    sess_acc = float(((s.p >= 0.5).astype(int) == s.y).mean())
    # participants whose two sessions have different labels
    wins, n = 0, 0
    for subj, g in s.groupby('subj'):
        if g.y.nunique() == 2:
            n += 1
            wins += int(g[g.y == 1].p.iloc[0] > g[g.y == 0].p.iloc[0])
    evening_bias = float(s[s.tod == 'evening'].p.mean() - s[s.tod == 'morning'].p.mean())
    out[m] = dict(window_auc_pooled=float(roc_auc_score(d.y, d.p)), session_acc=sess_acc,
                  pair_correct=wins, pair_total=n, evening_minus_morning_p=evening_bias)
    print(m, out[m])
json.dump(out, open('out/session_analysis.json', 'w'), indent=1)
