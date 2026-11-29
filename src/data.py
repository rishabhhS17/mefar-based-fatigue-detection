"""Loading, scaling and sliding-window segmentation for the rebuilt MEFAR 1 Hz table."""
import numpy as np
import pandas as pd

E4_COLS = ['BVP', 'EDA', 'TEMP', 'AccX', 'AccY', 'AccZ', 'HR']
EEG_COLS = ['Delta', 'Theta', 'Alpha1', 'Alpha2', 'Beta1', 'Beta2',
            'Gamma1', 'Gamma2', 'Attention', 'Meditation']
BAND_COLS = EEG_COLS[:8]
ALL_COLS = E4_COLS + EEG_COLS
MODALITIES = {'all': ALL_COLS, 'e4': E4_COLS, 'eeg': EEG_COLS}


def load_table(path):
    df = pd.read_csv(path)
    # band powers and EDA are heavily right-skewed -> log1p before z-scoring
    for c in BAND_COLS + ['EDA']:
        df[c] = np.log1p(df[c].clip(lower=0))
    return df


def make_windows(df, cols, win=30, stride=10):
    """Cut each (subject, session) recording into windows of `win` seconds.
    Windows never cross a session boundary. Every window takes its session's label."""
    X, y, subj, sess_id = [], [], [], []
    for (s, sess), g in df.groupby(['subject', 'session'], sort=True):
        arr = g[cols].to_numpy(np.float32)
        lab = int(g['label'].iloc[0])
        for start in range(0, len(arr) - win + 1, stride):
            X.append(arr[start:start + win])
            y.append(lab)
            subj.append(s)
            sess_id.append(f'{s}_{sess}')
    return np.stack(X), np.array(y), np.array(subj), np.array(sess_id)


class Scaler:
    """Per-channel z-score fitted on training windows only."""
    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu = flat.mean(0)
        self.sd = flat.std(0) + 1e-8
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)
