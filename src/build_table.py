"""Rebuild a 1 Hz MEFAR table from the raw recordings, keeping subject and session IDs.

MEFAR_DOWN.csv (the official 1 Hz release) has no participant or session column,
so a subject-independent split is impossible on it. This script rebuilds an
equivalent 1 Hz table straight from the raw Empatica E4 and NeuroSky files.
"""
import sys, numpy as np, pandas as pd
from pathlib import Path

RAW = Path(sys.argv[1])          # folder containing subject_1 ... subject_23 + general_info.xlsx
OUT = Path(sys.argv[2])          # output csv
THRESH = 12                      # Chalder score >= 12 -> fatigued (dataset authors' rule)
EEG_COLS = ['Delta', 'Theta', 'Alpha1', 'Alpha2', 'Beta1', 'Beta2',
            'Gamma1', 'Gamma2', 'Attention', 'Meditation']


def read_e4(path, t0=None):
    """E4 csv: row 0 = start unix time, row 1 = sample rate, rest = samples.
    Returns per-second means indexed by seconds since t0 (session start)."""
    raw = pd.read_csv(path, header=None)
    start, fs = float(raw.iloc[0, 0]), float(raw.iloc[1, 0])
    data = raw.iloc[2:].astype(float).reset_index(drop=True)
    sec = (np.arange(len(data)) // fs).astype(int)   # which second each sample falls in
    out = data.groupby(sec).mean()                   # mean per second -> 1 Hz
    if t0 is not None:
        out.index = out.index + int(round(start - t0))   # e.g. HR starts ~10 s late
    return out


def build_session(folder):
    parts = {}
    t0 = float(pd.read_csv(folder / 'BVP.csv', header=None).iloc[0, 0])
    parts['BVP'] = read_e4(folder / 'BVP.csv', t0).iloc[:, 0]
    parts['EDA'] = read_e4(folder / 'EDA.csv', t0).iloc[:, 0]
    parts['TEMP'] = read_e4(folder / 'TEMP.csv', t0).iloc[:, 0]
    acc = read_e4(folder / 'ACC.csv', t0)
    parts['AccX'], parts['AccY'], parts['AccZ'] = acc[0], acc[1], acc[2]
    parts['HR'] = read_e4(folder / 'HR.csv', t0).iloc[:, 0]
    eeg = pd.read_csv(folder / 'EEG.csv', skipinitialspace=True)
    eeg.columns = [c.strip() for c in eeg.columns]
    eeg['sec'] = np.floor(eeg['time']).astype(int)
    eeg_1hz = eeg.groupby('sec')[EEG_COLS].mean()
    for c in EEG_COLS:
        parts[c] = eeg_1hz[c]
    df = pd.DataFrame(parts)
    # keep only the span where every stream has data, then fill short gaps
    start = max(s.first_valid_index() for s in parts.values())
    end = min(s.last_valid_index() for s in parts.values())
    df = df.loc[start:end]
    df = df.reindex(range(start, end + 1)).interpolate(limit_direction='both')
    return df


def main():
    info = pd.read_excel(RAW / 'general_info.xlsx')
    frames = []
    for _, r in info.iterrows():
        sid = int(str(r['subjects']).strip('S'))
        for sess, col in [('1.morning', 'morning-mental fatigue state'),
                          ('2.evening', 'evening-mental fatigue state')]:
            df = build_session(RAW / f'subject_{sid}' / sess)
            df.insert(0, 't', np.arange(len(df)))
            df.insert(0, 'session', 'morning' if 'morning' in sess else 'evening')
            df.insert(0, 'subject', sid)
            df['chalder'] = r[col]
            df['label'] = int(r[col] >= THRESH)
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT, index=False)
    print(out.shape)
    print(out.groupby(['subject', 'session']).size().describe())
    print(out['label'].value_counts())


if __name__ == '__main__':
    main()
