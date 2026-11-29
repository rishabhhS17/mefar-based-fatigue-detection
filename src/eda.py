"""Exploratory data analysis figures and statistics for the dataset chapter."""
import json, sys
import numpy as np
import pandas as pd
from style import plt, save, PALETTE, TEXT2
from data import E4_COLS, EEG_COLS, make_windows

TABLE, FIG = sys.argv[1], sys.argv[2]
df = pd.read_csv(TABLE)
info = pd.read_excel(sys.argv[3])
stats = {}

# ---- session-level labels -------------------------------------------------
sess = df.groupby(['subject', 'session']).agg(label=('label', 'first'), chalder=('chalder', 'first'),
                                              secs=('t', 'size')).reset_index()
stats['sessions'] = len(sess)
stats['fatigued_sessions'] = int(sess.label.sum())
stats['fatigued_by_session'] = sess.groupby('session').label.sum().to_dict()
stats['secs_total'] = int(len(df))
stats['secs_per_session'] = dict(mean=float(sess.secs.mean()), min=int(sess.secs.min()), max=int(sess.secs.max()))
stats['label_share_seconds'] = float(df.label.mean())
both = sess.pivot(index='subject', columns='session', values='label')
stats['subjects_fatigued_both'] = int(((both.morning == 1) & (both.evening == 1)).sum())
stats['subjects_fatigued_none'] = int(((both.morning == 0) & (both.evening == 0)).sum())
# time-of-day rule: predict fatigued iff evening
tod = ((sess.session == 'evening').astype(int) == sess.label).mean()
stats['time_of_day_rule_session_acc'] = float(tod)
stats['age'] = dict(mean=float(info.age.mean()), min=int(info.age.min()), max=int(info.age.max()))
stats['gender'] = info.gender.value_counts().to_dict()

# Figure: Chalder scores per subject, morning vs evening
fig, ax = plt.subplots(figsize=(6.4, 2.6))
x = np.arange(1, 24)
m = info['morning-mental fatigue state'].values
e = info['evening-mental fatigue state'].values
for i in range(23):
    ax.plot([x[i] - 0.15, x[i] + 0.15], [m[i], e[i]], color='#cccccc', lw=1, zorder=1)
ax.scatter(x - 0.15, m, s=26, color=PALETTE[0], label='Morning session', zorder=2, edgecolor='white', linewidth=0.8)
ax.scatter(x + 0.15, e, s=26, color=PALETTE[1], label='Evening session', zorder=3, edgecolor='white', linewidth=0.8)
ax.axhline(12, color=TEXT2, lw=1, ls='--')
ax.text(0.5, 11.6, 'fatigue threshold = 12', ha='left', va='top', fontsize=8, color=TEXT2)
ax.set_xticks(x)
ax.set_xlabel('Participant')
ax.set_ylabel('Chalder Fatigue Scale score')
ax.set_xlim(0.3, 23.7)
ax.legend(loc='upper center', bbox_to_anchor=(0.5, 1.18), ncol=2)
save(fig, f'{FIG}/fig_chalder.png')

# Figure: example raw signals, one participant, morning (not fatigued) vs evening (fatigued)
subj = 1
fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.2))
for ax, c, unit in zip(axes, ['HR', 'EDA', 'TEMP'], ['beats/min', 'µS', '°C']):
    for sname, col, lab in [('morning', PALETTE[0], 'Morning (not fatigued)'), ('evening', PALETTE[1], 'Evening (fatigued)')]:
        g = df[(df.subject == subj) & (df.session == sname)]
        ax.plot(g.t / 60, g[c], color=col, lw=1.2, label=lab)
    ax.set_title(f'{c} ({unit})', fontsize=10)
    ax.set_xlabel('Time (min)')
axes[0].legend(loc='upper center', bbox_to_anchor=(1.75, 1.42), ncol=2)
fig.tight_layout()
save(fig, f'{FIG}/fig_signals.png')

# Figure: lag-1 autocorrelation per channel (median over 46 sessions)
cols = E4_COLS + EEG_COLS
ac = {c: [] for c in cols}
for _, g in df.groupby(['subject', 'session']):
    for c in cols:
        v = g[c].to_numpy(float)
        if v.std() > 0:
            ac[c].append(np.corrcoef(v[:-1], v[1:])[0, 1])
med = {c: float(np.median(ac[c])) for c in cols}
stats['lag1_autocorr_median'] = med
fig, ax = plt.subplots(figsize=(6.4, 2.4))
colors = [PALETTE[0]] * len(E4_COLS) + [PALETTE[1]] * len(EEG_COLS)
ax.bar(range(len(cols)), [med[c] for c in cols], color=colors, width=0.7)
ax.set_xticks(range(len(cols)))
ax.set_xticklabels(cols, rotation=45, ha='right')
ax.set_ylabel('Lag-1 autocorrelation')
ax.set_ylim(-0.1, 1.05)
ax.axhline(0, color=TEXT2, lw=0.8)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=PALETTE[0], label='Empatica E4 wristband'),
                   Patch(color=PALETTE[1], label='NeuroSky EEG headset')], loc='upper right')
save(fig, f'{FIG}/fig_autocorr.png')

# EEG sanity numbers on raw file of one session
raw = pd.read_csv(sys.argv[4], skipinitialspace=True)
raw.columns = [c.strip() for c in raw.columns]
bands = ['Delta', 'Theta', 'Alpha1', 'Alpha2', 'Beta1', 'Beta2', 'Gamma1', 'Gamma2']
stats['eeg_band_medians_example'] = raw[bands].median().round(0).to_dict()
cm = raw[bands].corr().values
stats['eeg_interband_corr_abs_mean'] = float(np.abs(cm[np.triu_indices(8, 1)]).mean())
from scipy import stats as st
stats['attention_ks_uniform_p'] = float(st.kstest((raw['Attention'] - 0.5) / 100, 'uniform').pvalue)

# session-level means by label, wristband channels
sm = df.groupby(['subject', 'session', 'label'])[E4_COLS].mean().reset_index()
stats['session_means_by_label'] = sm.groupby('label')[['HR', 'EDA', 'TEMP']].mean().round(2).to_dict()
stats['temp_by_session'] = df.groupby('session')['TEMP'].mean().round(2).to_dict()

for win in [10, 30, 60]:
    X, y, s, _ = make_windows(df, cols, win=win, stride=10)
    stats[f'windows_w{win}'] = int(len(y))
stats['window_share_fatigued_w30'] = float(make_windows(df, cols, 30, 10)[1].mean())
json.dump(stats, open(f'{FIG}/../eda_stats.json', 'w'), indent=1, default=str)
print(json.dumps(stats, indent=1, default=str))
