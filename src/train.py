"""Run one experiment grid and append results (one JSON line per run).

P1 = random window-level 80/20 split (what earlier MEFAR papers did)
P2 = 5-fold cross-validation grouped by subject (test people never seen in training)
"""
import argparse, json, os, time
os.environ.setdefault('KERAS_BACKEND', 'tensorflow')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
import numpy as np
import keras
import tensorflow as tf
from sklearn.model_selection import train_test_split, GroupKFold, GroupShuffleSplit
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score)
from sklearn.utils.class_weight import compute_class_weight

from data import load_table, make_windows, Scaler, MODALITIES
from models import MODELS

tf.config.threading.set_intra_op_parallelism_threads(int(os.environ.get('THREADS', '2')))
tf.config.threading.set_inter_op_parallelism_threads(1)


def metrics(y, p):
    yhat = (p >= 0.5).astype(int)
    return dict(acc=accuracy_score(y, yhat), prec=precision_score(y, yhat, zero_division=0),
                rec=recall_score(y, yhat, zero_division=0), f1=f1_score(y, yhat, zero_division=0),
                auc=roc_auc_score(y, p) if len(set(y)) > 1 else float('nan'))


def fit_eval(model_name, Xtr, ytr, Xva, yva, Xte, yte, seed, epochs, save_hist=None):
    keras.utils.set_random_seed(seed)
    sc = Scaler().fit(Xtr)
    Xtr, Xva, Xte = sc.transform(Xtr), sc.transform(Xva), sc.transform(Xte)
    model = MODELS[model_name](Xtr.shape[1:])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss='binary_crossentropy',
                  metrics=['accuracy'])
    cw = compute_class_weight('balanced', classes=np.array([0, 1]), y=ytr)
    es = keras.callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True)
    t0 = time.time()
    h = model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=epochs, batch_size=64,
                  class_weight={0: cw[0], 1: cw[1]}, callbacks=[es], verbose=0)
    train_s = time.time() - t0
    p = model.predict(Xte, batch_size=256, verbose=0).ravel()
    # latency: single-window prediction on CPU, averaged
    one = Xte[:1]
    model(one, training=False)
    t1 = time.time()
    for _ in range(50):
        model(one, training=False)
    lat_ms = (time.time() - t1) / 50 * 1000
    out = metrics(yte, p)
    out.update(params=int(model.count_params()), train_s=train_s,
               epochs_run=len(h.history['loss']), latency_ms=lat_ms)
    if save_hist:
        np.savez(save_hist, loss=h.history['loss'], val_loss=h.history['val_loss'],
                 acc=h.history['accuracy'], val_acc=h.history['val_accuracy'])
    return out, p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--table', default='out/mefar_1hz.csv')
    ap.add_argument('--protocol', choices=['P1', 'P2'], required=True)
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--modality', default='all')
    ap.add_argument('--win', type=int, default=30)
    ap.add_argument('--stride', type=int, default=10)
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--tag', default='main')
    ap.add_argument('--out', default='out/results.jsonl')
    ap.add_argument('--preds', default='out/preds')
    a = ap.parse_args()

    df = load_table(a.table)
    X, y, subj, sess = make_windows(df, MODALITIES[a.modality], a.win, a.stride)
    print(f'windows={X.shape} fatigued={y.mean():.3f}', flush=True)
    os.makedirs(a.preds, exist_ok=True)
    seeds = [int(s) for s in a.seeds.split(',')]

    for m in a.models.split(','):
        for seed in seeds:
            if a.protocol == 'P1':
                idx = np.arange(len(y))
                tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=42)
                tr, va = train_test_split(tr, test_size=0.1, stratify=y[tr], random_state=seed)
                folds = [(tr, va, te)]
            else:
                folds = []
                for tr, te in GroupKFold(n_splits=5).split(X, y, subj):
                    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
                    itr, iva = next(gss.split(tr, y[tr], subj[tr]))
                    folds.append((tr[itr], tr[iva], te))
            for k, (tr, va, te) in enumerate(folds):
                hist = f'{a.preds}/hist_{a.tag}_{a.protocol}_{m}_s{seed}_f{k}.npz' if seed == seeds[0] else None
                res, p = fit_eval(m, X[tr], y[tr], X[va], y[va], X[te], y[te], seed, a.epochs, hist)
                if seed == seeds[0]:
                    np.savez(f'{a.preds}/pred_{a.tag}_{a.protocol}_{m}_f{k}.npz',
                             y=y[te], p=p, subj=subj[te], sess=sess[te])
                res.update(model=m, protocol=a.protocol, seed=seed, fold=k, tag=a.tag,
                           modality=a.modality, win=a.win, n_train=len(tr), n_test=len(te))
                with open(a.out, 'a') as f:
                    f.write(json.dumps(res) + '\n')
                print(f"{a.tag} {a.protocol} {m} s{seed} f{k}: acc={res['acc']:.3f} f1={res['f1']:.3f} "
                      f"auc={res['auc']:.3f} ep={res['epochs_run']} t={res['train_s']:.0f}s", flush=True)


if __name__ == '__main__':
    main()
