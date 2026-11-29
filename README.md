# Biosignal-Based Fatigue Detection Using Comparative Deep Learning Architectures

B.Tech Minor Project, Department of Computer Science and Engineering, Birla Institute of Technology, Mesra
Rishabh Singh (BTECH/10313/23) · Mentor: Dr. Sanchita Paul

This project compares seven deep learning models for detecting mental fatigue from wearable
biosignals in the public **MEFAR** dataset (Empatica E4 wristband + NeuroSky EEG headband,
23 workers, one morning and one evening session each). Every model is tested two ways:

- **P1, random split:** 80:20 split of 30-second clips; test clips come from people seen in training
- **P2, subject-independent:** 5-fold cross-validation grouped by participant; test people are never seen in training

## Main results

| Model | P1 accuracy (%) | P1 AUC | P2 accuracy (%) | P2 AUC | Parameters |
|---|---|---|---|---|---|
| DNN | 78.99 | 0.871 | 55.10 | 0.609 | 75,777 |
| 1D-CNN | **93.90** | **0.984** | 56.22 | 0.616 | 23,809 |
| LSTM | 91.54 | 0.969 | 53.82 | 0.605 | 23,105 |
| GRU | 90.60 | 0.963 | 55.37 | 0.603 | 18,049 |
| CNN-LSTM | 92.66 | 0.977 | 53.10 | 0.637 | 44,481 |
| CNN-BiLSTM-Attention (proposed) | 91.61 | 0.973 | 52.51 | **0.641** | 40,513 |
| Transformer | 89.33 | 0.956 | 53.50 | 0.625 | 19,713 |

P1: mean of 3 seeds. P2: mean of 5 folds × 2 seeds.

- Sequence models reach 89–94% on familiar people, but every model falls to 52–56% on new people.
- With the 7 wristband signals only, the proposed model reaches 94.08% under P1.
- The EEG channels in MEFAR behave like uncorrelated random values (near-zero lag-1 autocorrelation).

## Repository layout

```
notebooks/
  Fatigue_Detection_7_Models.ipynb   whole pipeline in one Colab notebook (recommended)
src/
  build_table.py       rebuild a 1 Hz table from the raw MEFAR files with subject and session IDs
  data.py              log transform, z-scoring, 30 s sliding windows
  models.py            the 7 Keras models
  train.py             runs P1 or P2 for any model, modality or window length; logs to results.jsonl
  eda.py               dataset statistics and EDA figures
  results_figs.py      result figures (P1 vs P2 bars, confusion matrices, ROC, loss curves, per-fold AUC)
  session_analysis.py  session-level accuracy and within-person ranking under P2
  diagrams.py          block diagrams used in the report
  equations.py         renders report equations as images
  style.py             shared plot style
results/               results.jsonl, eda_stats.json, session_analysis.json from our runs
figures/               all figures used in the report
run_all.sh             reproduces every result from the command line
requirements.txt
```

## Data

The dataset is not included in this repository. Download it from Mendeley Data:
Derdiyok, S. and Akbulut, F.P., MEFAR dataset, https://doi.org/10.17632/z3g26tphnv.5

Use `MEFAR_raw_data.zip`, which unzips to `MEFAR/subject_1 ... subject_23` and `MEFAR/general_info.xlsx`.

## How to run

**Google Colab (easiest)**
1. Upload `MEFAR_raw_data.zip` to the root of your Google Drive.
2. Open `notebooks/Fatigue_Detection_7_Models.ipynb` in Colab and pick a GPU runtime.
3. Runtime → Run all. Set `QUICK_MODE = True` in the first cell for a fast demo.

**Command line**
```
pip install -r requirements.txt
bash run_all.sh /path/to/MEFAR
```
On a 2-core CPU the main grid of 91 runs takes about 20 minutes; the ablation adds about 30.

Single experiments:
```
python src/train.py --protocol P1 --models 1D-CNN --seeds 0,1,2
python src/train.py --protocol P2 --models CNN-BiLSTM-Att --modality e4 --seeds 0,1 --tag abl_e4
```

Re-runs give numbers close to the table above (about ±1%), since training is random and hardware differs.

## Notes

- `MEFAR_DOWN.csv`, the official 1 Hz file, has no participant or session column, which is why the table is rebuilt from the raw files.
- Fatigue labels come from the Chalder Fatigue Scale (score ≥ 12 = fatigued), one per session, so every clip inherits its session's label.
- Inference latency in `results.jsonl` is a single-window eager-mode call on CPU; read it as relative.
