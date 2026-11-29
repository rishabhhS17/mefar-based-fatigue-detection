#!/usr/bin/env bash
# Reproduce every number and figure in the report.
# usage: bash run_all.sh /path/to/MEFAR   (folder with subject_1..subject_23 and general_info.xlsx)
set -e
RAW=${1:?give the path to the unzipped MEFAR raw folder}
cd "$(dirname "$0")"
mkdir -p out/figs out/eqs out/preds

python src/build_table.py "$RAW" out/mefar_1hz.csv
python src/eda.py out/mefar_1hz.csv out/figs "$RAW/general_info.xlsx" "$RAW/subject_5/1.morning/EEG.csv"
python src/diagrams.py out/figs
python src/equations.py out/eqs

# main grid: 7 models x (P1: 3 seeds, P2: 5 folds x 2 seeds); the two protocols run in parallel
THREADS=1 python src/train.py --protocol P1 --seeds 0,1,2 &
THREADS=1 python src/train.py --protocol P2 --seeds 0,1 &
wait

# ablation of the proposed model
THREADS=1 sh -c "python src/train.py --protocol P1 --models CNN-BiLSTM-Att --modality e4 --seeds 0,1,2 --tag abl_e4; \
  python src/train.py --protocol P1 --models CNN-BiLSTM-Att --modality eeg --seeds 0,1,2 --tag abl_eeg; \
  python src/train.py --protocol P2 --models CNN-BiLSTM-Att --modality e4 --seeds 0,1 --tag abl_e4; \
  python src/train.py --protocol P2 --models CNN-BiLSTM-Att --modality eeg --seeds 0,1 --tag abl_eeg" &
THREADS=1 sh -c "python src/train.py --protocol P2 --models CNN-BiLSTM-Att --win 10 --seeds 0,1 --tag abl_w10; \
  python src/train.py --protocol P2 --models CNN-BiLSTM-Att --win 60 --seeds 0,1 --tag abl_w60; \
  python src/train.py --protocol P1 --models CNN-BiLSTM-Att --win 10 --seeds 0,1,2 --tag abl_w10; \
  python src/train.py --protocol P1 --models CNN-BiLSTM-Att --win 60 --seeds 0,1,2 --tag abl_w60" &
wait

python src/results_figs.py
python src/session_analysis.py
echo "done: results in out/results.jsonl, figures in out/figs"
