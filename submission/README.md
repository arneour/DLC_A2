# DLC Assignment 2: Operation Night Shift

A character-level CNN for phishing URLs and an LSTM for HDFS log anomalies.
In all code 1 = phishing / anomaly and 0 = legitimate / normal. The seed is 42.

## Setup

Python 3.12.

    python3.12 -m venv .venv
    .venv/bin/pip install -r requirements.txt

## Datasets (not included)

Put these files in `data/`:

- `PhiUSIIL_Phishing_URL_Dataset.csv` from UCI, dataset 967
- `Event_traces.csv`, `anomaly_label.csv` and `HDFS.log_templates.csv`
  from the `preprocessed` folder of Loghub `HDFS_v1.zip` (Zenodo record 8196385)

## Run order

1. `part1_phishing.ipynb` trains the URL models and writes `models/cnn.pt`,
   `models/tfidf_baseline.joblib`, `redteam_urls.csv` and `redteam_scored.csv`
2. `part2_logs.ipynb` trains the log models and writes `models/lstm.pt`,
   `models/count_baseline.joblib` and `log_sample.csv`
3. `part3_handover.ipynb` runs `predict.py` on both files

## Prediction tool

    .venv/bin/python predict.py input.csv output.csv

The input needs a column `url` or a column `events` (for example `E5 E22 E5`).
The output has the same rows plus `score` (0 to 1) and `alert` (0 or 1).
The threshold was chosen on validation and is stored in each checkpoint.

URLs are treated as strings only. Never open them.

## Split manifests

`manifests/split_urls.csv.gz` (row number in the CSV) and `manifests/split_blocks.csv.gz` (BlockId)
show which split every URL and block belongs to. Notebooks 1 and 2 write them.
