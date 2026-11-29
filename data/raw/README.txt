Put the Kaggle file here as train.csv:
https://www.kaggle.com/datasets/parisrohan/credit-score-classification  (train.csv, 100,000 rows x 28 columns)
  kaggle datasets download -d parisrohan/credit-score-classification -p data/raw --unzip
Then:  python -m mlmon.pipeline --data data/raw/train.csv
