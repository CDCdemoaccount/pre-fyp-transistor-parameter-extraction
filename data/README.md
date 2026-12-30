# Data

Download the raw dataset from [the source repository](https://github.com/RKABennett/deep-learning-for-transistor-parameter-extraction).

Place the downloaded device folders under `data/raw/` and run `python codes/process.py` from the project root to create `data/processed.parquet`.

`query_data.py` extracts the two drain-current curves at \(V_{ds}=0.1\,V\) and \(V_{ds}=1.0\,V\), together with their transistor parameters. The parameter values in the processed dataset are scaled to \([-1,1]\); use the scalers in `scaler/*.joblib` to recover physical values.

The primary purpose of `query_data.py` is to obtain a single curve for testing the front-end website.