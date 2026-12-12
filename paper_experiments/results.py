"""Merge prediction parts into results/paper/predictions.parquet and load it."""
import pandas as pd

from . import config as C

COLUMNS = ['date', 'ticker', 'block', 'model', 'feature_set', 'seed', 'y_true', 'y_pred']


def merge_parts():
    parts = sorted(C.PARTS_DIR.glob('*.parquet'))
    if not parts:
        raise FileNotFoundError('no prediction parts yet')
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df[COLUMNS].to_parquet(C.RESULTS_DIR / 'predictions.parquet', index=False)
    fit = df.groupby(['model', 'feature_set', 'seed', 'ticker', 'block'])[['fit_s', 'pred_s']].first().reset_index()
    fit.to_csv(C.RESULTS_DIR / 'walkforward_fit_times.csv', index=False)
    return df


def load_predictions():
    df = pd.read_parquet(C.RESULTS_DIR / 'predictions.parquet')
    df['date'] = pd.to_datetime(df['date'])
    return df


if __name__ == '__main__':
    d = merge_parts()
    print(d.groupby(['model', 'feature_set'])['seed'].nunique().to_string())
