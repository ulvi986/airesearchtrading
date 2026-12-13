import warnings

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestRegressor

from .. import config as C
from . import BlockResult, Model, timer

warnings.filterwarnings('ignore', message='.*Falling back to prediction using DMatrix.*')


def make_rf_gpu(n_features, seed, device='cuda'):
    s = C.MODEL_SETTINGS['rf_gpu']
    return xgb.XGBRegressor(
        n_estimators=s['n_rounds'], num_parallel_tree=s['n_trees'], learning_rate=s['learning_rate'],
        subsample=s['subsample'], colsample_bynode=max(1, int(np.sqrt(n_features))) / n_features,
        max_depth=s['max_depth'], min_child_weight=s['min_child_weight'], reg_lambda=s['reg_lambda'],
        tree_method='hist', device=device, random_state=seed, n_jobs=-1)


def make_rf_cpu(seed):
    s = C.MODEL_SETTINGS['rf_cpu']
    return RandomForestRegressor(n_estimators=s['n_estimators'], max_features=s['max_features'],
                                 max_samples=s['max_samples'], max_depth=s['max_depth'],
                                 bootstrap=s['bootstrap'], n_jobs=s['n_jobs'], random_state=seed)


def make_xgb(seed, device='cuda', early_stopping=True, n_estimators=None):
    s = C.MODEL_SETTINGS['xgb']
    return xgb.XGBRegressor(
        n_estimators=n_estimators or s['n_estimators'], learning_rate=s['learning_rate'],
        max_depth=s['max_depth'], min_child_weight=s['min_child_weight'], subsample=s['subsample'],
        colsample_bytree=s['colsample_bytree'], tree_method='hist', device=device,
        early_stopping_rounds=s['early_stopping_rounds'] if early_stopping else None,
        eval_metric='rmse', random_state=seed, n_jobs=-1)


class RFGPU(Model):
    name, uses_gpu = 'rf_gpu', True

    def predict_block(self, td, block, feature_set, seed):
        X = td.X(feature_set)
        t0 = timer()
        m = make_rf_gpu(X.shape[1], seed).fit(X[block.train], td.y[block.train])
        t1 = timer()
        p = m.predict(X[block.test])
        t2 = timer()
        return BlockResult(block.number, p.astype(float), t1 - t0, t2 - t1)


class RFCPU(Model):
    name = 'rf_cpu'

    def predict_block(self, td, block, feature_set, seed):
        X = td.X(feature_set)
        t0 = timer()
        m = make_rf_cpu(seed).fit(X[block.train], td.y[block.train])
        t1 = timer()
        p = m.predict(X[block.test])
        t2 = timer()
        return BlockResult(block.number, p.astype(float), t1 - t0, t2 - t1)


class XGB(Model):
    name, uses_gpu = 'xgb', True

    def predict_block(self, td, block, feature_set, seed):
        X = td.X(feature_set)
        t0 = timer()
        m = make_xgb(seed).fit(X[block.fit], td.y[block.fit],
                               eval_set=[(X[block.val], td.y[block.val])], verbose=False)
        t1 = timer()
        p = m.predict(X[block.test])
        t2 = timer()
        return BlockResult(block.number, p.astype(float), t1 - t0, t2 - t1)
