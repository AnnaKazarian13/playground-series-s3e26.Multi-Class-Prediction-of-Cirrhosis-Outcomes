"""
Playground Series S3E26 — Multi-Class Prediction of Cirrhosis Outcomes
Metric: multi-class log loss (lower is better)
Target columns in submission: Status_C, Status_CL, Status_D

Strong approach used by top solutions:
- original Mayo Clinic cirrhosis data as extra rows
- feature engineering
- stratified CV ensemble: LightGBM + XGBoost + CatBoost
- soft-probability blend
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss
from sklearn.preprocessing import LabelEncoder

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "submission.csv"

# Kaggle paths fallback
if not (DATA / "train.csv").exists():
    for p in [
        Path("/kaggle/input/playground-series-s3e26"),
        Path("/kaggle/input/competitions/playground-series-s3e26"),
    ]:
        if (p / "train.csv").exists():
            DATA = p
            OUT = Path("/kaggle/working/submission.csv")
            break

TARGET = "Status"
ID_COL = "id"
CLASSES = ["C", "CL", "D"]
N_SPLITS = 5
SEED = 42


def find_original() -> Path | None:
    cands = [
        DATA / "cirrhosis.csv",
        DATA / "original.csv",
        Path("/kaggle/input/cirrhosis-patient-survival-prediction/cirrhosis.csv"),
        Path("/kaggle/input/cirrhosis/cirrhosis.csv"),
    ]
    for c in cands:
        if c.exists():
            return c
    return None


def load_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    sample = pd.read_csv(DATA / "sample_submission.csv")
    return train, test, sample


def encode_categoricals(train: pd.DataFrame, test: pd.DataFrame, orig: pd.DataFrame | None):
    known_cats = ["Drug", "Sex", "Ascites", "Hepatomegaly", "Spiders", "Edema"]
    cat_cols = [
        c
        for c in train.columns
        if c not in {TARGET, ID_COL}
        and (
            c in known_cats
            or train[c].dtype == object
            or str(train[c].dtype) == "string"
            or pd.api.types.is_string_dtype(train[c])
        )
    ]
    encoders = {}
    for c in cat_cols:
        le = LabelEncoder()
        vals = pd.concat([train[c], test[c]], axis=0).astype(str)
        if orig is not None and c in orig.columns:
            vals = pd.concat([vals, orig[c].astype(str)], axis=0)
        le.fit(vals)
        train[c] = le.transform(train[c].astype(str))
        test[c] = le.transform(test[c].astype(str))
        if orig is not None and c in orig.columns:
            orig[c] = le.transform(orig[c].astype(str))
        encoders[c] = le
    return train, test, orig, cat_cols


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # medically motivated ratios / interactions (common in s3e26 writeups)
    if {"Bilirubin", "Albumin"}.issubset(out.columns):
        out["bil_alb"] = out["Bilirubin"] / (out["Albumin"] + 1e-6)
    if {"Copper", "Alk_Phos"}.issubset(out.columns):
        out["cu_alk"] = out["Copper"] / (out["Alk_Phos"] + 1e-6)
    if {"SGOT", "Alk_Phos"}.issubset(out.columns):
        out["sgot_alk"] = out["SGOT"] / (out["Alk_Phos"] + 1e-6)
    if {"Platelets", "Prothrombin"}.issubset(out.columns):
        out["plt_pt"] = out["Platelets"] / (out["Prothrombin"] + 1e-6)
    if {"Cholesterol", "Tryglicerides"}.issubset(out.columns):
        out["chol_trig"] = out["Cholesterol"] / (out["Tryglicerides"] + 1e-6)
    if "Age" in out.columns:
        out["Age_years"] = out["Age"] / 365.0
    if "N_Days" in out.columns:
        out["log_N_Days"] = np.log1p(out["N_Days"])
    for c in ["Bilirubin", "Copper", "Alk_Phos", "SGOT", "Tryglicerides", "Cholesterol"]:
        if c in out.columns:
            out[f"log_{c}"] = np.log1p(out[c].clip(lower=0))
    return out


def prepare_xy(train: pd.DataFrame, test: pd.DataFrame):
    orig_path = find_original()
    orig = None
    if orig_path is not None:
        orig = pd.read_csv(orig_path)
        # align column names with competition
        if "ID" in orig.columns and ID_COL not in orig.columns:
            orig = orig.rename(columns={"ID": ID_COL})
        # drop rows without target
        if TARGET in orig.columns:
            orig = orig.dropna(subset=[TARGET])
            # only keep overlapping feature columns + target
            cols = [c for c in train.columns if c in orig.columns]
            orig = orig[cols].copy()
            print("original rows:", len(orig), "from", orig_path)
        else:
            orig = None

    train, test, orig, cat_cols = encode_categoricals(train, test, orig)
    train = add_features(train)
    test = add_features(test)
    if orig is not None:
        orig = add_features(orig)

    feature_cols = [c for c in train.columns if c not in {TARGET, ID_COL}]
    # ensure same columns
    for c in feature_cols:
        if c not in test.columns:
            test[c] = 0
    test = test[feature_cols]

    X = train[feature_cols].apply(pd.to_numeric, errors="coerce")
    y = train[TARGET].map({c: i for i, c in enumerate(CLASSES)}).astype(int)
    X_test = test[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))
    X_test = X_test.fillna(X.median(numeric_only=True))

    if orig is not None:
        for c in feature_cols:
            if c not in orig.columns:
                orig[c] = np.nan
        X_orig = orig[feature_cols].apply(pd.to_numeric, errors="coerce")
        y_orig = orig[TARGET].map({c: i for i, c in enumerate(CLASSES)})
        mask = y_orig.notna()
        X_orig = X_orig.loc[mask].fillna(X.median(numeric_only=True))
        y_orig = y_orig.loc[mask].astype(int)
    else:
        X_orig = y_orig = None

    return X, y, X_test, X_orig, y_orig, feature_cols, cat_cols


def get_models(seed: int):
    models = []
    try:
        from lightgbm import LGBMClassifier

        models.append(
            (
                "lgb",
                LGBMClassifier(
                    n_estimators=2000,
                    learning_rate=0.02,
                    num_leaves=63,
                    subsample=0.85,
                    colsample_bytree=0.7,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    min_child_samples=20,
                    objective="multiclass",
                    random_state=seed,
                    n_jobs=-1,
                    verbose=-1,
                ),
            )
        )
    except Exception as e:
        print("LightGBM skip:", e)

    try:
        from xgboost import XGBClassifier

        models.append(
            (
                "xgb",
                XGBClassifier(
                    n_estimators=2000,
                    learning_rate=0.02,
                    max_depth=6,
                    subsample=0.85,
                    colsample_bytree=0.7,
                    reg_alpha=0.1,
                    reg_lambda=1.0,
                    min_child_weight=3,
                    objective="multi:softprob",
                    eval_metric="mlogloss",
                    tree_method="hist",
                    random_state=seed,
                    n_jobs=-1,
                ),
            )
        )
    except Exception as e:
        print("XGBoost skip:", e)

    try:
        from catboost import CatBoostClassifier

        models.append(
            (
                "cb",
                CatBoostClassifier(
                    iterations=2500,
                    learning_rate=0.03,
                    depth=6,
                    l2_leaf_reg=3.0,
                    loss_function="MultiClass",
                    eval_metric="MultiClass",
                    random_seed=seed,
                    verbose=False,
                    allow_writing_files=False,
                ),
            )
        )
    except Exception as e:
        print("CatBoost skip:", e)

    assert models, "No boosting libraries available"
    return models


def fit_predict_cv(X, y, X_test, X_orig, y_orig):
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    models = get_models(SEED)

    oof = {name: np.zeros((len(X), len(CLASSES))) for name, _ in models}
    test_pred = {name: np.zeros((len(X_test), len(CLASSES))) for name, _ in models}

    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        if X_orig is not None:
            X_tr = pd.concat([X_tr, X_orig], axis=0)
            y_tr = pd.concat([y_tr, y_orig], axis=0)

        for name, model in models:
            clf = model.__class__(**model.get_params())
            # early stopping where supported
            fit_kwargs = {}
            try:
                if name == "lgb":
                    fit_kwargs = {
                        "eval_set": [(X_va, y_va)],
                        "callbacks": [
                            __import__("lightgbm").early_stopping(100, verbose=False)
                        ],
                    }
                elif name == "xgb":
                    fit_kwargs = {
                        "eval_set": [(X_va, y_va)],
                        "verbose": False,
                    }
                    # xgboost >=2 uses early_stopping_rounds in constructor sometimes
                    try:
                        clf.set_params(early_stopping_rounds=100)
                    except Exception:
                        pass
                elif name == "cb":
                    fit_kwargs = {
                        "eval_set": (X_va, y_va),
                        "early_stopping_rounds": 100,
                    }
            except Exception:
                fit_kwargs = {}

            clf.fit(X_tr, y_tr, **fit_kwargs)
            oof[name][va_idx] = clf.predict_proba(X_va)
            test_pred[name] += clf.predict_proba(X_test) / N_SPLITS
            ll = log_loss(y_va, oof[name][va_idx], labels=[0, 1, 2])
            print(f"fold {fold} {name} logloss={ll:.5f}")

    scores = {}
    for name in oof:
        scores[name] = log_loss(y, oof[name], labels=[0, 1, 2])
        print(f"OOF {name}: {scores[name]:.5f}")

    # optimize blend weights on OOF (grid)
    names = list(oof.keys())
    best = (None, 1e9)
    if len(names) == 1:
        w = {names[0]: 1.0}
        blend_oof = oof[names[0]]
        blend_test = test_pred[names[0]]
    else:
        grid = np.linspace(0, 1, 11)
        for ws in np.array(np.meshgrid(*([grid] * len(names)))).T.reshape(-1, len(names)):
            if abs(ws.sum() - 1) > 1e-8:
                continue
            blend = sum(ws[i] * oof[names[i]] for i in range(len(names)))
            ll = log_loss(y, blend, labels=[0, 1, 2])
            if ll < best[1]:
                best = (ws.copy(), ll)
        w = {names[i]: float(best[0][i]) for i in range(len(names))}
        blend_oof = sum(w[n] * oof[n] for n in names)
        blend_test = sum(w[n] * test_pred[n] for n in names)
        print("blend weights:", w, "OOF:", best[1])

    # clip / renormalize probabilities
    blend_test = np.clip(blend_test, 1e-6, 1 - 1e-6)
    blend_test = blend_test / blend_test.sum(axis=1, keepdims=True)
    return blend_test, scores, w if len(names) > 1 else {names[0]: 1.0}


def main():
    train, test, sample = load_frames()
    print("train", train.shape, "test", test.shape)
    X, y, X_test, X_orig, y_orig, feats, cats = prepare_xy(train, test)
    print("features:", len(feats))

    pred, scores, weights = fit_predict_cv(X, y, X_test, X_orig, y_orig)

    sub = sample.copy()
    for i, c in enumerate(CLASSES):
        col = f"Status_{c}"
        sub[col] = pred[:, i]
    sub.to_csv(OUT, index=False)
    print("wrote submission.csv", OUT.name, "rows", len(sub))
    print(sub.head())
    print("model OOF:", scores, "weights:", weights)


if __name__ == "__main__":
    main()
