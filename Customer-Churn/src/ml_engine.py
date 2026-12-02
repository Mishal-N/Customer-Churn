"""
Advanced Multi-Model Classification Engine for ChurnLens.

Features:
- 9 supported algorithms (Logistic Regression, Random Forest, XGBoost,
  Gradient Boosting, Decision Tree, SVM, Extra Trees, CatBoost, LightGBM)
  with graceful optional-dependency detection.
- Imbalanced-learn fold-safe resampling strategies (Class Weights, SMOTE,
  Random Undersampling, SMOTE-Tomek) applied strictly inside training folds.
- Stratified 5-Fold Cross Validation & optional RandomizedSearchCV tuning.
- Leakage-free validation-only probability threshold optimization maximizing
  positive-class (Churn = Yes) F1-score.
- Automatic best model selection based on mean Stratified CV F1-score,
  evaluating the held-out 20% test set once after selection.
"""

from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import config
from src.preprocessing import build_preprocessor, fit_and_save_preprocessor, get_feature_names_out

logger = logging.getLogger(__name__)

# Optional libraries — checked gracefully at runtime
try:
    from imblearn.combine import SMOTETomek
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.under_sampling import RandomUnderSampler
    HAS_IMBLEARN = True
except ImportError:
    HAS_IMBLEARN = False
    ImbPipeline = SkPipeline  # type: ignore

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    HAS_XGBOOST = False
    XGBClassifier = None  # type: ignore

try:
    from lightgbm import LGBMClassifier
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
    LGBMClassifier = None  # type: ignore

try:
    from catboost import CatBoostClassifier
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False
    CatBoostClassifier = None  # type: ignore

CLASSIFIERS_DIR = os.path.join(config.MODELS_DIR, "classifiers")
BEST_MODEL_PATH = os.path.join(config.MODELS_DIR, "best_model.pkl")
ADVANCED_METRICS_PATH = os.path.join(config.MODELS_DIR, "advanced_metrics.json")
MODEL_CONFIG_PATH = os.path.join(config.MODELS_DIR, "model_config.json")

IMBALANCE_STRATEGIES = [
    "Class Weights",
    "SMOTE",
    "Random Undersampling",
    "SMOTE-Tomek",
]


def _slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_")


def get_available_algorithms() -> dict[str, dict[str, Any]]:
    """
    Return metadata and availability status for all 9 classification algorithms.
    Optional algorithms (XGBoost, LightGBM, CatBoost) are reported cleanly if missing.
    """
    return {
        "Logistic Regression": {
            "available": True,
            "package": "scikit-learn",
            "family": "Linear Classifier",
        },
        "Random Forest": {
            "available": True,
            "package": "scikit-learn",
            "family": "Bagged Ensemble",
        },
        "XGBoost": {
            "available": HAS_XGBOOST,
            "package": "xgboost",
            "family": "Gradient Boosting",
        },
        "Gradient Boosting": {
            "available": True,
            "package": "scikit-learn",
            "family": "Gradient Boosting",
        },
        "Decision Tree": {
            "available": True,
            "package": "scikit-learn",
            "family": "Tree Classifier",
        },
        "Support Vector Machine": {
            "available": True,
            "package": "scikit-learn",
            "family": "Kernel Margin",
        },
        "Extra Trees": {
            "available": True,
            "package": "scikit-learn",
            "family": "Randomized Ensemble",
        },
        "CatBoost": {
            "available": HAS_CATBOOST,
            "package": "catboost",
            "family": "Symmetric Boosting",
        },
        "LightGBM": {
            "available": HAS_LIGHTGBM,
            "package": "lightgbm",
            "family": "Leaf-wise Boosting",
        },
    }


def get_imbalance_availability() -> dict[str, bool]:
    """Return availability of each imbalance handling strategy."""
    return {
        "Class Weights": True,
        "SMOTE": HAS_IMBLEARN,
        "Random Undersampling": HAS_IMBLEARN,
        "SMOTE-Tomek": HAS_IMBLEARN,
    }


def _build_sampler(strategy: str, y_train: pd.Series | np.ndarray | None = None):
    """Return an imbalanced-learn sampler or None for Class Weights."""
    if strategy == "Class Weights" or not HAS_IMBLEARN:
        return None
    if strategy == "SMOTE":
        return SMOTE(random_state=config.RANDOM_STATE)
    if strategy == "Random Undersampling":
        return RandomUnderSampler(random_state=config.RANDOM_STATE)
    if strategy == "SMOTE-Tomek":
        return SMOTETomek(random_state=config.RANDOM_STATE)
    return None


def _build_estimator(name: str, use_class_weights: bool, pos_weight_ratio: float = 1.0):
    """Instantiate a classifier and its hyperparameter search space."""
    rs = config.RANDOM_STATE
    cw = "balanced" if use_class_weights else None

    if name == "Logistic Regression":
        est = LogisticRegression(max_iter=1000, class_weight=cw, random_state=rs)
        grid = {"classifier__C": [0.1, 0.5, 1.0, 2.0, 5.0]}
        return est, grid

    if name == "Random Forest":
        est = RandomForestClassifier(
            n_estimators=150,
            class_weight=cw,
            random_state=rs,
            n_jobs=1,
        )
        grid = {
            "classifier__n_estimators": [100, 150, 220],
            "classifier__max_depth": [5, 8, 12, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        }
        return est, grid

    if name == "XGBoost":
        if not HAS_XGBOOST:
            raise ImportError("xgboost is not installed.")
        spw = pos_weight_ratio if use_class_weights else 1.0
        est = XGBClassifier(
            n_estimators=150,
            learning_rate=0.08,
            max_depth=5,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=spw,
            eval_metric="logloss",
            random_state=rs,
            n_jobs=1,
        )
        grid = {
            "classifier__n_estimators": [100, 160, 220],
            "classifier__max_depth": [3, 5, 7],
            "classifier__learning_rate": [0.03, 0.06, 0.1],
            "classifier__subsample": [0.8, 1.0],
        }
        return est, grid

    if name == "Gradient Boosting":
        est = GradientBoostingClassifier(
            n_estimators=120,
            learning_rate=0.08,
            max_depth=3,
            random_state=rs,
        )
        grid = {
            "classifier__n_estimators": [80, 120, 180],
            "classifier__learning_rate": [0.04, 0.08, 0.12],
            "classifier__max_depth": [2, 3, 4],
            "classifier__subsample": [0.8, 1.0],
        }
        return est, grid

    if name == "Decision Tree":
        est = DecisionTreeClassifier(class_weight=cw, random_state=rs)
        grid = {
            "classifier__max_depth": [3, 5, 7, 10, None],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__criterion": ["gini", "entropy"],
        }
        return est, grid

    if name == "Support Vector Machine":
        est = SVC(probability=True, class_weight=cw, random_state=rs)
        grid = {
            "classifier__C": [0.5, 1.0, 2.5],
            "classifier__kernel": ["rbf", "linear"],
            "classifier__gamma": ["scale", "auto"],
        }
        return est, grid

    if name == "Extra Trees":
        est = ExtraTreesClassifier(
            n_estimators=150,
            class_weight=cw,
            random_state=rs,
            n_jobs=1,
        )
        grid = {
            "classifier__n_estimators": [100, 160, 220],
            "classifier__max_depth": [6, 10, None],
            "classifier__min_samples_split": [2, 5, 10],
        }
        return est, grid

    if name == "CatBoost":
        if not HAS_CATBOOST:
            raise ImportError("catboost is not installed.")
        spw = pos_weight_ratio if use_class_weights else 1.0
        est = CatBoostClassifier(
            iterations=200,
            depth=5,
            learning_rate=0.07,
            scale_pos_weight=spw,
            verbose=0,
            random_seed=rs,
        )
        grid = {
            "classifier__depth": [4, 6],
            "classifier__learning_rate": [0.05, 0.1],
        }
        return est, grid

    if name == "LightGBM":
        if not HAS_LIGHTGBM:
            raise ImportError("lightgbm is not installed.")
        est = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.06,
            num_leaves=31,
            class_weight=cw,
            random_state=rs,
            n_jobs=1,
            verbose=-1,
        )
        grid = {
            "classifier__n_estimators": [100, 160, 220],
            "classifier__num_leaves": [15, 31, 45],
            "classifier__learning_rate": [0.03, 0.06, 0.1],
        }
        return est, grid

    raise ValueError(f"Unsupported algorithm: {name}")


def _build_pipeline(name: str, strategy: str, pos_weight_ratio: float):
    """Build a leakage-free pipeline with preprocessing, optional in-fold sampler, and classifier."""
    preprocessor = build_preprocessor()
    sampler = _build_sampler(strategy)
    use_cw = strategy == "Class Weights" or sampler is None
    estimator, param_grid = _build_estimator(name, use_class_weights=use_cw, pos_weight_ratio=pos_weight_ratio)

    steps: list[tuple[str, Any]] = [("preprocessor", preprocessor)]
    if sampler is not None:
        steps.append(("sampler", sampler))
    steps.append(("classifier", estimator))

    pipe = ImbPipeline(steps=steps) if sampler is not None and HAS_IMBLEARN else SkPipeline(steps=steps)
    return pipe, param_grid


def optimize_threshold_oof(
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    thresholds: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Select classification threshold maximizing positive-class F1 on validation OOF probabilities.
    Never uses test data.
    """
    if thresholds is None:
        thresholds = np.round(np.arange(0.15, 0.86, 0.025), 3)

    y_arr = np.asarray(y_true).astype(int)
    default_preds = (y_proba >= 0.50).astype(int)
    default_f1 = float(f1_score(y_arr, default_preds, zero_division=0))

    curve_rows = []
    best_thresh = 0.50
    best_f1 = -1.0
    best_prec = 0.0
    best_rec = 0.0

    for th in thresholds:
        preds = (y_proba >= th).astype(int)
        f1_val = float(f1_score(y_arr, preds, zero_division=0))
        prec_val = float(precision_score(y_arr, preds, zero_division=0))
        rec_val = float(recall_score(y_arr, preds, zero_division=0))
        curve_rows.append(
            {
                "threshold": float(th),
                "f1": f1_val,
                "precision": prec_val,
                "recall": rec_val,
            }
        )
        # Prefer higher F1; tie-break toward higher recall for churn safety
        if f1_val > best_f1 + 1e-9 or (abs(f1_val - best_f1) <= 1e-9 and rec_val > best_rec):
            best_f1 = f1_val
            best_thresh = float(th)
            best_prec = prec_val
            best_rec = rec_val

    return {
        "default_threshold": 0.50,
        "default_val_f1": default_f1,
        "optimized_threshold": best_thresh,
        "optimized_val_f1": float(best_f1),
        "val_precision_at_opt": best_prec,
        "val_recall_at_opt": best_rec,
        "threshold_curve": curve_rows,
    }


def compare_imbalance_strategies(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    algorithm: str = "Random Forest",
) -> pd.DataFrame:
    """
    Evaluate available class imbalance strategies using 5-fold Stratified CV on training data only.
    Returns DataFrame sorted by validation CV F1-score.
    """
    avail = get_imbalance_availability()
    y_arr = np.asarray(y_train).astype(int)
    n_pos = max(int((y_arr == 1).sum()), 1)
    n_neg = max(int((y_arr == 0).sum()), 1)
    ratio = n_neg / n_pos

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    rows = []
    for strategy in IMBALANCE_STRATEGIES:
        if not avail.get(strategy, False):
            continue
        t0 = time.time()
        pipe, _ = _build_pipeline(algorithm, strategy, pos_weight_ratio=ratio)
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)
        rows.append(
            {
                "Strategy": strategy,
                "CV F1 Mean": round(float(scores.mean()), 4),
                "CV F1 Std": round(float(scores.std()), 4),
                "Time (s)": round(time.time() - t0, 2),
            }
        )
    df_res = pd.DataFrame(rows).sort_values("CV F1 Mean", ascending=False).reset_index(drop=True)
    return df_res


def train_and_evaluate_suite(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    algorithms: list[str] | None = None,
    imbalance_strategy: str = "Class Weights",
    tune: bool = True,
    progress_callback: Callable[[str, int], None] | None = None,
) -> dict[str, Any]:
    """
    Train selected classification algorithms with Stratified 5-Fold CV, optional hyperparameter
    tuning, validation-only F1 threshold optimization, and automatic best model selection.
    """
    def _prog(msg: str, pct: int) -> None:
        logger.info("[%d%%] %s", pct, msg)
        if progress_callback:
            progress_callback(msg, pct)

    avail = get_available_algorithms()
    if algorithms is None:
        selected = [name for name, meta in avail.items() if meta["available"]]
    else:
        selected = [name for name in algorithms if avail.get(name, {}).get("available", False)]

    if not selected:
        raise ValueError("No available classification algorithms selected.")

    _prog("Fitting and saving standalone preprocessing pipeline…", 4)
    preprocessor_standalone = fit_and_save_preprocessor(X_train)
    feature_names = get_feature_names_out(preprocessor_standalone)

    y_arr_train = np.asarray(y_train).astype(int)
    n_pos = max(int((y_arr_train == 1).sum()), 1)
    n_neg = max(int((y_arr_train == 0).sum()), 1)
    pos_weight_ratio = n_neg / n_pos

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    os.makedirs(CLASSIFIERS_DIR, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    trained_pipelines: dict[str, Any] = {}

    total = len(selected)
    for idx, name in enumerate(selected):
        pct_start = 8 + int((idx / total) * 84)
        _prog(f"Training {name} ({imbalance_strategy})…", pct_start)
        t0 = time.time()

        base_pipe, param_grid = _build_pipeline(name, imbalance_strategy, pos_weight_ratio)
        best_params: dict[str, Any] = {}

        if tune and param_grid:
            search = RandomizedSearchCV(
                estimator=base_pipe,
                param_distributions=param_grid,
                n_iter=min(6, int(np.prod([len(v) for v in param_grid.values()]))),
                cv=cv,
                scoring="f1",
                random_state=config.RANDOM_STATE,
                n_jobs=1,
                refit=False,
            )
            search.fit(X_train, y_train)
            best_params = {
                k: (v.item() if hasattr(v, "item") else v)
                for k, v in search.best_params_.items()
            }
            best_pipe = clone(base_pipe).set_params(**best_params)
        else:
            best_pipe = base_pipe

        # 5-fold Stratified CV F1 across folds (mean & std)
        cv_f1_scores = cross_val_score(best_pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=1)

        # Out-of-fold validation probabilities for threshold optimization (zero test leakage)
        oof_proba = cross_val_predict(
            best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
        )[:, 1]
        thresh_info = optimize_threshold_oof(y_train, oof_proba)

        # Fit final model on full 80% training set
        best_pipe.fit(X_train, y_train)
        train_time = float(time.time() - t0)

        # Evaluate ONCE on untouched held-out 20% test set
        test_proba = best_pipe.predict_proba(X_test)[:, 1]
        opt_th = thresh_info["optimized_threshold"]

        test_pred_default = (test_proba >= 0.50).astype(int)
        test_pred_opt = (test_proba >= opt_th).astype(int)

        acc = float(accuracy_score(y_test, test_pred_opt))
        prec = float(precision_score(y_test, test_pred_opt, zero_division=0))
        rec = float(recall_score(y_test, test_pred_opt, zero_division=0))
        f1_opt = float(f1_score(y_test, test_pred_opt, zero_division=0))
        f1_default = float(f1_score(y_test, test_pred_default, zero_division=0))

        try:
            roc_auc = float(roc_auc_score(y_test, test_proba))
        except Exception:
            roc_auc = 0.0

        try:
            pr_auc = float(average_precision_score(y_test, test_proba))
        except Exception:
            pr_auc = 0.0

        cm = confusion_matrix(y_test, test_pred_opt).tolist()
        fpr, tpr, _ = roc_curve(y_test, test_proba)
        prec_c, rec_c, _ = precision_recall_curve(y_test, test_proba)
        report = classification_report(y_test, test_pred_opt, output_dict=True)

        model_path = os.path.join(CLASSIFIERS_DIR, f"{_slug(name)}.pkl")
        joblib.dump(best_pipe, model_path)
        trained_pipelines[name] = best_pipe

        results[name] = {
            "model_name": name,
            "family": avail[name]["family"],
            "imbalance_strategy": imbalance_strategy,
            "cv_f1_mean": float(cv_f1_scores.mean()),
            "cv_f1_std": float(cv_f1_scores.std()),
            "cv_f1_folds": [float(s) for s in cv_f1_scores],
            "default_val_f1": thresh_info["default_val_f1"],
            "optimized_val_f1": thresh_info["optimized_val_f1"],
            "optimized_threshold": opt_th,
            "val_precision_at_opt": thresh_info["val_precision_at_opt"],
            "val_recall_at_opt": thresh_info["val_recall_at_opt"],
            "threshold_curve": thresh_info["threshold_curve"],
            "test_f1_default": f1_default,
            "f1": f1_opt,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "training_time_sec": round(train_time, 3),
            "best_params": best_params,
            "confusion_matrix": cm,
            "fpr": fpr.tolist(),
            "tpr": tpr.tolist(),
            "precision_curve": prec_c.tolist(),
            "recall_curve": rec_c.tolist(),
            "classification_report": report,
            "model_path": model_path,
        }

    # Automatic best model selection strictly via CV mean positive-class F1 (or validation F1 tie-break)
    best_name = max(
        results.keys(),
        key=lambda n: (results[n]["cv_f1_mean"], results[n]["optimized_val_f1"]),
    )
    best_info = results[best_name]
    joblib.dump(trained_pipelines[best_name], BEST_MODEL_PATH)

    # Also update legacy RF/DT artifacts if trained so legacy pages stay synced
    if "Decision Tree" in trained_pipelines:
        joblib.dump(trained_pipelines["Decision Tree"], config.DT_MODEL_PATH)
    if "Random Forest" in trained_pipelines:
        joblib.dump(trained_pipelines["Random Forest"], config.RF_MODEL_PATH)

    _prog("Saving engine metrics and optimal model configuration…", 96)

    payload = {
        "best_model": best_name,
        "imbalance_strategy": imbalance_strategy,
        "tuned": tune,
        "feature_names": feature_names,
        "models": results,
    }
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(ADVANCED_METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    model_cfg = {
        "best_model": best_name,
        "optimized_threshold": best_info["optimized_threshold"],
        "cv_f1_mean": best_info["cv_f1_mean"],
        "cv_f1_std": best_info["cv_f1_std"],
        "optimized_val_f1": best_info["optimized_val_f1"],
        "test_f1": best_info["f1"],
        "imbalance_strategy": imbalance_strategy,
        "trained_models": list(results.keys()),
    }
    with open(MODEL_CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(model_cfg, f, indent=2)

    _prog(f"Best model selected: {best_name} (CV F1={best_info['cv_f1_mean']:.4f})", 100)
    return payload


def advanced_models_exist() -> bool:
    """Return True if the advanced multi-model suite artifacts exist."""
    return os.path.exists(ADVANCED_METRICS_PATH) and os.path.exists(MODEL_CONFIG_PATH)


def load_advanced_metrics() -> dict[str, Any]:
    """Load saved advanced multi-model evaluation payload."""
    if not os.path.exists(ADVANCED_METRICS_PATH):
        return {}
    with open(ADVANCED_METRICS_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_model_config() -> dict[str, Any]:
    """Load saved best-model configuration (name, optimized threshold, strategy)."""
    if not os.path.exists(MODEL_CONFIG_PATH):
        return {}
    with open(MODEL_CONFIG_PATH, encoding="utf-8") as f:
        return json.load(f)


def load_classifier(name: str):
    """Load a trained classifier pipeline by name (supports 'Best Model (Auto)' and legacy models)."""
    cfg = load_model_config()
    if name.startswith("Best Model") and cfg.get("best_model"):
        name = cfg["best_model"]

    adv_path = os.path.join(CLASSIFIERS_DIR, f"{_slug(name)}.pkl")
    if os.path.exists(adv_path):
        return joblib.load(adv_path)

    legacy_map = {
        "Linear Regression": config.LR_MODEL_PATH,
        "Decision Tree": config.DT_MODEL_PATH,
        "Random Forest": config.RF_MODEL_PATH,
    }
    if name in legacy_map and os.path.exists(legacy_map[name]):
        return joblib.load(legacy_map[name])

    raise FileNotFoundError(f"Trained model '{name}' not found.")


def get_model_threshold(name: str) -> float:
    """Return the validation-optimized classification threshold for a given model (defaults to 0.50)."""
    adv = load_advanced_metrics()
    cfg = load_model_config()
    if name.startswith("Best Model") and cfg.get("best_model"):
        resolved = cfg["best_model"]
        model_entry = adv.get("models", {}).get(resolved, {})
        return float(model_entry.get("optimized_threshold", cfg.get("optimized_threshold", 0.50)))
    model_entry = adv.get("models", {}).get(name, {})
    return float(model_entry.get("optimized_threshold", 0.50))


def list_selectable_models() -> list[str]:
    """Return ordered list of all currently loadable model names for UI selectors."""
    options: list[str] = []
    cfg = load_model_config()
    if cfg.get("best_model") and os.path.exists(BEST_MODEL_PATH):
        options.append(f"Best Model ({cfg['best_model']})")

    adv = load_advanced_metrics()
    for name in adv.get("models", {}):
        path = os.path.join(CLASSIFIERS_DIR, f"{_slug(name)}.pkl")
        if os.path.exists(path) and name not in options:
            options.append(name)

    for legacy in ["Random Forest", "Decision Tree", "Linear Regression"]:
        p = {
            "Random Forest": config.RF_MODEL_PATH,
            "Decision Tree": config.DT_MODEL_PATH,
            "Linear Regression": config.LR_MODEL_PATH,
        }[legacy]
        if os.path.exists(p) and legacy not in options:
            options.append(legacy)

    return options
