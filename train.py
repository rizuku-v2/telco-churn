"""Train the Telco churn classifier.

Pipeline: EDA plots, ColumnTransformer preprocessing, 4 baseline models
with stratified 5-fold CV, Light tuning (grid search for LR and KNN,
12-iteration randomized search for RF and GB), test evaluation, threshold
tuning on the CV precision-recall curve, then artifact export.

Run:  python train.py
"""

import matplotlib

matplotlib.use("Agg")

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from feature_eng import (
    ENGINEERED_CAT,
    ENGINEERED_NUM,
    impute_and_engineer,
    tenure_bucket_of,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    train_test_split,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# Narrow: silence only optimizer non-convergence chatter (e.g. LR max_iter).
# Everything else (FutureWarning, DataConversionWarning, errors) stays loud.
warnings.filterwarnings("ignore", category=ConvergenceWarning)
RANDOM_STATE = 42

BASE = Path(__file__).resolve().parent
IMG_DIR = BASE / "gambar"
IMG_DIR.mkdir(exist_ok=True)
CSV_PATH = BASE / "Telco-Customer-Churn.csv"
SOURCE_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d"
    "/master/data/Telco-Customer-Churn.csv"
)

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Columns the pipeline hard-requires: customerID (dropped), Churn (target),
# Contract (EDA plot), NUM_COLS (numeric branch of the ColumnTransformer).
# Any other absent column also breaks the preprocessor, so require the full
# 21-column IBM schema and fail fast instead of a cryptic KeyError mid-run.
REQUIRED_COLS = [
    "customerID",
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
    "Churn",
]


def load_data() -> pd.DataFrame:
    if not CSV_PATH.exists():
        try:
            pd.read_csv(SOURCE_URL).to_csv(CSV_PATH, index=False)
        except Exception as exc:
            raise SystemExit(
                f"Dataset not found at {CSV_PATH} and download from "
                f"{SOURCE_URL} failed ({exc}). Place "
                "Telco-Customer-Churn.csv next to train.py and retry."
            ) from exc
    try:
        df = pd.read_csv(CSV_PATH)
    except Exception as exc:
        raise SystemExit(
            f"Could not parse {CSV_PATH} ({exc}). It may be empty or "
            "corrupt; restore it from "
            f"{SOURCE_URL} and retry."
        ) from exc
    if df.empty:
        raise SystemExit(
            f"{CSV_PATH} has no data rows. Restore it from "
            f"{SOURCE_URL} and retry."
        )
    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise SystemExit(
            f"{CSV_PATH} is missing columns {missing}. Restore the full "
            f"21-column dataset from {SOURCE_URL} and retry."
        )
    # Blank/whitespace TotalCharges (11 new customers with tenure=0) coerce
    # to NaN here; the pipeline's first step (feature_eng.impute_and_engineer)
    # zero-fills them only on tenure==0 rows, so train and serve agree.
    # Any other NaN falls through to the median imputer (fit on train folds
    # only), so test statistics never leak. tenure=0 itself is legit.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    return df


def plot_eda(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    df["Churn"].value_counts().sort_index().plot(
        kind="bar", ax=ax[0], title="Churn distribution (0 = No, 1 = Yes)"
    )
    df.groupby("Contract")["Churn"].mean().plot(
        kind="bar", ax=ax[1], title="Churn rate by contract"
    )
    df.boxplot(column="tenure", by="Churn", ax=ax[2])
    ax[2].set_title("Tenure by churn class")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "eda_churn.png", dpi=150)
    plt.close(fig)


def build_preprocessor(cat_cols: list) -> ColumnTransformer:
    # NUM_COLS / cat_cols name raw form columns; engineered columns are
    # appended by the impute_and_engineer step that always runs first.
    num_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        [
            ("num", num_pipe, NUM_COLS + ENGINEERED_NUM),
            ("cat", cat_pipe, list(cat_cols) + ENGINEERED_CAT),
        ]
    )


def build_pipeline(model, cat_cols: list) -> Pipeline:
    return Pipeline(
        [
            (
                "engineer",
                FunctionTransformer(impute_and_engineer, validate=False),
            ),
            ("prep", build_preprocessor(cat_cols)),
            ("model", model),
        ]
    )


def lr_grid() -> dict:
    # sklearn 1.10 dropped the penalty/C parametrization in favor of
    # alpha/l1_ratio (alpha = 1/C). Detect the API so this runs anywhere.
    if "penalty" in LogisticRegression().get_params():
        return {
            "model__C": [0.01, 0.1, 1, 10],
            "model__penalty": ["l2"],
            "model__solver": ["lbfgs"],
        }
    return {
        "model__alpha": [0.1, 1.0, 10.0, 100.0],
        "model__l1_ratio": [0],
        "model__solver": ["lbfgs"],
    }


def main() -> None:
    df = load_data()
    print("shape:", df.shape)
    print("missing:\n", df.isna().sum()[df.isna().sum() > 0])
    print(df["Churn"].value_counts().to_dict())
    print(df["Churn"].value_counts(normalize=True).round(3).to_dict())

    df = df.drop(columns=["customerID"])
    unexpected = set(df["Churn"].dropna().unique()) - {"No", "Yes"}
    if unexpected:
        raise SystemExit(
            f"Unexpected Churn labels {sorted(unexpected)}; expected only "
            "'No'/'Yes'. Check the dataset for corruption."
        )
    df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})
    if df["Churn"].isna().any():
        raise SystemExit(
            "Churn column has missing labels after mapping; "
            "check the dataset for corruption."
        )
    plot_eda(df)
    print("saved eda_churn.png")

    cat_cols = [c for c in df.columns if c not in NUM_COLS + ["Churn"]]
    X = df.drop(columns=["Churn"])
    y = df["Churn"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    print("train/test:", X_train.shape, X_test.shape)

    models = {
        "Logistic Regression": build_pipeline(
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            cat_cols,
        ),
        "Random Forest": build_pipeline(
            RandomForestClassifier(
                class_weight="balanced", random_state=RANDOM_STATE, n_jobs=-1
            ),
            cat_cols,
        ),
        "Gradient Boosting": build_pipeline(
            GradientBoostingClassifier(random_state=RANDOM_STATE), cat_cols
        ),
        "KNN": build_pipeline(KNeighborsClassifier(), cat_cols),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "Accuracy": "accuracy",
        "Precision": "precision",
        "Recall": "recall",
        "F1": "f1",
        "ROC-AUC": "roc_auc",
    }
    baseline_rows = []
    for name, pipe in models.items():
        scores = cross_validate(
            pipe, X_train, y_train, cv=cv, scoring=list(scoring.values()), n_jobs=-1
        )
        row = {"Model": name}
        for label, key in scoring.items():
            vals = scores[f"test_{key}"]
            row[label] = f"{vals.mean():.3f} +- {vals.std():.3f}"
        baseline_rows.append(row)
        print(name, row["F1"])
    baseline = pd.DataFrame(baseline_rows).set_index("Model")
    baseline.to_csv(BASE / "hasil_cv_baseline.csv")

    param_grids = {
        "Logistic Regression": ("grid", lr_grid()),
        "KNN": (
            "grid",
            {
                "model__n_neighbors": [5, 11, 21, 31],
                "model__weights": ["uniform", "distance"],
            },
        ),
        "Random Forest": (
            "random",
            {
                "model__n_estimators": [100, 200, 300],
                "model__max_depth": [5, 8, 12, None],
                "model__min_samples_leaf": [1, 3, 5, 10],
                "model__max_features": ["sqrt", "log2"],
            },
        ),
        "Gradient Boosting": (
            "random",
            {
                "model__n_estimators": [100, 200, 300],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.7, 0.85, 1.0],
            },
        ),
    }

    tuned = {}
    tuning_rows = []
    for name, (kind, grid) in param_grids.items():
        if kind == "grid":
            search = GridSearchCV(models[name], grid, scoring="f1", cv=cv, n_jobs=-1)
            method = "GridSearchCV"
        else:
            search = RandomizedSearchCV(
                models[name],
                grid,
                n_iter=12,
                scoring="f1",
                cv=cv,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            )
            method = "RandomizedSearchCV"
        search.fit(X_train, y_train)
        tuned[name] = search.best_estimator_
        tuning_rows.append(
            {
                "Model": name,
                "Method": method,
                "Best CV F1": round(float(search.best_score_), 3),
                "Best Params": {
                    k.replace("model__", ""): v
                    for k, v in search.best_params_.items()
                },
            }
        )
        print(name, "best CV F1:", round(float(search.best_score_), 3))
    tuning = pd.DataFrame(tuning_rows).set_index("Model")
    tuning.to_csv(BASE / "hasil_tuning.csv")

    test_rows = []
    for name, est in tuned.items():
        proba = est.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        test_rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred),
                "Recall": recall_score(y_test, pred),
                "F1": f1_score(y_test, pred),
                "ROC-AUC": roc_auc_score(y_test, proba),
                "PR-AUC": average_precision_score(y_test, proba),
            }
        )
    test_table = pd.DataFrame(test_rows).set_index("Model").round(3)
    test_table.to_csv(BASE / "hasil_test.csv")
    print(test_table)

    ax = test_table[["Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]].plot(
        kind="bar", figsize=(11, 5), rot=0
    )
    ax.set_title("Model comparison on the test set")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower right", ncol=5)
    plt.tight_layout()
    plt.savefig(IMG_DIR / "perbandingan_model.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    for name, est in tuned.items():
        RocCurveDisplay.from_estimator(est, X_test, y_test, ax=ax[0], name=name)
        PrecisionRecallDisplay.from_estimator(est, X_test, y_test, ax=ax[1], name=name)
    ax[0].set_title("ROC curve")
    ax[1].set_title("Precision-Recall curve")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "kurva_roc_pr.png", dpi=150)
    plt.close(fig)

    best_name = max(tuned, key=lambda n: tuning.loc[n, "Best CV F1"])
    best_model = tuned[best_name]
    print("best model by CV F1:", best_name)

    # Calibrate the winner so the probability shown on the Predict page
    # means what it says. cv=5 (int -> plain StratifiedKFold, no shuffle)
    # is fully deterministic; sigmoid needs no random_state. The outer CV
    # below reuses the shuffled `cv` splitter (random_state=42), so both
    # thresholds below are reproducible run to run.
    calibrated = CalibratedClassifierCV(
        estimator=best_model, method="sigmoid", cv=5
    )
    calibrated.fit(X_train, y_train)
    print("calibration: sigmoid, cv=5")

    proba_cv = cross_val_predict(
        calibrated, X_train, y_train, cv=cv, method="predict_proba"
    )[:, 1]
    prec, rec, thr = precision_recall_curve(y_train, proba_cv)
    f1_at_thr = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    threshold = float(thr[int(np.argmax(f1_at_thr))])
    print("threshold F1 from calibrated CV PR curve:", round(threshold, 3))
    # Second, recall-oriented threshold: highest F1 among cutoffs with
    # recall >= 0.85 (falls back to the max-recall cutoff if none qualify).
    eligible = np.where(rec[:-1] >= 0.85)[0]
    if len(eligible):
        threshold_recall = float(thr[eligible[int(np.argmax(f1_at_thr[eligible]))]])
    else:
        threshold_recall = float(thr[int(np.argmax(rec[:-1]))])
    print("threshold recall>=0.85:", round(threshold_recall, 3))

    proba_test = calibrated.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= threshold).astype(int)
    print(classification_report(y_test, pred_test, target_names=["No churn", "Churn"]))
    print("ROC-AUC:", round(float(roc_auc_score(y_test, proba_test)), 3))

    ConfusionMatrixDisplay(
        confusion_matrix(y_test, pred_test), display_labels=["No churn", "Churn"]
    ).plot(cmap="Blues")
    plt.title(f"Confusion matrix - {best_name} (threshold {threshold:.2f})")
    plt.tight_layout()
    plt.savefig(IMG_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    perm = permutation_importance(
        calibrated, X_test, y_test, scoring="f1", n_repeats=5,
        random_state=RANDOM_STATE, n_jobs=-1,
    )
    importance = pd.Series(
        perm.importances_mean, index=X_test.columns
    ).sort_values(ascending=False)
    importance.to_csv(BASE / "feature_importance.csv")
    importance.head(10).sort_values().plot(
        kind="barh", figsize=(8, 5),
        title="Top 10 features (permutation importance, F1)",
    )
    plt.tight_layout()
    plt.savefig(IMG_DIR / "feature_importance.png", dpi=150)
    plt.close()
    print(importance.head(10).to_dict())

    # Per-segment evaluation on the held-out test set: Contract x
    # tenure_bucket, scored by the shipped (calibrated) pipeline at the F1
    # threshold. tenure_bucket is recomputed from raw tenure with the same
    # bins as the pipeline, so the CSV matches serving behavior.
    seg = X_test.copy()
    seg["tenure_bucket"] = tenure_bucket_of(seg["tenure"]).tolist()
    seg["proba"] = calibrated.predict_proba(X_test)[:, 1]
    seg["pred"] = (seg["proba"] >= threshold).astype(int)
    seg["actual"] = y_test.values
    seg_rows = []
    for (contract, bucket), g in seg.groupby(["Contract", "tenure_bucket"]):
        seg_rows.append(
            {
                "Contract": contract,
                "tenure_bucket": bucket,
                "n": int(len(g)),
                "churn_rate": round(float(g["actual"].mean()), 3),
                "Precision": round(
                    float(
                        precision_score(
                            g["actual"], g["pred"], zero_division=0
                        )
                    ),
                    3,
                ),
                "Recall": round(
                    float(
                        recall_score(g["actual"], g["pred"], zero_division=0)
                    ),
                    3,
                ),
                "F1": round(
                    float(f1_score(g["actual"], g["pred"], zero_division=0)),
                    3,
                ),
            }
        )
    seg_table = (
        pd.DataFrame(seg_rows)
        .set_index(["Contract", "tenure_bucket"])
        .sort_index()
    )
    seg_table.to_csv(BASE / "hasil_segmen.csv")
    print(seg_table)

    artifact = {
        "pipeline": calibrated,
        "threshold": threshold,
        "threshold_recall": threshold_recall,
        "calibration": {"method": "sigmoid", "cv": 5},
        "model_name": best_name,
        "features": X.columns.tolist(),
        "num_cols": NUM_COLS,
        "cat_cols": cat_cols,
        "cat_options": {c: sorted(X[c].unique().tolist()) for c in cat_cols},
        "num_ranges": {
            c: [float(X[c].min()), float(X[c].max()), float(X[c].median())]
            for c in NUM_COLS
        },
    }
    joblib.dump(artifact, BASE / "model_churn.joblib")
    print("saved:", BASE / "model_churn.joblib")

    loaded = joblib.load(BASE / "model_churn.joblib")
    sample = X_test.iloc[[0]]
    p = float(loaded["pipeline"].predict_proba(sample)[0, 1])
    print(
        "sanity proba:", round(p, 3),
        "->", "Churn" if p >= loaded["threshold"] else "No churn",
        "| actual:", "Churn" if y_test.iloc[0] == 1 else "No churn",
    )
    print("done.")


if __name__ == "__main__":
    main()
