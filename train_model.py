"""Select on out-of-fold predictions, then evaluate on the official test split."""

import json

import joblib
import numpy as np
import sklearn
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from threadpoolctl import threadpool_limits

from chart import benchmark
from income import (
    DIGEST,
    FEATURES,
    NUM,
    REPORT,
    ROOT,
    SEED,
    archive,
    candidate,
    read_split,
)


def cutoff(y, p):
    precision, recall, thresholds = precision_recall_curve(y, p)
    f = (
        2
        * precision[:-1]
        * recall[:-1]
        / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    )
    return float(thresholds[np.argmax(f)])


def rates(y, p, t):
    tn, fp, fn, tp = confusion_matrix(y, p >= t, labels=[0, 1]).ravel().tolist()
    return {
        "n": len(y),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": (tn + tp) / len(y),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "fpr": fp / max(tn + fp, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
    }


def select(x, y):
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    scores = {}
    for name, features in [
        ("Prior", FEATURES),
        ("Original inputs", NUM),
        ("Logistic regression", FEATURES),
        ("Gradient boosting", FEATURES),
    ]:
        model = candidate(
            name if name != "Original inputs" else "Logistic regression",
            numeric_only=name == "Original inputs",
        )

        p = cross_val_predict(model, x[features], y, cv=folds, method="predict_proba")[
            :, 1
        ]
        scores[name] = {
            "ap": average_precision_score(y, p),
            "auc": roc_auc_score(y, p),
            "threshold": cutoff(y, p),
        }
        print(name, scores[name], flush=True)
    winner = max(
        ["Logistic regression", "Gradient boosting"], key=lambda k: scores[k]["ap"]
    )
    return winner, scores


def main():
    raw = archive()
    train, y = read_split(raw, "data")
    name, scores = select(train[FEATURES], y)
    t = scores[name]["threshold"]
    model = candidate(name).fit(train[FEATURES], y)
    test, actual = read_split(raw, "test")
    p = model.predict_proba(test[FEATURES])[:, 1]
    audit = {}
    for group, idx in test.groupby("sex").groups.items():
        audit[group] = rates(actual.loc[idx], p[idx], t)
    report = {
        "model": name,
        "threshold": t,
        "sha256": DIGEST,
        "sklearn": sklearn.__version__,
        "seed": SEED,
        "features": FEATURES,
        "train_rows": len(y),
        "cv": scores,
        "test": dict(
            **rates(actual, p, t),
            auc=roc_auc_score(actual, p),
            ap=average_precision_score(actual, p),
            prevalence=float(actual.mean()),
            brier=brier_score_loss(actual, p),
        ),
        "default_threshold": rates(actual, p, 0.5),
        "by_recorded_sex": audit,
    }
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    REPORT.with_name("benchmark.svg").write_text(benchmark(scores), encoding="utf8")
    out = ROOT / "artifacts/model.joblib"
    out.parent.mkdir(exist_ok=True)
    joblib.dump({"model": model, "report": report}, out, compress=3)
    print(REPORT, out, report["test"])


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
