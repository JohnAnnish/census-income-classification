"""Shared input contract, verified UCI data and candidate estimators."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
URL = "https://archive.ics.uci.edu/static/public/2/adult.zip"
DIGEST = "7537312dd56c2b98035880805ce99e68183a30ee468aa5329d6df0fbb3cc21bb"
REPORT = ROOT / "reports/metrics.json"
SEED = 42
COLUMNS = [
    "age",
    "workclass",
    "weight",
    "education",
    "level",
    "marital",
    "occupation",
    "relationship",
    "race",
    "sex",
    "gain",
    "loss",
    "hours",
    "country",
    "income",
]
NUM = ["age", "level", "hours"]
CAT = ["workclass", "occupation"]
FEATURES = NUM + CAT
EDUCATION = [
    "Preschool",
    "1st–4th",
    "5th–6th",
    "7th–8th",
    "9th",
    "10th",
    "11th",
    "12th (no diploma)",
    "High school",
    "Some college",
    "Associate (vocational)",
    "Associate (academic)",
    "Bachelor’s",
    "Master’s",
    "Professional degree",
    "Doctorate",
]


def archive(path=ROOT / "data/adult.zip"):
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=45) as response:
            raw = response.read()
    if sha256(raw).hexdigest() != DIGEST:
        raise ValueError(
            "Adult archive checksum mismatch. Verify the source and cached data/adult.zip."
        )
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return raw


def read_split(raw, split):
    if split not in ("data", "test"):
        raise ValueError("Expected data or test")
    with ZipFile(BytesIO(raw)) as z, z.open("adult." + split) as source:
        df = pd.read_csv(
            source, names=COLUMNS, skipinitialspace=True, comment="|", na_values="?"
        )
    labels = df.income.str.rstrip(".").map({"<=50K": 0, ">50K": 1})
    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Invalid income labels")
    for key, lo, hi in [("age", 17, 90), ("hours", 1, 99), ("level", 1, 16)]:
        if not df[key].between(lo, hi).all() or (df[key] % 1 != 0).any():
            raise ValueError(f"Invalid {key}")
    df[CAT] = df[CAT].fillna("Unknown")
    return df, labels


def candidate(name, numeric_only=False):
    models = {
        "Prior": DummyClassifier(strategy="prior"),
        "Logistic regression": LogisticRegression(max_iter=500),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_leaf_nodes=15,
            l2_regularization=2,
            early_stopping=False,
            random_state=SEED,
        ),
    }
    prep = ColumnTransformer(
        [
            ("numeric", StandardScaler(), NUM),
            (
                "category",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                [] if numeric_only else CAT,
            ),
        ]
    )
    return make_pipeline(prep, models[name])
