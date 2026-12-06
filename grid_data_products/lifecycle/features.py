"""Feature frame for the lifecycle models.

One builder shared by every consumer - scikit-learn training, the
serving bundle, the monitoring report - so the features a model is
scored on are exactly the features it was trained on. (The PySpark ML
run assembles the same columns in Spark; the split column guarantees
both stacks see identical rows.)
"""

from __future__ import annotations

import pandas as pd

from .dataset import BINARY, CATEGORICAL, NUMERIC

ALL_FEATURES = NUMERIC + BINARY + CATEGORICAL


def to_frame(rows: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    for col in CATEGORICAL:
        df[col] = df[col].astype(str)
    return df


def split_frames(df: pd.DataFrame):
    """The product's frozen split assignment, as three frames."""
    return (df[df["split"] == "train"].reset_index(drop=True),
            df[df["split"] == "validation"].reset_index(drop=True),
            df[df["split"] == "holdout"].reset_index(drop=True))
