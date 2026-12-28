"""Train / validation / test periods for ESA-ADB Mission1.

Each period is [start, end): start included, end excluded.
Validation is the last 3 months of the training years; test is 2007 onwards.
Never choose thresholds, merge gaps or normalisation on the test period.
"""
import pandas as pd

SPLITS: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = {
    "train": (pd.Timestamp("2000-01-01"), pd.Timestamp("2006-10-01")),
    "val": (pd.Timestamp("2006-10-01"), pd.Timestamp("2007-01-01")),
    "test": (pd.Timestamp("2007-01-01"), pd.Timestamp("2014-01-01")),
}

VAL_START = SPLITS["val"][0]
TEST_START = SPLITS["test"][0]  # everything before this may be explored freely
