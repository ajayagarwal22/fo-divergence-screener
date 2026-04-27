"""
Volume declining check.

Compares single-candle volumes at two exact pivot indices.
Used by divergence detection to confirm weakening participation.
"""

import pandas as pd


def volume_declining(idx1: int, idx2: int, volume: pd.Series) -> bool:
    """
    Return True if volume at idx2 is strictly less than volume at idx1.

    Both idx1 and idx2 are integer positions (iloc), not index labels.
    Comparison is on the exact candle at each pivot — never a range.
    """
    return bool(volume.iloc[idx2] < volume.iloc[idx1])
