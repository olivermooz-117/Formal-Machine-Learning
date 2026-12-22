"""Module 02 exercises."""
import numpy as np


def impute_median(train, test):
    """Fill NaNs in both 1-D arrays with the median of train."""
    median = np.nanmedian(train)
    return (np.where(np.isnan(train), median, train),
            np.where(np.isnan(test), median, test))


def min_max_scale(train, test):
    """Scale both arrays using the min and max of train (assume max > min)."""
    low, high = np.min(train), np.max(train)
    return (train - low) / (high - low), (test - low) / (high - low)


def one_hot(values, categories):
    """Return an int matrix (len(values) x len(categories))."""
    return np.array(
        [[value == category for category in categories] for value in values],
        dtype=int)
