"""Objective speech metrics; used on full or sufficiently long speech segments."""

import numpy as np


def si_snr_db(reference: np.ndarray, predicted: np.ndarray) -> float:
    reference = np.asarray(reference, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = reference - reference.mean()
    predicted = predicted - predicted.mean()
    projected = (np.dot(predicted, reference) / (np.dot(reference, reference) + 1e-8)) * reference
    noise = predicted - projected
    return float(
        10.0 * np.log10((np.dot(projected, projected) + 1e-8) / (np.dot(noise, noise) + 1e-8))
    )


def stoi_score(reference: np.ndarray, predicted: np.ndarray, sample_rate: int) -> float:
    from pystoi import stoi

    return float(stoi(reference, predicted, sample_rate, extended=False))
