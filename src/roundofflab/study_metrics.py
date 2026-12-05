"""Row-batched error measurements; no whole-cohort output arrays are retained."""
from __future__ import annotations

from typing import Any

import numpy as np

from .analysis import _rms
from .quantize import validate_matrix

BOOTSTRAP_SEED = 1729
DEFAULT_BOOTSTRAP_SAMPLES = 1000
MIN_BOOTSTRAP_SAMPLES = 2
MAX_BOOTSTRAP_SAMPLES = 10000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95


class _Squares:
    """Per-column scaled sum of squares, merged without squaring original data."""
    def __init__(self, columns: int):
        self.scale = np.zeros(columns)
        self.total = np.zeros(columns)
        self.count = 0

    def add(self, values: np.ndarray) -> None:
        if not np.isfinite(values).all():
            raise ValueError("nonfinite output; rescale matrices")
        # Preserve reduction order across batch boundaries, including very
        # ill-conditioned inputs. Batching controls storage, not the arithmetic.
        for row in values:
            peak = np.maximum(self.scale, np.abs(row))
            ratio = np.divide(self.scale, peak, out=np.zeros_like(peak), where=peak != 0)
            normalized = np.divide(row, peak, out=np.zeros_like(row), where=peak != 0)
            self.total = self.total * ratio**2 + normalized**2
            self.scale = peak
            self.count += 1

    def rms(self) -> np.ndarray:
        result = self.scale * np.sqrt(self.total / self.count)
        if np.any((self.scale != 0) & (result == 0)):
            raise ValueError("RMS underflow; rescale matrices")
        return result

    def mse(self) -> np.ndarray:
        rms = self.rms()
        result = rms**2
        if np.any((rms != 0) & (result == 0)):
            raise ValueError("squared-error underflow; rescale matrices")
        return result


def _mean_square(rms: np.ndarray) -> float:
    root = float(_rms(rms))
    result = root * root
    if root != 0 and result == 0:
        raise ValueError("squared-error underflow; rescale matrices")
    if not np.isfinite(result):
        raise ValueError("squared-error overflow; rescale matrices")
    return result


def _row_products(inputs: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Use the same matrix-vector contraction regardless of row batch size."""
    result = np.empty((len(inputs), len(weights)), dtype=np.float64)
    for i, row in enumerate(inputs):
        result[i] = weights @ row
    return result


def _row_error_components(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Represent row MSEs in a scaled domain without squaring large errors."""
    peaks = np.max(np.abs(values), axis=1)
    normalized = np.divide(values, peaks[:, None], out=np.zeros_like(values),
                           where=peaks[:, None] != 0)
    normalized_mse = np.sum(normalized * normalized, axis=1) / values.shape[1]
    return peaks, normalized_mse


def _resample_mse(peaks: np.ndarray, normalized_mse: np.ndarray) -> float:
    peak = float(np.max(peaks))
    if peak == 0:
        return 0.0
    scaled_mean = float(np.mean((peaks / peak) ** 2 * normalized_mse))
    result = scaled_mean * peak * peak
    if result == 0:
        raise ValueError("squared-error underflow; rescale matrices")
    if not np.isfinite(result):
        raise ValueError("bootstrap interval overflow; rescale matrices")
    return result


def _bootstrap_evidence(observed_peaks: np.ndarray, observed_normalized: np.ndarray,
                        propagated_peaks: np.ndarray, propagated_normalized: np.ndarray,
                        bootstrap_samples: int) -> dict:
    sample_count = len(observed_peaks)
    metadata = {"method": "row_percentile_bootstrap", "seed": BOOTSTRAP_SEED,
                "bootstrap_samples": bootstrap_samples, "confidence_level": BOOTSTRAP_CONFIDENCE_LEVEL,
                "minimum_samples": MIN_BOOTSTRAP_SAMPLES, "resampling_unit": "input_row",
                "sample_count": sample_count}
    if sample_count < MIN_BOOTSTRAP_SAMPLES:
        return dict(metadata, status="insufficient_samples",
                    metrics={"output_mse": None, "propagated_mse": None})
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    replicates = {name: np.empty(bootstrap_samples) for name in ("output_mse", "propagated_mse")}
    for index in range(bootstrap_samples):
        rows = rng.integers(0, sample_count, size=sample_count)
        replicates['output_mse'][index] = _resample_mse(observed_peaks[rows], observed_normalized[rows])
        replicates['propagated_mse'][index] = _resample_mse(propagated_peaks[rows], propagated_normalized[rows])
    alpha = (1 - BOOTSTRAP_CONFIDENCE_LEVEL) / 2
    intervals = {}
    for name, values in replicates.items():
        lower, upper = np.quantile(values, [alpha, 1 - alpha], method='linear')
        intervals[name] = {"lower": float(lower), "upper": float(upper)}
    return dict(metadata, status="ok", metrics=intervals)


def evaluate(weights: np.ndarray, candidate: np.ndarray, inputs: np.ndarray, *,
             batch_rows: int = 256, bootstrap_samples: int = 0) -> dict:
    """Measure both rounded-forward differences and direct error propagation.

    Lower-level API: callers managing many candidates should apply aggregate
    work budgets first. Float64 candidates/reference are retained; outputs are
    limited to row batches. No exact-arithmetic or GPU behavior is implied.
    Optional bootstrap evidence resamples input rows with a fixed seed; it is
    descriptive and does not alter the point metrics.
    """
    if type(batch_rows) is not int or not 1 <= batch_rows <= 4096:
        raise ValueError("batch_rows must be an integer from 1 to 4096")
    if type(bootstrap_samples) is not int or not 0 <= bootstrap_samples <= MAX_BOOTSTRAP_SAMPLES:
        raise ValueError(f"bootstrap_samples must be an integer from 0 to {MAX_BOOTSTRAP_SAMPLES}")
    for name, array in (("weights", weights), ("candidate", candidate), ("inputs", inputs)):
        validate_matrix(array, name)
    if weights.shape != candidate.shape or weights.shape[1] != inputs.shape[1]:
        raise ValueError("candidate shape must equal weights; input channels must match")
    w, q = np.ascontiguousarray(weights, dtype=np.float64), np.ascontiguousarray(candidate, dtype=np.float64)
    nout = w.shape[0]
    ref_stats, observed_stats, propagation_stats = (_Squares(nout) for _ in range(3))
    observed_peaks, observed_normalized = [], []
    propagated_peaks, propagated_normalized = [], []
    worst: list[dict[str, Any]] = []
    max_observed = max_propagated = 0.0
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            difference = q - w
            for start in range(0, len(inputs), batch_rows):
                x = np.ascontiguousarray(inputs[start:start+batch_rows], dtype=np.float64)
                reference = _row_products(x, w)
                output = _row_products(x, q)
                observed = output - reference
                propagated = _row_products(x, difference)
                ref_stats.add(reference); observed_stats.add(observed); propagation_stats.add(propagated)
                if bootstrap_samples:
                    peaks, normalized = _row_error_components(observed)
                    observed_peaks.append(peaks); observed_normalized.append(normalized)
                    peaks, normalized = _row_error_components(propagated)
                    propagated_peaks.append(peaks); propagated_normalized.append(normalized)
                max_observed = max(max_observed, float(np.max(np.abs(observed))))
                max_propagated = max(max_propagated, float(np.max(np.abs(propagated))))
                magnitudes = np.abs(propagated)
                channels = np.argmax(magnitudes, axis=1)
                maxima = magnitudes[np.arange(len(x)), channels]
                # At most five worst samples, with deterministic row-index ties.
                order = np.lexsort((np.arange(len(x)), -maxima))[:5]
                worst.extend({"sample_index": start + int(i), "output_channel": int(channels[i]),
                              "max_abs_error": float(maxima[i])} for i in order if maxima[i] > 0)
                worst = sorted(worst, key=lambda item: (-item['max_abs_error'], item['sample_index']))[:5]
            ref_rms = ref_stats.rms()
            observed_rms, propagated_rms = observed_stats.rms(), propagation_stats.rms()
            observed_mse, propagated_mse = _mean_square(observed_rms), _mean_square(propagated_rms)
            denom = float(_rms(ref_rms))
            relative = float(_rms(observed_rms)) / denom if denom else None
            relative_propagated = float(_rms(propagated_rms)) / denom if denom else None
            om, pm = observed_stats.mse(), propagation_stats.mse()
            if any(v is not None and not np.isfinite(v) for v in (relative, relative_propagated)):
                raise ValueError("relative-error overflow; rescale matrices")
        evidence = None
        if bootstrap_samples:
            evidence = _bootstrap_evidence(np.concatenate(observed_peaks), np.concatenate(observed_normalized),
                                           np.concatenate(propagated_peaks), np.concatenate(propagated_normalized),
                                           bootstrap_samples)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("study arithmetic overflow; rescale matrices") from exc
    result = {"metrics": {"output_mse": observed_mse, "propagated_mse": propagated_mse,
                          "output_max_abs_error": max_observed, "propagated_max_abs_error": max_propagated,
                          "relative_output_l2": relative, "relative_propagated_l2": relative_propagated},
              "channels": [{"index": i, "output_mse": float(om[i]), "propagated_mse": float(pm[i]),
                            "reference_rms": float(ref_rms[i])} for i in range(nout)],
              "worst_samples": worst,
              "rounding_mask_detected": observed_mse == 0 and propagated_mse > 0,
              "execution": {"maximum_batch_rows": min(len(inputs), batch_rows),
                            "batches": (len(inputs) + batch_rows - 1) // batch_rows}}
    if evidence is not None:
        result['confidence_intervals'] = evidence
    return result
