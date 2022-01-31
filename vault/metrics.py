"""Image quality and steganalysis metrics used by the CLI, API, and tests."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

C1 = (0.01 * 255.0) ** 2
C2 = (0.03 * 255.0) ** 2
WINDOW = 8
SIGMA = 1.5


def _rgb(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image)
    if array.ndim == 2:
        return np.stack([array] * 3, axis=-1).astype(np.float64)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("image must be two-dimensional or have three channels")
    return array[:, :, :3].astype(np.float64)


def psnr(reference: np.ndarray, candidate: np.ndarray) -> float:
    first, second = _rgb(reference), _rgb(candidate)
    if first.shape != second.shape:
        raise ValueError("PSNR requires images of identical shape")
    mse = float(np.mean((first - second) ** 2))
    if mse == 0.0:
        return math.inf
    return 10.0 * math.log10((255.0 * 255.0) / mse)


def _gaussian_kernel(size: int = WINDOW, sigma: float = SIGMA) -> np.ndarray:
    axis = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    kernel = np.exp(-(axis * axis) / (2.0 * sigma * sigma))
    return kernel / kernel.sum()


def _convolve_axis(channel: np.ndarray, kernel: np.ndarray, axis: int) -> np.ndarray:
    pad = len(kernel) // 2
    if axis == 1:
        padded = np.pad(channel, ((0, 0), (pad, pad)), mode="reflect")
        length = channel.shape[1]
        return sum(kernel[i] * padded[:, i : i + length] for i in range(len(kernel)))
    padded = np.pad(channel, ((pad, pad), (0, 0)), mode="reflect")
    length = channel.shape[0]
    return sum(kernel[i] * padded[i : i + length, :] for i in range(len(kernel)))


def _blur(channel: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    return _convolve_axis(_convolve_axis(channel, kernel, 1), kernel, 0)


def ssim(reference: np.ndarray, candidate: np.ndarray) -> float:
    """Global SSIM with an 8x8 Gaussian window (sigma 1.5, biased variances).

    The window statistics are computed by separable reflection-padded
    convolution, which keeps the score independent of image dimensions.
    """

    first, second = _rgb(reference), _rgb(candidate)
    if first.shape != second.shape:
        raise ValueError("SSIM requires images of identical shape")
    kernel = _gaussian_kernel()
    luma_a = 0.299 * first[:, :, 0] + 0.587 * first[:, :, 1] + 0.114 * first[:, :, 2]
    luma_b = 0.299 * second[:, :, 0] + 0.587 * second[:, :, 1] + 0.114 * second[:, :, 2]
    mu_a = _blur(luma_a, kernel)
    mu_b = _blur(luma_b, kernel)
    mu_aa = _blur(luma_a * luma_a, kernel)
    mu_bb = _blur(luma_b * luma_b, kernel)
    mu_ab = _blur(luma_a * luma_b, kernel)
    var_a = mu_aa - mu_a * mu_a
    var_b = mu_bb - mu_b * mu_b
    cov = mu_ab - mu_a * mu_b
    numerator = (2.0 * mu_a * mu_b + C1) * (2.0 * cov + C2)
    denominator = (mu_a * mu_a + mu_b * mu_b + C1) * (var_a + var_b + C2)
    return float(np.mean(numerator / denominator))


def lsb_entropy(image: np.ndarray) -> float:
    plane = np.asarray(image).reshape(-1)
    ones = float(np.count_nonzero(plane & 0x01))
    total = float(plane.size)
    if total == 0.0:
        return 0.0
    ratio = ones / total
    if ratio in (0.0, 1.0):
        return 0.0
    return float(-(ratio * math.log2(ratio) + (1.0 - ratio) * math.log2(1.0 - ratio)))


def chi_square(image: np.ndarray) -> dict[str, float]:
    """Westfeld pair-of-values chi-square statistic with a Wilson-Hilferty p-value."""

    values = np.asarray(image)
    if values.ndim == 3:
        values = values[:, :, :3]
    histogram = np.bincount(values.reshape(-1), minlength=256).astype(np.float64)
    pairs = histogram.reshape(128, 2)
    expected = pairs.mean(axis=1)
    valid = expected > 0
    deviations = (pairs[valid, 0] - expected[valid]) ** 2 + (pairs[valid, 1] - expected[valid]) ** 2
    statistic = float(np.sum(deviations / expected[valid]))
    degrees = int(valid.sum())
    if degrees <= 0:
        return {"statistic": 0.0, "degrees_of_freedom": 0, "p_value": 0.0}
    transformed = (statistic / degrees) ** (1.0 / 3.0)
    correction = 1.0 - 2.0 / (9.0 * degrees)
    spread = math.sqrt(2.0 / (9.0 * degrees))
    z_value = (transformed - correction) / spread
    p_value = 0.5 * math.erfc(z_value / math.sqrt(2.0))
    return {
        "statistic": statistic,
        "degrees_of_freedom": degrees,
        "p_value": float(min(max(p_value, 0.0), 1.0)),
    }


def image_metrics(image: np.ndarray) -> dict[str, float]:
    report = chi_square(image)
    report["lsb_entropy"] = lsb_entropy(image)
    return report


def summarise(images: Sequence[np.ndarray]) -> dict[str, float]:
    reports = [image_metrics(image) for image in images]
    count = max(1, len(reports))
    return {
        "mean_p_value": sum(item["p_value"] for item in reports) / count,
        "mean_lsb_entropy": sum(item["lsb_entropy"] for item in reports) / count,
    }
