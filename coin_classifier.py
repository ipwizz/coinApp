from dataclasses import dataclass
import math

import cv2
import numpy as np

from coin_vision import CircleCandidate


COIN_DIAMETERS_MM = {
    10: (18.00, 22.86),
    50: (21.60,),
    100: (24.00,),
    500: (26.50,),
}
SILVER_DENOMINATIONS = (50, 100, 500)
COPPER_SATURATION_THRESHOLD = 60.0
MAX_SIZE_ERROR_FOR_CONFIDENT_CLASSIFICATION = 0.08
SCALE_MODEL_AMBIGUITY_SCORE_MARGIN = 0.001


@dataclass(frozen=True)
class ClassifiedCoin:
    candidate: CircleCandidate
    denomination: int
    radius_px: float
    saturation: float
    relative_size_error: float
    needs_review: bool


@dataclass(frozen=True)
class CoinSummary:
    counts: dict[int, int]
    total_won: int
    detections: tuple[ClassifiedCoin, ...]
    estimated_pixels_per_mm: float | None


def _estimate_outer_radius(gray: np.ndarray, candidate: CircleCandidate) -> float:
    radii = np.arange(max(3, candidate.radius - 14), candidate.radius + 19)
    angles = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    x = candidate.center_x + np.outer(radii, np.cos(angles))
    y = candidate.center_y + np.outer(radii, np.sin(angles))
    samples = cv2.remap(
        gray.astype(np.float32),
        x.astype(np.float32),
        y.astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    profile = np.median(samples, axis=1).astype(np.float32).reshape(-1, 1)
    profile = cv2.GaussianBlur(profile, (3, 1), 0).ravel()
    edge_strength = np.abs(np.diff(profile))
    threshold = max(float(edge_strength.max()) * 0.35, 3.0)
    peaks = [
        index
        for index in range(1, len(edge_strength) - 1)
        if edge_strength[index] >= edge_strength[index - 1]
        and edge_strength[index] >= edge_strength[index + 1]
        and edge_strength[index] >= threshold
    ]
    if not peaks:
        return float(candidate.radius)

    outermost_peak = max(peaks, key=lambda index: radii[index])
    return float((radii[outermost_peak] + radii[outermost_peak + 1]) / 2)


def _mean_inner_saturation(
    hsv_saturation: np.ndarray, candidate: CircleCandidate
) -> float:
    height, width = hsv_saturation.shape
    left = max(0, candidate.center_x - candidate.radius)
    right = min(width, candidate.center_x + candidate.radius + 1)
    top = max(0, candidate.center_y - candidate.radius)
    bottom = min(height, candidate.center_y + candidate.radius + 1)
    saturation = hsv_saturation[top:bottom, left:right]
    mask = np.zeros(saturation.shape, dtype=np.uint8)
    center = (candidate.center_x - left, candidate.center_y - top)
    inner_radius = max(1, round(candidate.radius * 0.55))
    cv2.circle(mask, center, inner_radius, 255, -1)
    return float(cv2.mean(saturation, mask=mask)[0])


def _fit_common_scale(
    radii: list[float], is_copper: list[bool]
) -> tuple[float, list[float], list[float], set[int]]:
    allowed_diameters = [
        COIN_DIAMETERS_MM[10]
        if copper
        else tuple(COIN_DIAMETERS_MM[value][0] for value in SILVER_DENOMINATIONS)
        for copper in is_copper
    ]
    seed_scales = [
        2 * radius / diameter
        for radius, diameters in zip(radii, allowed_diameters)
        for diameter in diameters
    ]

    fits_by_labels: dict[
        tuple[int, ...], tuple[float, float, list[float], list[float]]
    ] = {}
    for scale in seed_scales:
        assignments: list[float] = []
        for _ in range(12):
            assignments = [
                min(
                    diameters,
                    key=lambda diameter: abs(
                        math.log(radius / (scale * diameter / 2))
                    ),
                )
                for radius, diameters in zip(radii, allowed_diameters)
            ]
            scale = math.exp(
                sum(
                    math.log(radius / (diameter / 2))
                    for radius, diameter in zip(radii, assignments)
                )
                / len(radii)
            )

        residuals = [
            abs(math.log(radius / (scale * diameter / 2)))
            for radius, diameter in zip(radii, assignments)
        ]
        score = sum(residual**2 for residual in residuals)
        labels = tuple(
            10
            if copper
            else min(
                SILVER_DENOMINATIONS,
                key=lambda value: abs(COIN_DIAMETERS_MM[value][0] - diameter),
            )
            for copper, diameter in zip(is_copper, assignments)
        )
        current_fit = fits_by_labels.get(labels)
        if current_fit is None or score < current_fit[0]:
            fits_by_labels[labels] = score, scale, assignments, residuals

    if not fits_by_labels:
        raise ValueError("동전 크기를 분류할 후보가 없습니다.")
    best_labels, best_fit = min(fits_by_labels.items(), key=lambda item: item[1][0])
    best_score, scale, assignments, residuals = best_fit
    ambiguous_indices = {
        index
        for labels, fit in fits_by_labels.items()
        if labels != best_labels
        and fit[0] <= best_score + SCALE_MODEL_AMBIGUITY_SCORE_MARGIN
        for index, (best_label, alternative_label) in enumerate(
            zip(best_labels, labels)
        )
        if best_label != alternative_label
    }
    relative_errors = [abs(math.exp(residual) - 1) for residual in residuals]
    return scale, assignments, relative_errors, ambiguous_indices


def classify_coins(
    image: np.ndarray, candidates: list[CircleCandidate]
) -> CoinSummary:
    if image.size == 0:
        raise ValueError("이미지가 비어 있습니다.")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("이미지는 8비트 BGR 컬러 형식이어야 합니다.")

    counts = {denomination: 0 for denomination in COIN_DIAMETERS_MM}
    if not candidates:
        return CoinSummary(
            counts=counts,
            total_won=0,
            detections=(),
            estimated_pixels_per_mm=None,
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv_saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[:, :, 1]
    radii = [_estimate_outer_radius(gray, item) for item in candidates]
    saturations = [_mean_inner_saturation(hsv_saturation, item) for item in candidates]
    is_copper = [
        saturation >= COPPER_SATURATION_THRESHOLD for saturation in saturations
    ]
    scale, diameters, relative_errors, ambiguous_indices = _fit_common_scale(
        radii, is_copper
    )

    detections = []
    for index, (
        candidate,
        radius,
        saturation,
        copper,
        diameter,
        size_error,
    ) in enumerate(
        zip(candidates, radii, saturations, is_copper, diameters, relative_errors)
    ):
        denomination = (
            10
            if copper
            else min(
                SILVER_DENOMINATIONS,
                key=lambda value: abs(COIN_DIAMETERS_MM[value][0] - diameter),
            )
        )
        counts[denomination] += 1
        detections.append(
            ClassifiedCoin(
                candidate=candidate,
                denomination=denomination,
                radius_px=radius,
                saturation=saturation,
                relative_size_error=size_error,
                needs_review=(
                    index in ambiguous_indices
                    or size_error > MAX_SIZE_ERROR_FOR_CONFIDENT_CLASSIFICATION
                    or (
                        COPPER_SATURATION_THRESHOLD - 20
                        <= saturation
                        <= COPPER_SATURATION_THRESHOLD + 20
                    )
                ),
            )
        )

    total_won = sum(
        denomination * count for denomination, count in counts.items()
    )
    return CoinSummary(
        counts=counts,
        total_won=total_won,
        detections=tuple(detections),
        estimated_pixels_per_mm=scale,
    )
