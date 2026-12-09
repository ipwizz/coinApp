from dataclasses import dataclass

import cv2
import numpy as np


DIFFERENCE_THRESHOLD = 32
MIN_REGION_AREA = 50
MIN_REGION_WIDTH = 5
MIN_REGION_HEIGHT = 5
MIN_ALIGNMENT_CORRELATION = 0.7


@dataclass(frozen=True)
class DifferenceRegion:
    x: int
    y: int
    width: int
    height: int

    @property
    def center_x(self) -> int:
        return self.x + self.width // 2

    @property
    def center_y(self) -> int:
        return self.y + self.height // 2


@dataclass(frozen=True)
class DifferenceAnalysis:
    regions: tuple[DifferenceRegion, ...]
    comparison_to_reference: np.ndarray


def _validate_pair(reference: np.ndarray, comparison: np.ndarray) -> None:
    for image in (reference, comparison):
        if image.size == 0:
            raise ValueError("비교할 이미지가 비어 있습니다.")
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise ValueError("이미지는 8비트 BGR 컬러 형식이어야 합니다.")

    if reference.shape != comparison.shape:
        raise ValueError("비교할 두 이미지의 크기가 같아야 합니다.")


def analyze_differences(
    reference: np.ndarray, comparison: np.ndarray
) -> DifferenceAnalysis:
    _validate_pair(reference, comparison)

    reference_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
    comparison_gray = cv2.cvtColor(comparison, cv2.COLOR_BGR2GRAY)
    warp = np.eye(2, 3, dtype=np.float32)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        200,
        1e-7,
    )
    try:
        correlation, warp = cv2.findTransformECC(
            reference_gray,
            comparison_gray,
            warp,
            cv2.MOTION_EUCLIDEAN,
            criteria,
            None,
            5,
        )
    except cv2.error as error:
        raise ValueError(f"두 이미지를 정렬하지 못했습니다: {error}") from error

    if not np.isfinite(correlation) or correlation < MIN_ALIGNMENT_CORRELATION:
        raise ValueError("두 이미지의 공통 영역을 충분히 정렬할 수 없습니다.")

    aligned_comparison = cv2.warpAffine(
        comparison,
        warp,
        (reference.shape[1], reference.shape[0]),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REPLICATE,
    )
    channel_differences = cv2.absdiff(reference, aligned_comparison)
    difference_mask = (
        channel_differences.max(axis=2) > DIFFERENCE_THRESHOLD
    ).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(
        difference_mask, connectivity=8
    )

    regions = [
        DifferenceRegion(
            x=int(stats[index, cv2.CC_STAT_LEFT]),
            y=int(stats[index, cv2.CC_STAT_TOP]),
            width=int(stats[index, cv2.CC_STAT_WIDTH]),
            height=int(stats[index, cv2.CC_STAT_HEIGHT]),
        )
        for index in range(1, count)
        if stats[index, cv2.CC_STAT_AREA] >= MIN_REGION_AREA
        and stats[index, cv2.CC_STAT_WIDTH] >= MIN_REGION_WIDTH
        and stats[index, cv2.CC_STAT_HEIGHT] >= MIN_REGION_HEIGHT
    ]
    comparison_to_reference = cv2.invertAffineTransform(warp)
    return DifferenceAnalysis(
        regions=tuple(sorted(regions, key=lambda region: (region.y, region.x))),
        comparison_to_reference=comparison_to_reference,
    )


def detect_difference_regions(
    reference: np.ndarray, comparison: np.ndarray
) -> list[DifferenceRegion]:
    return list(analyze_differences(reference, comparison).regions)


def find_region_at_point(
    regions: list[DifferenceRegion], x: int, y: int
) -> int | None:
    for index, region in enumerate(regions):
        if (
            region.x <= x < region.x + region.width
            and region.y <= y < region.y + region.height
        ):
            return index
    return None


def map_comparison_point_to_reference(
    x: int, y: int, comparison_to_reference: np.ndarray
) -> tuple[int, int]:
    if (
        comparison_to_reference.shape != (2, 3)
        or not np.isfinite(comparison_to_reference).all()
    ):
        raise ValueError("이미지 좌표 변환이 유효하지 않습니다.")

    point = comparison_to_reference @ np.array([x, y, 1], dtype=np.float64)
    return round(float(point[0])), round(float(point[1]))
