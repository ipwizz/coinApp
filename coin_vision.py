from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class CircleCandidate:
    center_x: int
    center_y: int
    radius: int


def decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ValueError("이미지 데이터가 비어 있습니다.")

    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("이미지를 읽을 수 없습니다. PNG 또는 JPEG 파일인지 확인해 주세요.")
    return image


def preprocess_image(image: np.ndarray) -> np.ndarray:
    if image.size == 0:
        raise ValueError("이미지가 비어 있습니다.")
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError("이미지는 8비트 BGR 컬러 형식이어야 합니다.")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    return cv2.GaussianBlur(enhanced, (9, 9), 2.0)


def detect_circle_candidates(image: np.ndarray) -> list[CircleCandidate]:
    gray = preprocess_image(image)
    short_side = min(image.shape[:2])
    min_radius = max(1, round(short_side * 65 / 900))
    max_radius = max(min_radius + 1, round(short_side * 135 / 900))
    min_distance = max(1, round(short_side * 110 / 900))

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_distance,
        param1=100,
        param2=30,
        minRadius=min_radius,
        maxRadius=max_radius,
    )
    if circles is None:
        return []

    return [
        CircleCandidate(center_x=int(round(x)), center_y=int(round(y)), radius=int(round(radius)))
        for x, y, radius in circles[0]
    ]


def draw_circle_candidates(
    image: np.ndarray, candidates: list[CircleCandidate]
) -> np.ndarray:
    annotated = image.copy()
    for candidate in candidates:
        center = (candidate.center_x, candidate.center_y)
        cv2.circle(annotated, center, candidate.radius, (0, 255, 0), 2)
        cv2.circle(annotated, center, 3, (0, 0, 255), -1)
    return annotated
