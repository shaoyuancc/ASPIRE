"""Segmentation with exact masks, for runs whose settings show policies the true state.

It takes the place of SAM3 and returns the same types. ``run.py`` chooses it only
when the server lists ``state`` among the observations; the server refuses the
request otherwise.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from cap_harness.contracts import CameraObservation, Segmentation, SegmentationSet
from cap_harness.errors import ApiError, ErrorCode

PROVIDER = "exact"


class ExactSegmentationProvider:
    """Ask the station which pixels show the objects with the given words."""

    def __init__(self, episode: Any) -> None:
        self._episode = episode

    def segment_text(self, observation: CameraObservation, query: str) -> SegmentationSet:
        if not isinstance(observation, CameraObservation):
            return self._failure(ErrorCode.INVALID_REQUEST, "observation must be CameraObservation")
        if not isinstance(query, str) or not query.strip():
            return self._failure(ErrorCode.INVALID_REQUEST, "query must be a non-empty string")
        return self._segment(observation, query.strip(), point=None)

    def segment_points(
        self,
        observation: CameraObservation,
        points_px: np.ndarray,
        *,
        point_labels: np.ndarray | None = None,
    ) -> SegmentationSet:
        """One positive point, as the SAM3 service supports."""
        if not isinstance(observation, CameraObservation):
            return self._failure(ErrorCode.INVALID_REQUEST, "observation must be CameraObservation")
        try:
            points = np.asarray(points_px, dtype=np.float64)
        except (TypeError, ValueError):
            points = np.empty(0)
        labels = np.ones(1) if point_labels is None else np.asarray(point_labels)
        if points.shape != (1, 2) or not bool(np.all(np.isfinite(points))):
            return self._failure(
                ErrorCode.UNSUPPORTED, "exactly one finite point prompt is supported"
            )
        if labels.shape != (1,) or labels[0] not in (1, True):
            return self._failure(ErrorCode.UNSUPPORTED, "only one positive point is supported")
        column, row = (int(np.floor(value + 0.5)) for value in points[0])
        height, width = observation.rgb.shape[:2]
        if not (0 <= column < width and 0 <= row < height):
            return self._failure(ErrorCode.INVALID_REQUEST, "point prompt is outside the image")
        return self._segment(observation, None, point=(row, column))

    def _segment(
        self,
        observation: CameraObservation,
        query: str | None,
        *,
        point: tuple[int, int] | None,
    ) -> SegmentationSet:
        camera = observation.frame.removeprefix("camera/")
        try:
            # A point has no words, so ask for everything and keep what lies under it.
            words = query if point is None else list(self._episode.about["objects"])
            found = self._episode.segment(camera, words)
            segmentations = [
                Segmentation(
                    mask=mask,
                    label=str(item.get("name") or item.get("words") or query),
                    score=1.0,
                    camera_name=observation.frame,
                    frame=observation.frame,
                    box_xyxy=np.asarray(item["box"], dtype=np.float64),
                )
                for item in found
                if (mask := np.asarray(item["mask"], dtype=bool)).any()
                and (point is None or mask[point])
            ]
        # A server or connection failure is a typed perception failure.
        except Exception as exc:
            return self._failure(
                ErrorCode.PERCEPTION_FAILED,
                f"the station could not segment the image: {exc}",
                details={"provider": PROVIDER, "exception_type": type(exc).__name__},
            )
        prompt = {"query": query} if point is None else {"point_px": (point[1], point[0])}
        if not segmentations:
            return self._failure(
                ErrorCode.NO_SEGMENTATION,
                f"no object matches {prompt}",
                details={"provider": PROVIDER, **prompt},
            )
        # Every mask is certain, so the order is by visible size.
        segmentations.sort(key=lambda item: int(np.count_nonzero(item.mask)), reverse=True)
        return SegmentationSet(
            ok=True,
            segmentations=segmentations,
            diagnostics={"provider": PROVIDER, **prompt},
        )

    @staticmethod
    def _failure(
        code: ErrorCode,
        message: str,
        *,
        details: Mapping[str, object] | None = None,
    ) -> SegmentationSet:
        return SegmentationSet(
            ok=False,
            error=ApiError(code=code, message=message, details=details or {}),
        )


__all__ = ["PROVIDER", "ExactSegmentationProvider"]
