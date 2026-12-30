"""A robot station reached through its own server (not part of the published harness)."""

from cap_harness.station.adapter import StationAdapter
from cap_harness.station.registry import (
    StationRegistryError,
    StationTaskMetadata,
    StationTaskRegistry,
)
from cap_harness.station.segmentation import ExactSegmentationProvider

__all__ = [
    "ExactSegmentationProvider",
    "StationAdapter",
    "StationRegistryError",
    "StationTaskMetadata",
    "StationTaskRegistry",
]
