"""
The segmenters are imported from their modules, so that ``SegmentationTask`` can be used without ``torch``.
"""

from .task import SegmentationTask

__all__ = ["SegmentationTask"]
