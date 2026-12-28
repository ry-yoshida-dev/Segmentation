import json
import os
from collections.abc import Collection
from pathlib import Path

import numpy as np
from array_type import Int32Array
from PIL import Image

from ..classes import DatasetClassSet
from ..results import InstanceResult, PanopticResult, SemanticResult
from ..tasks import SegmentationTask
from .run_length_encoder import RunLengthEncoder


class ResultFileWriter:
    """
    Writes the result of one image as ``<stem>.json``, with ``<stem>.png`` for results that are a map.

    The JSON file states the image, its size, the task and the dataset of the classes (``null`` for a model trained on
    its own), and lists the classes, instances or segments, each with its class name, class index and category id of the
    dataset. Masks of instances, which may overlap, are in it as COCO run-length encodings. The pixels of the PNG file
    hold the ``id`` of a listed class or segment, and 0 where there is none; it has 8 bits, or 16 when ids exceed 255.
    """

    @classmethod
    def check_directory(cls, directory: Path, image_paths: Collection[str], task: SegmentationTask) -> None:
        """
        Reject a directory that cannot be written to, or where a written file would replace an image.

        Parameters
        ----------
        directory : Path
            Directory ``write`` will get; may be missing.
        image_paths : Collection[str]
            Paths of the images to segment.
        task : SegmentationTask
            Task of the results.

        Raises
        ------
        OSError
            If the directory exists but is no directory or not writable.
        ValueError
            If a file to write is one of the images.
        """
        if not directory.exists():
            return
        if not directory.is_dir():
            raise NotADirectoryError(f"the output directory {directory} is not a directory.")
        if not os.access(directory, os.W_OK | os.X_OK):
            raise PermissionError(f"the output directory {directory} is not writable.")
        # Comparing the files, not their names, covers links and file systems that ignore case.
        statuses: list[os.stat_result] = [Path(image_path).stat() for image_path in image_paths]
        images: set[tuple[int, int]] = {(status.st_dev, status.st_ino) for status in statuses}
        suffixes: tuple[str, ...] = (".json",) if task is SegmentationTask.INSTANCE else (".json", ".png")
        for path in (cls._path(directory, image_path, suffix) for image_path in image_paths for suffix in suffixes):
            if path.exists() and (path.stat().st_dev, path.stat().st_ino) in images:
                raise ValueError(f"{path} would replace the image; choose another output directory.")

    @classmethod
    def write(
        cls,
        directory: Path,
        image_path: str,
        result: SemanticResult | InstanceResult | PanopticResult,
        dataset: DatasetClassSet | None,
    ) -> None:
        """
        Write the files of a result.

        Parameters
        ----------
        directory : Path
            Existing directory to write to.
        image_path : str
            Path of the image, whose stem names the files.
        result : SemanticResult | InstanceResult | PanopticResult
            Result of the image.
        dataset : DatasetClassSet | None
            Dataset of the classes; None for a model of its own classes.
        """
        task: SegmentationTask
        entries: list[dict[str, object]]
        match result:
            case SemanticResult():
                task, entries = SegmentationTask.SEMANTIC, cls._classes(result)
                cls._write_map(cls._path(directory, image_path, ".png"), result.class_map)
            case InstanceResult():
                task, entries = SegmentationTask.INSTANCE, cls._instances(result)
            case PanopticResult():
                task, entries = SegmentationTask.PANOPTIC, cls._segments(result)
                cls._write_map(cls._path(directory, image_path, ".png"), result.segment_map)
        document: dict[str, object] = {
            "image": image_path,
            "width": result.image_size.width,
            "height": result.image_size.height,
            "task": task.value,
            "class_set": None if dataset is None else dataset.value,
            cls._entry_name(task): entries,
        }
        cls._path(directory, image_path, ".json").write_text(
            json.dumps(document, ensure_ascii=False) + "\n", encoding="utf-8"
        )

    @staticmethod
    def _path(directory: Path, image_path: str, suffix: str) -> Path:
        return directory / f"{Path(image_path).stem}{suffix}"

    @staticmethod
    def _entry_name(task: SegmentationTask) -> str:
        match task:
            case SegmentationTask.SEMANTIC:
                return "classes"
            case SegmentationTask.INSTANCE:
                return "instances"
            case SegmentationTask.PANOPTIC:
                return "segments"

    @staticmethod
    def _classes(result: SemanticResult) -> list[dict[str, object]]:
        labels: tuple[str, ...] = result.class_set.labels()
        category_ids: list[int] = result.class_set.category_ids().tolist()
        return [
            {
                "id": index + 1,
                "class_name": labels[index],
                "class_index": index,
                "category_id": category_ids[index],
                "area": area,
            }
            for index, area in enumerate(result.pixel_counts().tolist())
            if area > 0
        ]

    @staticmethod
    def _instances(result: InstanceResult) -> list[dict[str, object]]:
        return [
            {
                "class_name": name,
                "class_index": class_index,
                "category_id": category_id,
                "confidence": confidence,
                "box_xyxy": box,
                "area": area,
                "mask": RunLengthEncoder.encode(mask),
            }
            for name, class_index, category_id, confidence, box, area, mask in zip(
                result.class_names,
                result.class_indices.tolist(),
                result.category_ids.tolist(),
                result.confidences.tolist(),
                result.xyxy.tolist(),
                result.pixel_counts().tolist(),
                result.masks,
                strict=True,
            )
        ]

    @staticmethod
    def _segments(result: PanopticResult) -> list[dict[str, object]]:
        return [
            {
                "id": index + 1,
                "class_name": name,
                "class_index": class_index,
                "category_id": category_id,
                "is_thing": is_thing,
                "confidence": confidence,
                "area": area,
            }
            for index, (name, class_index, category_id, is_thing, confidence, area) in enumerate(
                zip(
                    result.class_names,
                    result.class_indices.tolist(),
                    result.category_ids.tolist(),
                    result.is_thing.tolist(),
                    result.confidences.tolist(),
                    result.pixel_counts().tolist(),
                    strict=True,
                )
            )
        ]

    @staticmethod
    def _write_map(path: Path, index_map: Int32Array) -> None:
        ids: Int32Array = index_map + 1
        is_byte: bool = int(ids.max()) <= np.iinfo(np.uint8).max
        Image.fromarray(ids.astype(np.uint8 if is_byte else np.uint16)).save(path)
