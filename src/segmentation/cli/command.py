import argparse
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, TextIO

from hugging_face_account import HubSettings
from image_container import (
    HighBitDepth,
    ImageExtension,
    ImageFormat,
    ImageInput,
    ImageIterator,
    SkippedImageFile,
)
from image_tools import ImageSize
from inference_engine import Device, Precision, RuntimeKind, RuntimeSettings
from model_downloader import ModelDownloader, WeightsSettings
from omegaconf import OmegaConf

from ..backends import SegmentationBackend
from ..backends.loader import SegmentationModelLoader
from ..backends.model import SegmentationModel
from ..classes import DatasetClassSet
from ..results import InstanceResult, PanopticResult, SemanticResult
from ..settings.model import SegmentationModelSettings
from ..settings.post_processing import PostProcessing
from ..settings.presets import SEGMENTATION_PRESETS
from ..tasks import SegmentationTask
from ..tasks.segmenters import InstanceSegmenter, PanopticSegmenter, SemanticSegmenter
from .result_file_writer import ResultFileWriter


class SegmentCommand:
    """
    Command line segmenting image files and directories.

    Settings come from a packaged preset (``--preset mask_classification/eomt/coco_panoptic_small_640``), a YAML file in
    the preset format (``--config``) or weights with their backend and task (``--weights``, ``--backend
    mask_classification``, ``--parameters family=eomt``, ``--trained-task panoptic`` and optionally ``--revision``,
    ``--dataset-class-set`` and ``--runtime``); the other options override them. ``--task`` chooses the results;
    omitted, it is the task the model was trained for. ``ResultFileWriter`` describes the files each image gets in the
    output directory.

    Weights are fetched with the token of ``HF_TOKEN`` or the stored login, those of the catalog at their pinned
    revision and verified against their digests; ``--hub-cache-directory`` and ``--offline`` choose the cache and forbid
    requests. Images are read one mini-batch at a time, upright as their EXIF orientation says; files that cannot be
    used are reported on the error stream and skipped. Invalid arguments and weights that cannot be loaded are reported
    before the output directory is made, and so is an output directory where a written file would replace an image.

    Installed as the ``segment-images`` script.
    """

    IMAGE_EXTENSIONS: ClassVar[tuple[ImageExtension, ...]] = (
        ImageExtension.JPG,
        ImageExtension.JPEG,
        ImageExtension.PNG,
        ImageExtension.BMP,
        ImageExtension.WEBP,
        ImageExtension.GIF,
        ImageExtension.TIFF,
    )

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Run the command, printing results to standard output and warnings to standard error.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.
        """
        cls.run(sys.argv[1:] if arguments is None else arguments, sys.stdout, sys.stderr)

    @classmethod
    def run(cls, arguments: Sequence[str], output: TextIO, warnings: TextIO) -> None:
        """
        Parse the arguments, segment every image and write the files of each one.

        Parameters
        ----------
        arguments : Sequence[str]
            Command-line arguments without the program name.
        output : TextIO
            Stream one summary line per image is written to.
        warnings : TextIO
            Stream skipped image files are reported on.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing path, an unknown preset, invalid settings or an output
            directory that cannot be used, or the model cannot be loaded.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(arguments)
        if namespace.list_presets:
            output.write("\n".join(SEGMENTATION_PRESETS.names()) + "\n")
            return
        if not namespace.images or namespace.output_directory is None:
            parser.error("images and --output-directory are required.")
        try:
            image_paths: list[str] = ImageIterator.find_paths(
                namespace.images, is_recursive=namespace.recursive, extensions=cls.IMAGE_EXTENSIONS
            )
            ImageIterator.check_distinct_stems(image_paths)
            settings: SegmentationModelSettings = cls._settings(parser, namespace)
            task: SegmentationTask = settings.task if namespace.task is None else namespace.task
            settings = cls._with_post_processing(settings, task, namespace)
            output_directory: Path = namespace.output_directory
            ResultFileWriter.check_directory(output_directory, image_paths, task)
            hub_cache_directory: Path | None = namespace.hub_cache_directory
            model: SegmentationModel = SegmentationModelLoader.load(
                settings,
                ModelDownloader(
                    hub_settings=HubSettings(
                        cache_directory=None if hub_cache_directory is None else str(hub_cache_directory),
                        is_offline=bool(namespace.offline),
                    )
                ),
            )
            images: ImageIterator = ImageIterator(
                ImageFormat.PIL,
                image_paths,
                high_bit_depth=HighBitDepth.RAISE,
                is_unreadable_skipped=True,
                warnings=warnings,
            )
            results: Iterator[SemanticResult | InstanceResult | PanopticResult] = cls._results(
                model, task, cls._fitting_images(model, images, warnings)
            )
            output_directory.mkdir(parents=True, exist_ok=True)
        except Exception as error:  # Files, downloads, runtimes and devices fail with unrelated types.
            parser.error(cls._message(error))
        for result in results:
            path: str = images.pending_paths.popleft()
            ResultFileWriter.write(output_directory, path, result, settings.dataset_class_set)
            output.write(cls._summary(path, result))
            output.flush()
        if images.skipped:
            warnings.write(f"skipped {len(images.skipped)} of {len(image_paths)} image files.\n")

    @staticmethod
    def _message(error: Exception) -> str:
        # str() of a KeyError is the repr of its message.
        message: str = str(error.args[0] if isinstance(error, KeyError) and error.args else error)
        # Errors of libraries may say little without their type.
        return message if isinstance(error, (KeyError, OSError, ValueError)) else f"{type(error).__name__}: {message}"

    @classmethod
    def _parser(cls) -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="segment-images", description="Segment images with any supported supervised segmentation model."
        )
        parser.add_argument("images", nargs="*", help="image files or directories")
        parser.add_argument("--output-directory", type=Path, help="directory receiving <stem>.json and <stem>.png")
        parser.add_argument("--recursive", action="store_true", help="search sub-directories too")
        parser.add_argument(
            "--task",
            type=SegmentationTask,
            choices=list(SegmentationTask),
            help="results to write; omitted is the task the model was trained for",
        )
        parser.add_argument("--preset", help="packaged preset, e.g. mask_classification/eomt/coco_panoptic_small_640")
        parser.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument(
            "--weights",
            help="catalog weights, a checkpoint directory, an export or a Hub repository; needs --backend and "
            + "--trained-task",
        )
        parser.add_argument("--revision", help="branch, tag or commit of the Hub repository --weights names")
        parser.add_argument(
            "--backend",
            type=SegmentationBackend,
            choices=list(SegmentationBackend),
            help="implementation running --weights",
        )
        parser.add_argument(
            "--parameters", nargs="+", metavar="NAME=VALUE", help="parameters of --backend, e.g. family=eomt"
        )
        parser.add_argument(
            "--trained-task",
            type=SegmentationTask,
            choices=list(SegmentationTask),
            help="task --weights was trained for",
        )
        parser.add_argument(
            "--dataset-class-set",
            type=DatasetClassSet,
            choices=list(DatasetClassSet),
            help="classes of the dataset --weights was trained on; omitted for a model trained on its own classes",
        )
        parser.add_argument(
            "--runtime",
            type=RuntimeKind,
            choices=list(RuntimeKind),
            help="framework running --weights; omitted is pytorch, and exports need the one they were made for",
        )
        parser.add_argument(
            "--confidence-threshold", type=float, help="lowest confidence of an instance or panoptic segment"
        )
        parser.add_argument("--classes", nargs="+", help="class names to find instances of, e.g. person car")
        parser.add_argument("--max-instances", type=int, help="most instances per image")
        parser.add_argument("--batch-size", type=int)
        parser.add_argument("--device", type=Device, choices=list(Device))
        parser.add_argument("--precision", type=Precision, choices=list(Precision))
        parser.add_argument("--hub-cache-directory", type=Path, help="Hugging Face cache; omitted uses HF_HUB_CACHE")
        parser.add_argument("--offline", action="store_true", help="load checkpoints from the Hugging Face cache only")
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser

    @classmethod
    def _settings(cls, parser: argparse.ArgumentParser, namespace: argparse.Namespace) -> SegmentationModelSettings:
        sources: list[object] = [namespace.preset, namespace.config, namespace.weights]
        if sum(source is not None for source in sources) != 1:
            parser.error("exactly one of --preset, --config or --weights is required.")
        weights_options: list[object] = [
            namespace.revision,
            namespace.backend,
            namespace.parameters,
            namespace.trained_task,
            namespace.dataset_class_set,
            namespace.runtime,
        ]
        if namespace.weights is None and any(option is not None for option in weights_options):
            parser.error(
                "--revision, --backend, --parameters, --trained-task, --dataset-class-set and --runtime only apply to "
                + "--weights."
            )
        settings: SegmentationModelSettings
        if namespace.preset is not None:
            settings = SEGMENTATION_PRESETS.load(namespace.preset)
        elif namespace.config is not None:
            settings = SEGMENTATION_PRESETS.load_file(namespace.config)
        else:
            if namespace.backend is None or namespace.trained_task is None:
                parser.error("--weights needs --backend and --trained-task.")
            assignments: list[str] = [] if namespace.parameters is None else namespace.parameters
            settings = SegmentationModelSettings(
                backend=namespace.backend,
                parameters={str(name): value for name, value in OmegaConf.from_dotlist(assignments).items()},
                weights=WeightsSettings(name=str(namespace.weights), revision=namespace.revision),
                task=namespace.trained_task,
                dataset_class_set=namespace.dataset_class_set,
                execution=RuntimeSettings(
                    runtime=RuntimeKind.PYTORCH if namespace.runtime is None else namespace.runtime
                ),
            )
        execution: RuntimeSettings = settings.execution
        return replace(
            settings,
            execution=replace(
                execution,
                batch_size=execution.batch_size if namespace.batch_size is None else namespace.batch_size,
                device=execution.device if namespace.device is None else namespace.device,
                precision=execution.precision if namespace.precision is None else namespace.precision,
            ),
        )

    @staticmethod
    def _with_post_processing(
        settings: SegmentationModelSettings, task: SegmentationTask, namespace: argparse.Namespace
    ) -> SegmentationModelSettings:
        confidence_threshold: float | None = namespace.confidence_threshold
        class_names: list[str] | None = namespace.classes
        max_instances: int | None = namespace.max_instances
        if task is SegmentationTask.SEMANTIC and confidence_threshold is not None:
            raise ValueError("--confidence-threshold does not apply to semantic results.")
        if task is not SegmentationTask.INSTANCE and (class_names is not None or max_instances is not None):
            raise ValueError(f"--classes and --max-instances do not apply to {task} results.")
        options: PostProcessing = settings.post_processing
        if confidence_threshold is not None:
            options = replace(
                options,
                instance=replace(options.instance, confidence_threshold=confidence_threshold),
                panoptic=replace(options.panoptic, confidence_threshold=confidence_threshold),
            )
        if class_names is not None:
            options = replace(options, instance=replace(options.instance, class_names=tuple(class_names)))
        if max_instances is not None:
            options = replace(options, instance=replace(options.instance, max_instances=max_instances))
        return replace(settings, post_processing=options)

    @staticmethod
    def _fitting_images(model: SegmentationModel, images: ImageIterator, warnings: TextIO) -> Iterator[ImageInput]:
        for image in images:
            # One image the model cannot take among thousands is skipped like a broken file, which ``images`` skips.
            try:
                model.check_image_size(ImageSize(width=image.width, height=image.height))
            except ValueError as error:
                path: str = images.pending_paths.pop()
                images.skipped.append(SkippedImageFile(path=path, reason=str(error)))
                warnings.write(f"skipping {path}: {error}\n")
                continue
            yield image

    @staticmethod
    def _results(
        model: SegmentationModel, task: SegmentationTask, images: Iterable[ImageInput]
    ) -> Iterator[SemanticResult | InstanceResult | PanopticResult]:
        match task:
            case SegmentationTask.SEMANTIC:
                return SemanticSegmenter(model).iter_segment_images(images)
            case SegmentationTask.INSTANCE:
                return InstanceSegmenter(model).iter_segment_images(images)
            case SegmentationTask.PANOPTIC:
                return PanopticSegmenter(model).iter_segment_images(images)

    @staticmethod
    def _summary(path: str, result: SemanticResult | InstanceResult | PanopticResult) -> str:
        if isinstance(result, SemanticResult):
            labels: tuple[str, ...] = result.class_set.labels()
            present: list[str] = [labels[index] for index, count in enumerate(result.pixel_counts()) if count > 0]
            return f"{path}: {len(present)} classes{f' ({", ".join(present)})' if present else ''}\n"
        counts: Counter[str] = Counter(result.class_names)
        listed: str = ", ".join(f"{count} {name}" for name, count in counts.most_common())
        noun: str = "instances" if isinstance(result, InstanceResult) else "segments"
        return f"{path}: {len(result)} {noun}{f' ({listed})' if listed else ''}\n"
