import subprocess
import sys

HEAVY_MODULES: tuple[str, ...] = (
    "torch",
    "torchvision",
    "transformers",
    "huggingface_hub",
    "cv2",
    "inference_engine",
    "image_container",
    "image_drawing",
    "segmentation.backends.mask_classification.model",
    "segmentation.settings.model",
)


def run(script: str) -> str:
    completed: subprocess.CompletedProcess[str] = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )
    return completed.stdout.strip()


def test_package_import_loads_no_model_library() -> None:
    script: str = (
        "import sys\n"
        + "import segmentation\n"
        + "segmentation.DatasetClassSet.COCO_PANOPTIC.class_type.labels()\n"
        + f"print(','.join(name for name in {HEAVY_MODULES!r} if name in sys.modules))\n"
    )
    assert run(script) == ""


def test_a_model_loads_the_code_of_its_family_only() -> None:
    script: str = (
        "import sys\n"
        + "import segmentation.backends.mask_classification.model\n"
        + "from segmentation.backends.mask_classification import MaskClassificationFamily\n"
        + "MaskClassificationFamily.EOMT.model_class\n"
        + "print([name for name in ('eomt', 'mask2former', 'rf_detr', 'segformer')\n"
        + "       if f'transformers.models.{name}.modeling_{name}' in sys.modules])\n"
    )
    assert run(script) == "['eomt']"


def test_every_exported_name_resolves() -> None:
    script: str = (
        "import segmentation\n"
        + "print(all(getattr(segmentation, name) is not None for name in segmentation.__all__))\n"
    )
    assert run(script) == "True"
