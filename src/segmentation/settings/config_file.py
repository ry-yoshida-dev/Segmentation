from dataclasses import dataclass, field, replace

from dictconfig_handler import DictConfigHandler
from license_kit import UsePolicy
from model_downloader import ModelDownloader
from omegaconf import DictConfig, OmegaConf

from ..visualization import VisualizerConfig
from .model import SegmentationModelSettings


@dataclass(frozen=True, kw_only=True)
class SegmentationConfig:
    """
    Everything a configuration file states about segmentation: the model, the downloader of its weights with its Hub
    access and intended use, and the drawing of results, each in its own section.

    Every section maps one-to-one onto the fields of its dataclass (enums by value, nested dataclasses as nested
    sections), as in the presets, so a Hydra config chooses a preset in its defaults list and overrides any field
    from the command line, e.g. ``model_downloader.hub_settings.is_offline=true``. ``from_config`` builds each section
    with ``DictConfigHandler``; only ``model`` is required. ``SegmentationModelLoader.load(config.model,
    config.model_downloader)`` loads the model and ``config.visualizer.build()`` gives the visualizer.

    Attributes
    ----------
    model : SegmentationModelSettings
        Backend, weights, task, class set, post-processing and runtime: the ``model`` section of a preset.
    model_downloader : ModelDownloader
        Downloader of the weights: its ``hub_settings`` (token source, endpoint, cache directory and offline mode,
        never a token) and the use policy checked against the licensing of the weights before anything is downloaded.
    visualizer : VisualizerConfig
        Style and drawing backend of a ``SegmentationVisualizer``.
    """

    model: SegmentationModelSettings
    model_downloader: ModelDownloader = field(default_factory=ModelDownloader)
    visualizer: VisualizerConfig = field(default_factory=VisualizerConfig)

    @classmethod
    def from_config(
        cls,
        cfg: DictConfig,
        *,
        model_key: str = "model",
        model_downloader_key: str = "model_downloader",
        use_policy_key: str = "use_policy",
        visualizer_key: str = "visualizer",
    ) -> "SegmentationConfig":
        """
        Build the configuration from the sections of a config, e.g. the one Hydra composed.

        Parameters
        ----------
        cfg : DictConfig
            Config holding the sections, such as the ``cfg`` of a ``@hydra.main`` function.
        model_key : str
            Dot-separated key of the ``SegmentationModelSettings`` section, which must be present.
        model_downloader_key : str
            Key of the ``ModelDownloader`` section, holding ``hub_settings``; absent or ``null`` takes the defaults.
        use_policy_key : str
            Key of the ``license_kit.UsePolicy`` section, the downloader's use policy; absent or ``null`` checks no
            use.
        visualizer_key : str
            Key of the ``VisualizerConfig`` section; absent or ``null`` takes the defaults.

        Returns
        -------
        SegmentationConfig
            The configuration.

        Raises
        ------
        KeyError
            If the model section is missing.
        TypeError
            If a section is not a mapping, or a field has a value of another type.
        ValueError
            If a section has an unknown or missing field, or an invalid value.
        """
        handler: DictConfigHandler = DictConfigHandler(cfg=cfg)
        model_downloader: ModelDownloader = handler.build_dataclass(
            ModelDownloader, key=model_downloader_key, is_empty_allowed=True
        )
        if OmegaConf.select(cfg, use_policy_key) is not None:
            # A dataclass builder does not build an optional nested section, so the policy has a section of its own.
            model_downloader = replace(
                model_downloader, use_policy=handler.build_dataclass(UsePolicy, key=use_policy_key)
            )
        return cls(
            model=handler.build_dataclass(SegmentationModelSettings, key=model_key),
            model_downloader=model_downloader,
            visualizer=handler.build_dataclass(VisualizerConfig, key=visualizer_key, is_empty_allowed=True),
        )
