"""Composition root: builds adapters from `Settings` and injects them into the use cases.

Driving adapters (Gradio today, a web API later) get an `AppContainer` and call its use cases;
they never construct infrastructure themselves. The marketing CLI, which only needs the fal
editor and the budget ledger, gets a smaller `MarketingContainer` from `build_marketing`.
"""

from collections.abc import Mapping
from dataclasses import dataclass

import httpx

from lookpress.config import Settings
from lookpress.core.application.edit_from_photo import EditFromPhoto
from lookpress.core.application.generate_variants import GenerateVariants, ModelSelection
from lookpress.core.application.history import BrowseHistory
from lookpress.core.application.marketing_shot import MarketingShot
from lookpress.core.domain import BrandKit, OutputProfile, ProfileRegistry, PromptTemplate
from lookpress.core.ports import (
    BackgroundRemover,
    ImageEditor,
    ImageGenerator,
    ReferenceImageEditor,
    Upscaler,
)
from lookpress.infrastructure.brand_kit_loader import DEFAULT_BRAND_KIT_PATH
from lookpress.infrastructure.brand_kit_store import BrandKitStore
from lookpress.infrastructure.persistence.sqlite_repo import (
    SqliteCostLedger,
    SqliteGenerationRepository,
)
from lookpress.infrastructure.profile_loader import load_profile_registry
from lookpress.infrastructure.providers import fal, openrouter, stability, xai
from lookpress.infrastructure.providers.factory import build_image_editors, build_image_generators
from lookpress.infrastructure.storage.local_fs import LocalFsStorage
from lookpress.printing.print_job import PreparePrintJob
from lookpress.printing.prompt_templates import PRINT_PROMPT_TEMPLATES
from lookpress.web_media.fidelity import print_similarity
from lookpress.web_media.web_set import BuildWebSet

# Generation models offered in the UI, per provider (static: no network call at startup).
MODEL_CATALOG: dict[str, tuple[str, ...]] = {
    openrouter.PROVIDER: tuple(openrouter.STATIC_MODELS),
    stability.PROVIDER: tuple(stability.GENERATION_MODELS),
    xai.PROVIDER: xai.MODELS,
    fal.PROVIDER: fal.MODELS,
}
DEFAULT_MODEL = ModelSelection(openrouter.PROVIDER, "google/gemini-nano-banana-2.1")


@dataclass(frozen=True)
class ModelOption:
    selection: ModelSelection
    price_per_image_usd: float | None


@dataclass(frozen=True)
class AppContainer:
    settings: Settings
    generators: Mapping[str, ImageGenerator]
    image_editors: Mapping[str, ImageEditor]
    background_remover: BackgroundRemover | None
    upscaler: Upscaler | None
    profiles: ProfileRegistry
    brand_kits: BrandKitStore
    templates: Mapping[str, PromptTemplate]
    storage: LocalFsStorage
    repository: SqliteGenerationRepository
    ledger: SqliteCostLedger
    generate_variants: GenerateVariants
    prepare_print: PreparePrintJob
    history: BrowseHistory
    edit_from_photo: EditFromPhoto
    build_web_set: BuildWebSet

    @property
    def brand_kit(self) -> BrandKit:
        """The active brand kit (the user copy once it has been edited in the UI)."""
        return self.brand_kits.current

    def model_options(self) -> list[ModelOption]:
        return [
            ModelOption(ModelSelection(provider, model_id), generator.estimate_cost(model_id, 1))
            for provider, generator in sorted(self.generators.items())
            for model_id in MODEL_CATALOG.get(provider, ())
        ]

    def missing_providers(self) -> list[str]:
        return sorted(set(MODEL_CATALOG) - set(self.generators))

    def print_profiles(self) -> list[OutputProfile]:
        return self.profiles.by_module("printing")

    def web_profiles(self) -> list[OutputProfile]:
        return self.profiles.by_module("web_media")

    async def aclose(self) -> None:
        """Close the providers' HTTP clients (call on app shutdown)."""
        seen: set[int] = set()
        candidates = [
            *self.generators.values(),
            *self.image_editors.values(),
            self.background_remover,
            self.upscaler,
        ]
        for adapter in candidates:
            if adapter is None or id(adapter) in seen:
                continue
            seen.add(id(adapter))
            close = getattr(adapter, "aclose", None)
            if close is not None:
                await close()


def build_container(
    settings: Settings,
    *,
    generators: Mapping[str, ImageGenerator] | None = None,
    editors: Mapping[str, ImageEditor] | None = None,
    http_client: httpx.AsyncClient | None = None,
) -> AppContainer:
    """Wire everything from settings. Providers without a key are simply absent."""
    if generators is None:
        generators = build_image_generators(settings, client=http_client)
    if editors is None:
        editors = build_image_editors(settings, client=http_client)
    fal_post = (
        fal.FalPostProcessor.from_settings(settings, client=http_client)
        if settings.fal_key is not None
        else None
    )
    stability_adapter = generators.get(stability.PROVIDER)
    stability_bg = stability_adapter if isinstance(stability_adapter, BackgroundRemover) else None
    stability_up = stability_adapter if isinstance(stability_adapter, Upscaler) else None
    background_remover: BackgroundRemover | None = fal_post or stability_bg
    upscaler: Upscaler | None = fal_post or stability_up

    profiles = load_profile_registry()
    storage = LocalFsStorage(settings.data_dir)
    repository = SqliteGenerationRepository.from_settings(settings, storage)
    ledger = SqliteCostLedger.from_settings(settings)
    brand_kits = build_brand_kit_store(settings)
    brand_kit = brand_kits.current
    edit_from_photo = EditFromPhoto(editors, fidelity=print_similarity, ledger=ledger, repository=repository)
    return AppContainer(
        settings=settings,
        generators=generators,
        image_editors=editors,
        background_remover=background_remover,
        upscaler=upscaler,
        profiles=profiles,
        brand_kits=brand_kits,
        templates={t.id: t for t in PRINT_PROMPT_TEMPLATES},
        storage=storage,
        repository=repository,
        ledger=ledger,
        generate_variants=GenerateVariants(generators, ledger=ledger, repository=repository),
        prepare_print=PreparePrintJob(
            profiles, storage, background_remover=background_remover, upscaler=upscaler, ledger=ledger
        ),
        history=BrowseHistory(repository, ledger),
        edit_from_photo=edit_from_photo,
        build_web_set=BuildWebSet(
            profiles,
            storage,
            brand_kit=brand_kit,
            background_remover=background_remover,
            edit_from_photo=edit_from_photo,
            editors=editors,
            ledger=ledger,
            repository=repository,
            max_concurrent_edits=settings.max_concurrent_ai_edits,
        ),
    )


def build_brand_kit_store(settings: Settings) -> BrandKitStore:
    """The editable brand kit: the user copy under the data dir, else the bundled (or configured) kit."""
    return BrandKitStore(settings.data_dir, default_path=settings.brand_kit_path or DEFAULT_BRAND_KIT_PATH)


@dataclass(frozen=True)
class MarketingContainer:
    """What the marketing CLI needs: the shot use case and the editor behind it (to close it)."""

    shot: MarketingShot
    editor: ReferenceImageEditor

    async def aclose(self) -> None:
        close = getattr(self.editor, "aclose", None)
        if close is not None:
            await close()


def build_marketing(settings: Settings, *, editor: ReferenceImageEditor | None = None) -> MarketingContainer:
    """Marketing presets run on Nano Banana Pro edit (fal); raises `ValueError` without FAL_KEY."""
    editor = editor or fal.FalImageEditor.from_settings(settings)
    return MarketingContainer(
        shot=MarketingShot(editor, ledger=SqliteCostLedger.from_settings(settings)), editor=editor
    )
