"""Marketing presets: fixed prompt recipes that restyle real product photos into campaign images.

Each preset is a reusable instruction for a multi-image editor (Nano Banana Pro on fal): image 1
is the main garment photo, any further images are more garments or references. Only a few named
parameters change between runs (who wears it, where, how it is framed); the rest of the recipe
(light, lens, mood and the fidelity clauses) is fixed, so a set of images keeps one look.

The recipe structure (a fixed photographic template with `{slots}`, the product-preserving
sentence and the "casual phone snapshot" wording of the UGC preset) is adapted from the
template apps of Freefield (https://github.com/neuregex/freefield, MIT License,
Copyright (c) neuregex), mainly `apps/ugc-shot`, `apps/product-shot`, `apps/fashion-factory`
and the direct-flash set of `apps/photodump`.

Small text in a print is still retyped badly by the model: run `print_composite` on the result
to put the real artwork back. When the model's version of the print differs a lot from the real
one, first edit the result with `BLANK_GARMENTS_INSTRUCTION` so the real print lands on plain fabric.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from string import Formatter

from lookpress.core.application.edit_from_photo import NO_INVENTED_BRANDING_CLAUSE
from lookpress.core.domain import BrandKit

MAX_INPUT_IMAGES = 6

GARMENT_FIDELITY_CLAUSE = (
    "Every t-shirt is exactly the garment from its input photo: same color, same cut, same printed "
    "design in the same place and at the same size on the chest or back. Reproduce each print "
    "faithfully and keep it fully visible, flat-on and legible; hands, arms, hair, bags and props "
    "never cover it. Never change a t-shirt's color and never add a print to a plain area."
)

ONE_TAKE_CLAUSE = (
    "One single continuous photograph taken in one moment: every person appears exactly once, "
    "each person has a different face and build, no duplicated or mirrored people, no collage, "
    "no split frames and no visible seams. Natural anatomy: two hands with five fingers each."
)

NO_THIRD_PARTY_CLAUSE = (
    "No third-party characters, mascots, brand names, logos or trademarks anywhere in the scene. "
    "Walls stay plain: no framed pictures, posters, murals or signs, so nothing echoes the print."
)


# Edit that strips the model's (misdrawn) prints so `print_composite` can place the real artwork
# on plain fabric instead of painting over the model's version.
BLANK_GARMENTS_INSTRUCTION = (
    "Edit this photo: remove every printed design, letter and graphic from the t-shirts, so each "
    "t-shirt is plain fabric of its same color with its natural folds, shading and texture. Change "
    "nothing else: same people, faces, hair, poses, hands, props, background, light, framing and colors."
)

# For `edit`: the model gets a square crop and only the region is pasted back, but it still redraws
# the whole crop, so it is told what to keep. {region} is left, top, right, bottom in crop pixels.
REGION_EDIT_INSTRUCTION = (
    "Edit this photo only inside the box from x,y {region[0]},{region[1]} to {region[2]},{region[3]} "
    "pixels: {instruction}. Everything else stays exactly as it is: same people, skin, hands, arms, "
    "clothes, props, background, light, framing and colors. Photorealistic, matching the photo's light "
    "and grain. Do not add any text, letters, logos or brand marks."
)


@dataclass(frozen=True)
class PresetParam:
    name: str
    help: str
    default: str


@dataclass(frozen=True)
class MarketingPreset:
    id: str
    name: str
    summary: str
    template: str  # `{param}` slots; image 1 is the main garment photo
    params: tuple[PresetParam, ...]
    aspect_ratio: str  # default output ratio (Nano Banana Pro ratios)
    max_images: int = MAX_INPUT_IMAGES

    def instruction(
        self,
        values: Mapping[str, str],
        *,
        image_count: int,
        brand_kit: BrandKit | None = None,
    ) -> str:
        """The full edit instruction for `image_count` input photos."""
        if image_count < 1:
            raise ValueError("a preset needs at least one input photo")
        if image_count > self.max_images:
            raise ValueError(f"{self.id} takes at most {self.max_images} input photos")
        known = {p.name for p in self.params}
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError(f"unknown parameter(s) for {self.id}: {', '.join(unknown)}")
        merged = {p.name: p.default for p in self.params} | {k: v.strip() for k, v in values.items()}
        slots = {field for _, field, _, _ in Formatter().parse(self.template) if field}
        parts = [self.template.format(**{k: merged[k] for k in slots})]
        if image_count > 1:
            parts.append(
                f"Image 1 is the main garment; images 2 to {image_count} are more t-shirts from the "
                "same collection: use each one as described (worn by another person or shown in the "
                "scene), exactly as photographed, one t-shirt per person."
            )
        if brand_kit and brand_kit.colors:
            parts.append(
                "Set, props and the rest of the outfit stay in a muted palette of "
                f"{', '.join(brand_kit.colors)}; the t-shirts keep their own colors. These color "
                "codes are art direction only: never write them, and no color swatches or cards."
            )
        parts += [
            GARMENT_FIDELITY_CLAUSE,
            ONE_TAKE_CLAUSE,
            NO_INVENTED_BRANDING_CLAUSE,
            NO_THIRD_PARTY_CLAUSE,
        ]
        return " ".join(parts)


_SUBJECT = PresetParam(
    "subject",
    "Who wears the t-shirt(s); name the count when there are several people.",
    "one adult model with a relaxed, natural expression",
)

MARKETING_PRESETS: dict[str, MarketingPreset] = {
    preset.id: preset
    for preset in (
        MarketingPreset(
            id="editorial_warm",
            name="Editorial cálido",
            summary="Lookbook warm-light photo in a café or home setting, film look.",
            template=(
                "A warm editorial fashion photograph for a lookbook: {subject} wearing the t-shirt "
                "from image 1, {scene}. Warm natural window light with soft shadows, shot on a 50mm "
                "lens on fine-grain film, shallow depth of field, honest skin texture, {framing}."
            ),
            params=(
                _SUBJECT,
                PresetParam(
                    "scene",
                    "Where the photo happens.",
                    "in a sunlit specialty coffee bar with a light wood counter and plain ceramic cups",
                ),
                PresetParam("framing", "Crop and pose.", "waist-up framing with the whole print in view"),
            ),
            aspect_ratio="16:9",
        ),
        MarketingPreset(
            id="catalog_studio",
            name="Catálogo de estudio",
            summary="Clean full-body or half-body e-commerce shot on a seamless paper backdrop.",
            template=(
                "A clean catalog studio photograph: {subject} wearing the t-shirt from image 1, "
                "{pose}, on a seamless {backdrop} paper sweep with a soft contact shadow. Soft, even "
                "studio light from a large softbox, true-to-life garment color, sharp focus on the print."
            ),
            params=(
                _SUBJECT,
                PresetParam(
                    "pose", "Pose and crop.", "standing facing the camera, relaxed, three-quarter length"
                ),
                PresetParam("backdrop", "Backdrop color.", "warm off-white"),
            ),
            aspect_ratio="4:5",
        ),
        MarketingPreset(
            id="ugc_phone",
            name="UGC de celular",
            summary="Casual phone snapshot, like a customer's social media post.",
            template=(
                "A casual phone photo, like a social media post: {subject} wearing the t-shirt from "
                "image 1, {where}, {action}. Slightly tilted framing, natural available light, everyday "
                "unpolished feel, phone-camera sharpness and a touch of noise."
            ),
            params=(
                _SUBJECT,
                PresetParam("where", "Everyday place.", "at home in a bright kitchen in the morning"),
                PresetParam(
                    "action",
                    "What the person is doing; keep hands away from the print.",
                    "holding a plain coffee mug low at their side",
                ),
            ),
            aspect_ratio="4:5",
        ),
        MarketingPreset(
            id="flash_editorial",
            name="Editorial con flash",
            summary="Direct on-camera flash, hard shadow, high-contrast fashion attitude.",
            template=(
                "A direct-flash editorial fashion photograph: {subject} wearing the t-shirt from "
                "image 1, {scene}, {pose}. Hard on-camera flash, a crisp hard shadow on the wall "
                "behind, high contrast, slightly glossy highlights, confident magazine attitude."
            ),
            params=(
                _SUBJECT,
                PresetParam("scene", "Backdrop.", "against a plain warm beige wall"),
                PresetParam("pose", "Pose and crop.", "half body, looking straight into the lens"),
            ),
            aspect_ratio="4:5",
        ),
    )
}


def get_preset(preset_id: str) -> MarketingPreset:
    try:
        return MARKETING_PRESETS[preset_id]
    except KeyError:
        raise KeyError(
            f"unknown preset {preset_id!r}; choose one of {', '.join(MARKETING_PRESETS)}"
        ) from None
