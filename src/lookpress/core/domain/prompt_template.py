"""Prompt templates with named placeholders, combined with profile rules and brand kit."""

from collections.abc import Mapping
from string import Formatter

from pydantic import BaseModel, ConfigDict, Field

from lookpress.core.domain.brand_kit import BrandKit
from lookpress.core.domain.output_profile import OutputProfile


class PromptTemplate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    template: str
    defaults: dict[str, str] = Field(default_factory=dict)

    @property
    def placeholders(self) -> set[str]:
        return {field for _, field, _, _ in Formatter().parse(self.template) if field}

    def render(
        self,
        values: Mapping[str, str],
        profile: OutputProfile | None = None,
        brand_kit: BrandKit | None = None,
    ) -> str:
        """Final prompt: filled template, then brand kit, then profile rules, then profile suffix."""
        merged = {**self.defaults, **values}
        missing = sorted(self.placeholders - merged.keys())
        if missing:
            raise ValueError(f"missing placeholder values: {', '.join(missing)}")

        parts = [self.template.format(**merged).strip()]
        if brand_kit and (fragment := brand_kit.prompt_fragment()):
            parts.append(fragment)
        if profile:
            parts.extend(profile.prompt_rules)
            if profile.prompt_suffix:
                parts.append(profile.prompt_suffix)
        return ", ".join(parts)
