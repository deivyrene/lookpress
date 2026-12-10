"""Built-in prompt templates for print designs. `{subject}` receives the user's prompt."""

from lookpress.core.domain import PromptTemplate

PRINT_PROMPT_TEMPLATES: tuple[PromptTemplate, ...] = (
    PromptTemplate(
        id="illustration",
        name="Ilustración",
        template="bold vector illustration of {subject}, clean linework, flat colors",
    ),
    PromptTemplate(
        id="vintage_badge",
        name="Insignia vintage",
        template="vintage badge emblem featuring {subject}, retro distressed style, circular composition",
    ),
    PromptTemplate(
        id="typography",
        name="Tipografía",
        template="typographic t-shirt design with the text {subject}, bold expressive lettering",
    ),
    PromptTemplate(
        id="cute_sticker",
        name="Sticker kawaii",
        template="cute kawaii sticker style character of {subject}, thick outline, pastel colors",
    ),
)
