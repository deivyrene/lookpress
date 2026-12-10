"""Gradio entry point (driving adapter): Print · Gang Sheet · Web & Social · Brand Kit · Gallery · History.

Only layout and event wiring live here; behaviour is in `ui.handlers` and the use cases the
composition root (`lookpress.app_factory`) injects.
"""

import asyncio
import contextlib

import gradio as gr

from lookpress.app_factory import AppContainer, build_container
from lookpress.config import Settings
from lookpress.ui import handlers


def build_app(settings: Settings, container: AppContainer | None = None) -> gr.Blocks:
    c = container or build_container(settings)
    profiles = handlers.profile_choices(c)
    default_profile = "dtf" if any(v == "dtf" for _, v in profiles) else profiles[0][1]
    web_formats = handlers.web_format_choices(c)
    brand = handlers.brand_kit_form(c)
    fonts = handlers.font_choices()
    placements = handlers.placement_choices()
    roll_profiles = handlers.roll_profile_choices()

    with gr.Blocks(title="Lookpress") as app:
        gr.Markdown("# Lookpress")
        gr.Markdown(handlers.providers_notice(c))

        with gr.Tab("Print"):
            profile = gr.Dropdown(profiles, value=default_profile, label="Print profile")

            with gr.Tabs():
                with gr.Tab("Upload artwork"), gr.Row():
                    upload_art = gr.Image(
                        label="Your artwork (PNG, JPG, or WebP)", type="filepath", sources=["upload"]
                    )
                    with gr.Column():
                        upload_placement = gr.Dropdown(
                            placements, value="full_front", label="Garment placement"
                        )
                        upload_width_cm = gr.Number(
                            value=28.0, minimum=2.0, maximum=60.0, step=0.5, label="Print width (cm)"
                        )
                        upload_dpi_check = gr.Markdown(
                            "Upload a PNG, JPG, or WebP file to check print resolution at 300 DPI."
                        )
                        prepare_upload_btn = gr.Button("Prepare uploaded artwork", variant="primary")

                with gr.Tab("Generate from text"):
                    with gr.Row():
                        with gr.Column(scale=2):
                            prompt = gr.Textbox(
                                label="Prompt", lines=3, placeholder="An astronaut fox brewing espresso…"
                            )
                            template = gr.Dropdown(handlers.template_choices(c), value="", label="Template")
                        with gr.Column(scale=2):
                            models = gr.CheckboxGroup(
                                handlers.model_choices(c),
                                value=handlers.default_model_values(c),
                                label="Models",
                            )
                            variants = gr.Slider(1, 4, value=1, step=1, label="Variants per model")
                    estimate = gr.Markdown()
                    generate_btn = gr.Button("Generate", variant="primary", interactive=bool(c.generators))
                    summary = gr.Markdown()
                    errors = gr.Markdown()
                    results = gr.Gallery(label="Results (select one)", columns=4, height="auto")
                    results_state = gr.State([])
                    selected_result = gr.State(None)
                    prepare_btn = gr.Button("Prepare selected for print")

            with gr.Row():
                final_preview = gr.Image(label="Print-ready file", type="filepath", interactive=False)
                with gr.Column():
                    final_file = gr.File(label="Download PNG")
                    report = gr.Markdown()
            mockups = gr.Gallery(label="Mockups", columns=3, height="auto")

        with gr.Tab("Gang Sheet"):
            gr.Markdown(
                "Pack transparent PNG designs onto a 300 DPI DTF roll or desktop transfer sheet. "
                "Runs 100% locally — zero API cost."
            )
            with gr.Row():
                with gr.Column(scale=2):
                    gs_files = gr.File(
                        label="Artwork files (transparent PNGs)",
                        file_count="multiple",
                        file_types=[".png", ".webp", ".jpg", ".jpeg"],
                    )
                with gr.Column(scale=2):
                    gs_roll = gr.Dropdown(roll_profiles, value="dtf_58cm", label="Roll / sheet profile")
                    with gr.Row():
                        gs_width_cm = gr.Number(
                            value=28.0, minimum=2.0, maximum=58.0, step=0.5, label="Width per artwork (cm)"
                        )
                        gs_qty = gr.Number(value=2, minimum=1, maximum=100, step=1, label="Copies of each")
                    gs_price = gr.Number(
                        value=0.0,
                        minimum=0.0,
                        step=0.5,
                        label="Print shop price per sheet (optional, for cost/print)",
                    )
                    gs_btn = gr.Button("Build gang sheet (300 DPI)", variant="primary")
            gs_errors = gr.Markdown()
            gs_summary = gr.Markdown()
            gs_previews = gr.Gallery(label="Sheet preview", columns=2, height="auto")
            gs_downloads = gr.File(label="Download 300 DPI PNGs", file_count="multiple")

        with gr.Tab("Web & Social"):
            with gr.Row():
                with gr.Column(scale=2):
                    web_photo = gr.Image(label="Real product photo", type="filepath", sources=["upload"])
                    web_name = gr.Textbox(label="Product name", value="product")
                with gr.Column(scale=3):
                    web_format_box = gr.CheckboxGroup(
                        web_formats, value=[v for _, v in web_formats], label="Formats"
                    )
                    web_scene = gr.Textbox(
                        label="Lifestyle scene (optional, paid AI edit)",
                        placeholder="folded on a sunlit cafe counter, morning light",
                    )
                    with gr.Row():
                        web_on_model = gr.Checkbox(label="On-model photo (AI)", value=False)
                        web_model = gr.Textbox(
                            label="Model description",
                            placeholder=handlers.MODEL_DESCRIPTION_PLACEHOLDER,
                            interactive=False,
                        )
                        web_model_scene = gr.Textbox(
                            label="Custom background / scene for on-model photo (optional)",
                            placeholder=handlers.ON_MODEL_SCENE_PLACEHOLDER,
                            interactive=False,
                        )
                    with gr.Row():
                        web_model_bg = gr.Dropdown(
                            handlers.background_choices(),
                            value=handlers.DEFAULT_BACKGROUND,
                            label="Background",
                            interactive=False,
                        )
                        web_grain = gr.Checkbox(label="Subtle film grain", value=True, interactive=False)
                    web_poses = gr.CheckboxGroup(
                        handlers.pose_choices(),
                        value=[handlers.DEFAULT_POSE],
                        label="Poses",
                        info="If the photo shows the back of the garment, select only 'Back' poses.",
                        interactive=False,
                    )
                    web_base = gr.Radio(
                        handlers.SOCIAL_BASE_CHOICES, value="cutout", label="Social post base"
                    )
                    web_fill = gr.Radio(handlers.FILL_CHOICES, value="solid", label="Margin fill")
                    with gr.Row():
                        web_use_bg = gr.Checkbox(label="Use custom background color", value=False)
                        web_bg = gr.ColorPicker(label="Background color", value=brand.light)
            with gr.Accordion("Text overlay (optional, social formats only)", open=False):
                with gr.Row():
                    web_headline = gr.Textbox(label="Headline")
                    web_price = gr.Textbox(label="Price")
                    web_cta = gr.Textbox(label="Call to action (CTA)")
                    web_promo = gr.Textbox(label="Promo badge")
                web_logo = gr.Checkbox(label="Show brand logo", value=False)
            web_estimate = gr.Markdown()
            web_btn = gr.Button("Generate set", variant="primary")
            web_errors = gr.Markdown()
            web_warnings = gr.Markdown()
            web_summary = gr.Markdown()
            web_gallery = gr.Gallery(label="Results by format", columns=3, height="auto")
            web_files = gr.File(label="Downloads (includes a .zip with all files)", file_count="multiple")

        with gr.Tab("Brand Kit"), gr.Row():
            with gr.Column(scale=2):
                brand_name = gr.Textbox(label="Brand name", value=brand.name)
                with gr.Row():
                    brand_primary = gr.ColorPicker(label="Primary color (text)", value=brand.primary)
                    brand_accent = gr.ColorPicker(label="Accent color (CTA)", value=brand.accent)
                    brand_light = gr.ColorPicker(label="Panel color (background)", value=brand.light)
                with gr.Row():
                    brand_display = gr.Dropdown(fonts, value=brand.display_font, label="Display font")
                    brand_body = gr.Dropdown(fonts, value=brand.body_font, label="Body font")
                brand_tone = gr.Textbox(label="Brand tone", value=brand.tone)
                brand_logo = gr.Image(label="Logo (transparent PNG)", type="filepath", value=brand.logo_path)
                brand_save = gr.Button("Save brand kit", variant="primary")
                brand_msg = gr.Markdown()
            with gr.Column(scale=2):
                brand_preview = gr.Image(label="Preview", interactive=False)

        with gr.Tab("Gallery") as gallery_tab:
            favorites_only = gr.Checkbox(label="Favorites only")
            with gr.Row():
                refresh_gallery_btn = gr.Button("Refresh")
                favorite_btn = gr.Button("★ Toggle favorite")
            favorite_msg = gr.Markdown()
            gallery = gr.Gallery(label="Recent variants", columns=5, height="auto")
            gallery_ids = gr.State([])
            gallery_selected = gr.State(None)

        with gr.Tab("History") as history_tab:
            budget = gr.Markdown()
            refresh_history_btn = gr.Button("Refresh")
            history = gr.Dataframe(headers=handlers.HISTORY_HEADERS, interactive=False, wrap=True)

        # --- Print events ----------------------------------------------------------------
        def on_placement_change(placement_id, art_path):
            width = handlers.placement_width_cm(placement_id)
            return width, handlers.assess_uploaded_artwork(art_path, width)

        upload_placement.change(
            on_placement_change, [upload_placement, upload_art], [upload_width_cm, upload_dpi_check]
        )
        for comp in (upload_art, upload_width_cm):
            comp.change(handlers.assess_uploaded_artwork, [upload_art, upload_width_cm], upload_dpi_check)

        async def on_prepare_upload(art_path, profile_id):
            view = await handlers.prepare_uploaded(c, art_path, profile_id)
            return view.file_path, view.file_path, view.report_markdown, view.mockups

        prepare_upload_btn.click(
            on_prepare_upload,
            [upload_art, profile],
            [final_preview, final_file, report, mockups],
        )

        estimate_inputs = [prompt, template, profile, models, variants]

        def on_estimate(text, template_id, profile_id, model_values, n):
            return handlers.estimate_markdown(c, text, template_id, profile_id, model_values, n)

        for component in (template, profile, models, variants):
            component.change(on_estimate, estimate_inputs, estimate)
        app.load(on_estimate, estimate_inputs, estimate)

        async def on_generate(text, template_id, profile_id, model_values, n):
            view = await handlers.generate(c, text, template_id, profile_id, model_values, n)
            cost = handlers.estimate_markdown(c, text, template_id, profile_id, model_values, n)
            return view.items, view.variants, None, view.summary_markdown, view.errors_markdown, cost

        generate_btn.click(
            on_generate,
            estimate_inputs,
            [results, results_state, selected_result, summary, errors, estimate],
        )

        def on_select(evt: gr.SelectData):
            return evt.index

        results.select(on_select, None, selected_result)

        async def on_prepare(variant_list, index, profile_id):
            view = await handlers.prepare(c, variant_list, index, profile_id)
            return view.file_path, view.file_path, view.report_markdown, view.mockups

        prepare_btn.click(
            on_prepare,
            [results_state, selected_result, profile],
            [final_preview, final_file, report, mockups],
        )

        # --- Gang Sheet events -----------------------------------------------------------
        def on_build_gang_sheet(files, roll_id, width_cm, qty, price):
            paths = [f if isinstance(f, str) else f.name for f in (files or [])]
            view = handlers.build_gang_sheet_view(c, paths, roll_id, width_cm, qty, price)
            return view.previews, view.files or None, view.summary_markdown, view.errors_markdown

        gs_btn.click(
            on_build_gang_sheet,
            [gs_files, gs_roll, gs_width_cm, gs_qty, gs_price],
            [gs_previews, gs_downloads, gs_summary, gs_errors],
        )

        # --- Web & Social events ---------------------------------------------------------
        web_inputs = [
            web_name,
            web_format_box,
            web_scene,
            web_base,
            web_fill,
            web_use_bg,
            web_bg,
            web_headline,
            web_price,
            web_cta,
            web_promo,
            web_logo,
            web_on_model,
            web_model,
            web_model_scene,
            web_poses,
            web_model_bg,
            web_grain,
        ]

        def web_form(
            name,
            formats,
            scene,
            base,
            fill,
            use_bg,
            bg,
            headline,
            price,
            cta,
            promo,
            logo,
            on_model,
            model,
            model_scene,
            poses,
            model_bg,
            grain,
        ):
            return handlers.WebSetForm(
                name=name,
                formats=formats,
                lifestyle_scene=scene,
                social_base=base,
                fill=fill,
                background=bg if use_bg else None,
                headline=headline,
                price=price,
                cta=cta,
                promo=promo,
                show_logo=logo,
                on_model=on_model,
                model_description=model,
                on_model_scene=model_scene,
                poses=poses,
                background_preset=model_bg,
                film_grain=grain,
            )

        def on_web_estimate(*values):
            return handlers.web_estimate_markdown(c, web_form(*values))

        def on_model_toggle(enabled, background):
            enabled_update = gr.update(interactive=bool(enabled))
            scene_update = gr.update(interactive=handlers.custom_scene_enabled(enabled, background))
            return enabled_update, enabled_update, enabled_update, enabled_update, scene_update

        on_model_fields = [web_model, web_poses, web_model_bg, web_grain, web_model_scene]
        web_on_model.change(on_model_toggle, [web_on_model, web_model_bg], on_model_fields)

        def on_background_change(enabled, background):
            return gr.update(interactive=handlers.custom_scene_enabled(enabled, background))

        web_model_bg.change(on_background_change, [web_on_model, web_model_bg], web_model_scene)
        estimate_triggers = (web_format_box, web_scene, web_fill, web_base, web_on_model, web_poses)
        for component in estimate_triggers:
            component.change(on_web_estimate, web_inputs, web_estimate)
        app.load(on_web_estimate, web_inputs, web_estimate)

        async def on_web_generate(photo, *values):
            view = await handlers.generate_web_set(c, photo, web_form(*values))
            cost = handlers.web_estimate_markdown(c, web_form(*values))
            return (
                view.items,
                view.files or None,
                view.summary_markdown,
                view.warnings_markdown,
                view.errors_markdown,
                cost,
            )

        web_btn.click(
            on_web_generate,
            [web_photo, *web_inputs],
            [web_gallery, web_files, web_summary, web_warnings, web_errors, web_estimate],
        )

        # --- Brand Kit events ------------------------------------------------------------
        brand_inputs = [
            brand_name,
            brand_primary,
            brand_accent,
            brand_light,
            brand_display,
            brand_body,
            brand_tone,
            brand_logo,
        ]

        def on_brand_preview(*values):
            return handlers.brand_preview(c, handlers.BrandKitForm(*values))

        for component in brand_inputs:
            component.change(on_brand_preview, brand_inputs, [brand_preview, brand_msg])
        app.load(on_brand_preview, brand_inputs, [brand_preview, brand_msg])

        def on_brand_save(*values):
            return handlers.save_brand_kit(c, handlers.BrandKitForm(*values))

        brand_save.click(on_brand_save, brand_inputs, brand_msg)

        # --- Gallery events --------------------------------------------------------------
        def on_gallery(only_favorites):
            view = handlers.gallery_view(c, only_favorites)
            return view.items, view.variant_ids, None

        gallery_outputs = [gallery, gallery_ids, gallery_selected]
        for trigger in (gallery_tab.select, refresh_gallery_btn.click, favorites_only.change):
            trigger(on_gallery, favorites_only, gallery_outputs)
        gallery.select(on_select, None, gallery_selected)

        def on_favorite(ids, index, only_favorites):
            message = handlers.toggle_favorite(c, ids, index)
            return message, *on_gallery(only_favorites)

        favorite_btn.click(
            on_favorite, [gallery_ids, gallery_selected, favorites_only], [favorite_msg, *gallery_outputs]
        )

        # --- History events --------------------------------------------------------------
        def on_history():
            return handlers.budget_markdown(c), handlers.history_table(c)

        for trigger in (history_tab.select, refresh_history_btn.click):
            trigger(on_history, None, [budget, history])

    return app


def main() -> None:
    settings = Settings()
    container = build_container(settings)
    try:
        build_app(settings, container).launch(allowed_paths=[str(settings.data_dir.resolve())])
    finally:
        # Best effort: the server loop is gone, so a client bound to it may fail to close cleanly.
        with contextlib.suppress(Exception):
            asyncio.run(container.aclose())


if __name__ == "__main__":
    main()
