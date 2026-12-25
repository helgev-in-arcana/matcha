//! Section 2 of the widgets showcase: visual primitives in `matcha_better_tree_widgets::model`.
//!
//! Demonstrates every `Shape2D` variant, `CornerRadius`, `Brush` (solid & multi-stop
//! `LinearGradient` angles), `Border`, `opacity`, tuple `Visual` composition, `Surface` /
//! `Clip` / `ModelExt` nested clip chains, standalone `Graphic`s, procedural `Canvas` /
//! `CanvasVisual` revision caching, procedural RGBA `Image` / `ImageVisual` across all
//! `ContentFit` modes, and rich / CJK `Text` & `TextVisual`.

use std::f32::consts::TAU;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use matcha_better_tree::app::model::ModelContext;
use matcha_better_tree::component::{Component, EventSender};
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::widget::{Paint, View};
use matcha_better_tree_widgets::model::PaintSink;
use matcha_better_tree_widgets::prelude::*;
use nalgebra::{Matrix4, Vector3};
use render_interface::{
    MeshDescriptor, MeshSource, PrepareOutputLayout, TextureDescriptor, TextureSource, Vertex,
};

use crate::theme::{
    ACCENT, BG_CARD, BG_SURFACE, BG_SURFACE_ALT, BG_WELL, BORDER_STRONG, BORDER_SUBTLE, CYAN,
    DANGER, INFO, PURPLE, SUCCESS, TEXT_MUTED, TEXT_PRIMARY, TEXT_SECONDARY, WARNING, badge,
    body_style, caption_style, mono_style, pill_button, section_card, sub_card,
};

const SAMPLE_CJK_PARAGRAPH: &str = "日本語と English の混在レイアウト — Matcha 2D/Z-preserving UI。\
Parley による高精度なシェイピングと行折り返し、Start / Center / End / Justify 整列、\
および max_lines と省略記号（…）の挙動をリアルタイムに検証できます。";

/// Messages handled by [`ModelSection`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelMsg {
    SetInspectUnclipped(bool),
    RegenerateWave,
    ShiftWavePhase,
    StepPlayhead,
    NoopUiRebuild,
    SetLargeImage(bool),
    SetTextAlign(TextAlign),
    SetTextWrap(TextWrap),
    SetMaxLines(Option<usize>),
}

/// Interactive showcase section for `matcha_better_tree_widgets::model`.
#[derive(Default)]
pub struct ModelSection {
    inspect_unclipped: bool,
    canvas_revision: u64,
    wave_seed: u32,
    wave_phase_step: u32,
    playhead_step: u32,
    ui_rebuilds: u64,
    canvas_paints: Arc<AtomicUsize>,
    small_image: Option<ImageData>,
    large_image: Option<ImageData>,
    use_large_image: bool,
    text_align: TextAlign,
    text_wrap: TextWrap,
    max_lines: Option<usize>,
}

impl ModelSection {
    fn ensure_images(&mut self) {
        if self.small_image.is_none() {
            self.small_image = generate_test_pattern(88, 52);
        }
        if self.large_image.is_none() {
            self.large_image = generate_test_pattern(260, 156);
        }
    }

    fn active_image(&self) -> Option<&ImageData> {
        if self.use_large_image {
            self.large_image.as_ref()
        } else {
            self.small_image.as_ref()
        }
    }

    fn wave_phase_rad(&self) -> f32 {
        (self.wave_phase_step as f32) * 0.65
    }

    fn playhead_norm(&self) -> f32 {
        const STOPS: [f32; 6] = [0.32, 0.48, 0.64, 0.78, 0.18, 0.56];
        STOPS[(self.playhead_step as usize) % STOPS.len()]
    }

    fn build_shapes_and_brushes_card(&self) -> impl View {
        // 1. All Shape2D variants + uniform/asymmetric/pill CornerRadius.
        let shape_tiles = row()
            .gap(12.0)
            .cross_align(CrossAlign::Start)
            .expand(
                shape_tile(
                    "Rect",
                    "Shape2D::Rect",
                    ShapeStyle::new(Shape2D::Rect)
                        .fill(Brush::Solid(ACCENT.with_alpha(0.28)))
                        .border(Border::new(2.0, ACCENT)),
                    84.0,
                    54.0,
                ),
                1.0,
            )
            .expand(
                shape_tile(
                    "Rounded",
                    "CornerRadius::all(14)",
                    ShapeStyle::rounded(14.0)
                        .fill(Brush::Solid(PURPLE.with_alpha(0.28)))
                        .border(Border::new(2.0, PURPLE)),
                    84.0,
                    54.0,
                ),
                1.0,
            )
            .expand(
                shape_tile(
                    "Asymmetric",
                    "new(24, 4, 24, 4)",
                    ShapeStyle::rounded_corners(CornerRadius::new(24.0, 4.0, 24.0, 4.0))
                        .fill(Brush::Solid(CYAN.with_alpha(0.24)))
                        .border(Border::new(2.0, CYAN)),
                    84.0,
                    54.0,
                ),
                1.0,
            )
            .expand(
                shape_tile(
                    "Capsule / Pill",
                    "clamped r=999",
                    ShapeStyle::new(Shape2D::rounded(999.0))
                        .fill(Brush::Solid(SUCCESS.with_alpha(0.26)))
                        .border(Border::new(2.0, SUCCESS)),
                    96.0,
                    40.0,
                ),
                1.0,
            )
            .expand(
                shape_tile(
                    "Circle",
                    "Shape2D::Circle",
                    ShapeStyle::circle()
                        .fill(Brush::Solid(WARNING.with_alpha(0.28)))
                        .border(Border::new(2.0, WARNING)),
                    58.0,
                    58.0,
                ),
                1.0,
            )
            .expand(
                shape_tile(
                    "Ellipse",
                    "Shape2D::Ellipse",
                    ShapeStyle::ellipse()
                        .fill(Brush::Solid(DANGER.with_alpha(0.26)))
                        .border(Border::new(2.0, DANGER)),
                    96.0,
                    52.0,
                ),
                1.0,
            );

        // 2. Multi-stop LinearGradients at 0°, 45°, 90°, 135° + hard-stop split.
        let grad_0 = LinearGradient::new(
            [0.0, 0.5],
            [1.0, 0.5],
            [
                ColorStop::new(0.0, ACCENT),
                ColorStop::new(0.5, PURPLE),
                ColorStop::new(1.0, CYAN),
            ],
        );
        let grad_45 = LinearGradient::new(
            [0.0, 0.0],
            [1.0, 1.0],
            [
                ColorStop::new(0.0, WARNING),
                ColorStop::new(0.5, DANGER),
                ColorStop::new(1.0, PURPLE),
            ],
        );
        let grad_90 = LinearGradient::new(
            [0.5, 0.0],
            [0.5, 1.0],
            [
                ColorStop::new(0.0, CYAN),
                ColorStop::new(0.5, INFO),
                ColorStop::new(1.0, ACCENT),
            ],
        );
        let grad_135 = LinearGradient::new(
            [1.0, 0.0],
            [0.0, 1.0],
            [
                ColorStop::new(0.0, SUCCESS),
                ColorStop::new(0.45, CYAN),
                ColorStop::new(1.0, ACCENT),
            ],
        );
        let grad_hard = LinearGradient::new(
            [0.0, 0.0],
            [1.0, 1.0],
            [
                ColorStop::new(0.0, ACCENT),
                ColorStop::new(0.5, ACCENT),
                ColorStop::new(0.5, WARNING),
                ColorStop::new(1.0, DANGER),
            ],
        );

        let gradient_row = row()
            .gap(12.0)
            .expand(gradient_swatch("0 deg (Horizontal)", grad_0), 1.0)
            .expand(gradient_swatch("45 deg (TL -> BR)", grad_45), 1.0)
            .expand(gradient_swatch("90 deg (Vertical)", grad_90), 1.0)
            .expand(gradient_swatch("135 deg (TR -> BL)", grad_135), 1.0)
            .expand(gradient_swatch("Hard Stop (0.5)", grad_hard), 1.0);

        // 3. Borders, Opacity ramp, and Tuple Visual (V1, V2) composition.
        let border_group = column()
            .gap(8.0)
            .child(Text::new("Inset Border Widths").style(caption_style().color(TEXT_SECONDARY)))
            .child(
                row()
                    .gap(10.0)
                    .child(border_chip("1 px", 1.0, INFO))
                    .child(border_chip("2.5 px", 2.5, CYAN))
                    .child(border_chip("5 px", 5.0, PURPLE)),
            );

        let opacity_group = column()
            .gap(8.0)
            .child(Text::new("Opacity Scale (1.0 / 0.65 / 0.35)").style(caption_style().color(TEXT_SECONDARY)))
            .child(
                row()
                    .gap(10.0)
                    .child(opacity_chip("1.00", 1.0, ACCENT))
                    .child(opacity_chip("0.65", 0.65, ACCENT))
                    .child(opacity_chip("0.35", 0.35, ACCENT)),
            );

        let tuple_backdrop = ShapeStyle::rounded(12.0).fill(LinearGradient::new(
            [0.0, 0.0],
            [1.0, 1.0],
            [
                ColorStop::new(0.0, ACCENT.with_alpha(0.35)),
                ColorStop::new(0.55, PURPLE.with_alpha(0.38)),
                ColorStop::new(1.0, CYAN.with_alpha(0.30)),
            ],
        ));
        let tuple_overlay = ShapeStyle::rounded(12.0).stroke(2.0, CYAN.with_alpha(0.85));
        let tuple_inner_orb = ShapeStyle::circle()
            .fill(Color::WHITE.with_alpha(0.10))
            .stroke(1.5, Color::WHITE.with_alpha(0.30));

        // Layered 3-part tuple visual `(V1, (V2, V3))` on a single `Surface`.
        let tuple_card = Surface::new(
            row()
                .gap(10.0)
                .cross_align(CrossAlign::Center)
                .child(badge("(V1, V2)", PURPLE))
                .child(
                    column()
                        .gap(2.0)
                        .child(
                            Text::new("Tuple Visual Composition")
                                .style(body_style().font_weight(FontWeight::SEMI_BOLD)),
                        )
                        .child(
                            Text::new("Gradient backdrop + inscribed circle + crisp border in one Surface")
                                .style(caption_style()),
                        ),
                )
                .padding_xy(14.0, 12.0),
            (tuple_backdrop, (tuple_inner_orb, tuple_overlay)),
        )
        .clip(true);

        let bottom_row = row()
            .gap(16.0)
            .cross_align(CrossAlign::Center)
            .child(border_group)
            .child(opacity_group)
            .expand(tuple_card, 1.0);

        sub_card(
            "1. Shape2D Gallery, Multi-Stop Gradients, Borders & Tuple Visuals",
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(shape_tiles)
                .child(gradient_row)
                .child(bottom_row),
        )
    }

    fn build_surface_clip_graphic_card(&self, events: &EventSender<ModelMsg>) -> impl View {
        let clip_active = !self.inspect_unclipped;

        let toolbar = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(pill_button(
                "Postfix Clips: ON",
                clip_active,
                events.emit_any(ModelMsg::SetInspectUnclipped(false)),
            ))
            .child(pill_button(
                "Inspect Overflow (Unclipped)",
                self.inspect_unclipped,
                events.emit_any(ModelMsg::SetInspectUnclipped(true)),
            ))
            .child(badge(
                if clip_active {
                    "Clipped"
                } else {
                    "Overflow Visible"
                },
                if clip_active { SUCCESS } else { WARNING },
            ));

        // Side-by-side Surface::clip(false) vs Surface::clip(true).
        let surface_unclipped = column()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child(
                Surface::new(
                    overflowing_demo_scene(DANGER, WARNING),
                    ShapeStyle::rounded(16.0)
                        .fill(BG_WELL)
                        .stroke(2.0, DANGER.with_alpha(0.85)),
                )
                .clip(false)
                .padding_xy(22.0, 16.0)
                .surface(
                    ShapeStyle::rounded(10.0)
                        .fill(BG_SURFACE_ALT)
                        .stroke(1.0, BORDER_SUBTLE),
                ),
            )
            .child(Text::new("Surface::clip(false)").style(mono_style().color(WARNING)))
            .child(
                Text::new("Orb & bar bleed past rounded border")
                    .style(caption_style()),
            );

        let surface_clipped = column()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child(
                Surface::new(
                    overflowing_demo_scene(SUCCESS, CYAN),
                    ShapeStyle::rounded(16.0)
                        .fill(BG_WELL)
                        .stroke(2.0, SUCCESS.with_alpha(0.85)),
                )
                .clip(true)
                .padding_xy(22.0, 16.0)
                .surface(
                    ShapeStyle::rounded(10.0)
                        .fill(BG_SURFACE_ALT)
                        .stroke(1.0, BORDER_SUBTLE),
                ),
            )
            .child(Text::new("Surface::clip(true)").style(mono_style().color(SUCCESS)))
            .child(
                Text::new("Identical child clipped to rounded mask")
                    .style(caption_style()),
            );

        // ModelExt postfix clipping demos (reactive to clip_active toggle).
        let clip_rect_tile =
            postfix_clip_tile(".clip_rect()", "Axis-aligned rect mask", clip_active, ClipKind::Rect);
        let clip_rounded_tile = postfix_clip_tile(
            ".clip_rounded(18)",
            "Uniform rounded mask",
            clip_active,
            ClipKind::Rounded,
        );
        let clip_circle_tile = postfix_clip_tile(
            ".clip_with(circle)",
            "Inscribed circular mask",
            clip_active,
            ClipKind::Circle,
        );
        let nested_clip_tile = postfix_clip_tile(
            "Nested Clip Chain",
            "rounded(20) + circle",
            clip_active,
            ClipKind::Nested,
        );

        let clip_grid = row()
            .gap(12.0)
            .cross_align(CrossAlign::Start)
            .expand(clip_rect_tile, 1.0)
            .expand(clip_rounded_tile, 1.0)
            .expand(clip_circle_tile, 1.0)
            .expand(nested_clip_tile, 1.0);

        // Standalone Graphic decorative elements + EmptyVisual fallback demo.
        let graphics_bar = row()
            .gap(18.0)
            .cross_align(CrossAlign::Center)
            .child(status_dot_item("Live", SUCCESS))
            .child(status_dot_item("Syncing", WARNING))
            .child(status_dot_item("Alert", DANGER))
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Graphic::new((
                            ShapeStyle::circle()
                                .fill(CYAN.with_alpha(0.55))
                                .stroke(5.0, BG_CARD),
                            ShapeStyle::circle().stroke(2.0, ACCENT),
                        ))
                        .sized_px(26.0, 26.0),
                    )
                    .child(Text::new("Concentric Ring Graphic").style(caption_style())),
            )
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Graphic::new((
                            EmptyVisual,
                            ShapeStyle::rounded(999.0)
                                .fill(LinearGradient::horizontal(PURPLE, CYAN))
                                .stroke(1.5, Color::WHITE.with_alpha(0.45)),
                        ))
                        .sized_px(56.0, 20.0),
                    )
                    .child(
                        Text::new("(EmptyVisual, ShapeStyle) Graphic").style(caption_style()),
                    ),
            )
            .padding_xy(14.0, 10.0)
            .surface(
                ShapeStyle::rounded(10.0)
                    .fill(BG_SURFACE_ALT)
                    .stroke(1.0, BORDER_SUBTLE),
            );

        sub_card(
            "2. Surface Clip, ModelExt Postfix Clips, Nested Chains & Standalone Graphics",
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(toolbar)
                .child(
                    row()
                        .gap(16.0)
                        .cross_align(CrossAlign::Start)
                        .expand(surface_unclipped, 1.0)
                        .expand(surface_clipped, 1.0),
                )
                .child(clip_grid)
                .child(graphics_bar),
        )
    }

    fn build_canvas_card(&self, events: &EventSender<ModelMsg>) -> impl View {
        let rev = self.canvas_revision;
        let seed = self.wave_seed;
        let phase = self.wave_phase_rad();
        let playhead = self.playhead_norm();
        let paint_counter = Arc::clone(&self.canvas_paints);

        let canvas_visual = CanvasVisual::with_revision(rev, move |bounds, _ctx, sink| {
            paint_counter.fetch_add(1, Ordering::Relaxed);
            paint_audio_timeline(bounds, sink, seed, phase, playhead);
        });

        let controls = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(pill_button(
                "Regenerate Wave (Rev +1)",
                false,
                events.emit_any(ModelMsg::RegenerateWave),
            ))
            .child(pill_button(
                "Shift Phase (+0.65 rad)",
                false,
                events.emit_any(ModelMsg::ShiftWavePhase),
            ))
            .child(pill_button(
                "Move Playhead",
                false,
                events.emit_any(ModelMsg::StepPlayhead),
            ))
            .child(pill_button(
                "No-op UI Update (Same Rev)",
                false,
                events.emit_any(ModelMsg::NoopUiRebuild),
            ))
            .child(badge(&format!("rev {rev}"), ACCENT));

        let viewport = Surface::new(
            Canvas::from_visual(canvas_visual)
                .label("waveform-canvas")
                .sized(Length::FULL, Length::px(156.0)),
            ShapeStyle::rounded(10.0)
                .fill(BG_WELL)
                .stroke(1.5, BORDER_STRONG),
        )
        .clip(true);

        let paints = self.canvas_paints.load(Ordering::Relaxed);
        let ui_rebuilds = self.ui_rebuilds;
        let playhead_pct = playhead * 100.0;
        let stats = format!(
            "Revision: {rev}  |  Seed: {seed}  |  Phase: {phase:.2} rad  |  Playhead: {playhead_pct:.0}%  |  UI Rebuilds: {ui_rebuilds}  |  Canvas Paints: {paints}"
        );

        sub_card(
            "3. Procedural Canvas & CanvasVisual (Audio Waveform + Revision Cache)",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(controls)
                .child(viewport)
                .child(Text::new(stats).style(mono_style().color(CYAN)))
                .child(
                    Text::new(
                        "No-op UI Update increments UI Rebuilds with the same revision so CanvasVisual skips repainting; Regenerate / Shift Phase / Move Playhead bump revision to redraw.",
                    )
                    .style(caption_style()),
                ),
        )
    }

    fn build_image_card(&self, events: &EventSender<ModelMsg>) -> impl View {
        let active_img = self.active_image().cloned();
        let format_label = active_img
            .as_ref()
            .map_or_else(
                || String::from("unavailable"),
                |img| format!("{}x{} ({:?})", img.width(), img.height(), img.format()),
            );

        let controls = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(pill_button(
                "Small Pattern (88x52)",
                !self.use_large_image,
                events.emit_any(ModelMsg::SetLargeImage(false)),
            ))
            .child(pill_button(
                "Large Pattern (260x156)",
                self.use_large_image,
                events.emit_any(ModelMsg::SetLargeImage(true)),
            ))
            .child(badge(&format_label, INFO));

        let fits: [(&str, &str, ContentFit); 5] = [
            ("Contain", "Fits inside, keeps ratio", ContentFit::Contain),
            ("Cover", "Fills frame, crops edges", ContentFit::Cover),
            ("Fill", "Stretches X & Y to box", ContentFit::Fill),
            ("ScaleDown", "Never scales above 1:1", ContentFit::ScaleDown),
            ("None", "Intrinsic 1:1, clips", ContentFit::None),
        ];

        let mut fit_row = row().gap(12.0).cross_align(CrossAlign::Start);
        if let Some(ref img) = active_img {
            for (name, desc, fit) in fits {
                fit_row = fit_row.expand(content_fit_tile(name, desc, img.clone(), fit), 1.0);
            }
        }

        let mut body = column()
            .gap(12.0)
            .cross_align(CrossAlign::Stretch)
            .child(controls)
            .child(fit_row);

        // Demonstrate ImageVisual inside a Surface tuple visual `(ImageVisual, ShapeStyle)`.
        if let Some(img) = active_img {
            let banner_visual = (
                ImageVisual::new(img)
                    .fit(ContentFit::Cover)
                    .alignment(Alignment::CENTER)
                    .opacity(0.45),
                ShapeStyle::rounded(12.0)
                    .fill(LinearGradient::new(
                        [0.0, 0.5],
                        [1.0, 0.5],
                        [
                            ColorStop::new(0.0, BG_CARD.with_alpha(0.95)),
                            ColorStop::new(0.55, BG_CARD.with_alpha(0.65)),
                            ColorStop::new(1.0, BG_CARD.with_alpha(0.25)),
                        ],
                    ))
                    .stroke(1.5, BORDER_STRONG),
            );

            let banner = Surface::new(
                row()
                    .gap(12.0)
                    .cross_align(CrossAlign::Center)
                    .child(badge("ImageVisual", CYAN))
                    .child(
                        column()
                            .gap(2.0)
                            .child(
                                Text::new("ImageVisual Composed Inside Surface Tuple Visual")
                                    .style(body_style().font_weight(FontWeight::SEMI_BOLD)),
                            )
                            .child(
                                Text::new(
                                    "(ImageVisual::fit(Cover).opacity(0.45), ShapeStyle linear scrim) with Surface::clip(true)",
                                )
                                .style(caption_style()),
                            ),
                    )
                    .padding_xy(16.0, 14.0),
                banner_visual,
            )
            .clip(true)
            .clip_rounded(12.0);

            body = body.child(banner);
        }

        sub_card(
            "4. Procedural RGBA Image & ImageVisual (All 5 ContentFit Modes)",
            body,
        )
    }

    fn build_typography_card(&self, events: &EventSender<ModelMsg>) -> impl View {
        let align_row = row()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child(Text::new("Align:").style(caption_style().color(TEXT_SECONDARY)))
            .child(pill_button(
                "Start",
                self.text_align == TextAlign::Start,
                events.emit_any(ModelMsg::SetTextAlign(TextAlign::Start)),
            ))
            .child(pill_button(
                "Center",
                self.text_align == TextAlign::Center,
                events.emit_any(ModelMsg::SetTextAlign(TextAlign::Center)),
            ))
            .child(pill_button(
                "End",
                self.text_align == TextAlign::End,
                events.emit_any(ModelMsg::SetTextAlign(TextAlign::End)),
            ))
            .child(pill_button(
                "Justify",
                self.text_align == TextAlign::Justify,
                events.emit_any(ModelMsg::SetTextAlign(TextAlign::Justify)),
            ));

        let wrap_and_lines_row = row()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child(Text::new("Wrap:").style(caption_style().color(TEXT_SECONDARY)))
            .child(pill_button(
                "Wrap",
                self.text_wrap == TextWrap::Wrap,
                events.emit_any(ModelMsg::SetTextWrap(TextWrap::Wrap)),
            ))
            .child(pill_button(
                "NoWrap",
                self.text_wrap == TextWrap::NoWrap,
                events.emit_any(ModelMsg::SetTextWrap(TextWrap::NoWrap)),
            ))
            .child(Empty::new().sized_px(10.0, 1.0))
            .child(Text::new("max_lines:").style(caption_style().color(TEXT_SECONDARY)))
            .child(pill_button(
                "Unlimited",
                self.max_lines.is_none(),
                events.emit_any(ModelMsg::SetMaxLines(None)),
            ))
            .child(pill_button(
                "2 Lines (...)",
                self.max_lines == Some(2),
                events.emit_any(ModelMsg::SetMaxLines(Some(2))),
            ))
            .child(pill_button(
                "3 Lines (...)",
                self.max_lines == Some(3),
                events.emit_any(ModelMsg::SetMaxLines(Some(3))),
            ));

        // Interactive mixed Japanese/English/symbol paragraph preview.
        let mut mixed_text = Text::new(SAMPLE_CJK_PARAGRAPH)
            .style(
                body_style()
                    .font_size(14.5)
                    .line_height(LineHeight::font_size_relative(1.55)),
            )
            .align(self.text_align)
            .wrap(self.text_wrap)
            .ellipsis(self.max_lines.is_some());
        if let Some(lines) = self.max_lines {
            mixed_text = mixed_text.max_lines(lines);
        }

        let interactive_preview = Surface::new(
            mixed_text
                .width(Length::FULL)
                .padding_xy(14.0, 12.0),
            ShapeStyle::rounded(10.0)
                .fill(BG_WELL)
                .stroke(1.0, BORDER_SUBTLE),
        )
        .clip(true);

        // Rich TextSpan showcase: weights, styles, underline, strikethrough, sizes, families, line height.
        let rich_text = Text::rich(vec![
            TextSpan::new("Rich TextSpan: ")
                .font_weight(FontWeight::BOLD)
                .color(TEXT_PRIMARY)
                .font_size(15.0),
            TextSpan::new("Light 300 ")
                .font_weight(FontWeight::LIGHT)
                .color(TEXT_SECONDARY),
            TextSpan::new("Regular 400 ")
                .font_weight(FontWeight::NORMAL)
                .color(TEXT_PRIMARY),
            TextSpan::new("Bold 700 ")
                .font_weight(FontWeight::BOLD)
                .color(ACCENT),
            TextSpan::new("Black 900  ")
                .font_weight(FontWeight::BLACK)
                .color(CYAN),
            TextSpan::new("Italic ")
                .font_style(FontStyle::Italic)
                .color(PURPLE),
            TextSpan::new("Oblique(14°)  ")
                .font_style(FontStyle::oblique(14.0))
                .color(INFO),
            TextSpan::new("Underline")
                .underline(true)
                .color(SUCCESS),
            TextSpan::new(" & "),
            TextSpan::new("Strikethrough")
                .strikethrough(true)
                .color(DANGER),
            TextSpan::new("  |  "),
            TextSpan::new("12px caption ")
                .font_size(12.0)
                .color(TEXT_MUTED),
            TextSpan::new("20px Display ")
                .font_size(20.0)
                .font_weight(FontWeight::SEMI_BOLD)
                .color(WARNING),
            TextSpan::new("Monospace::code ")
                .font_family(FontFamily::Monospace)
                .letter_spacing(0.6)
                .color(CYAN),
            TextSpan::new("Serif  ")
                .font_family(FontFamily::Serif)
                .color(TEXT_PRIMARY),
            TextSpan::new("日本語の装飾スパン")
                .font_weight(FontWeight::BOLD)
                .underline(true)
                .color(ACCENT),
        ])
        .style(
            TextStyle::new()
                .font_size(14.0)
                .color(TEXT_PRIMARY)
                .line_height(LineHeight::metrics_relative(1.5)),
        )
        .width(Length::FULL)
        .padding_xy(14.0, 12.0)
        .surface(
            ShapeStyle::rounded(10.0)
                .fill(BG_SURFACE_ALT)
                .stroke(1.0, BORDER_SUBTLE),
        );

        // TextVisual composed with ShapeStyle via tuple Visual in a standalone Graphic.
        let composed_text_visual = Graphic::new((
            ShapeStyle::rounded(10.0)
                .fill(LinearGradient::horizontal(
                    ACCENT.with_alpha(0.22),
                    PURPLE.with_alpha(0.28),
                ))
                .stroke(1.5, ACCENT.with_alpha(0.8)),
            TextVisual::rich(vec![
                TextSpan::new("TextVisual + ShapeStyle Tuple Graphic  —  ")
                    .font_weight(FontWeight::SEMI_BOLD)
                    .color(TEXT_PRIMARY),
                TextSpan::new("単一の Graphic 内で背景とリッチテキストを合成")
                    .font_weight(FontWeight::BOLD)
                    .color(CYAN),
            ])
            .style(
                TextStyle::new()
                    .font_size(14.0)
                    .color(TEXT_PRIMARY)
                    .line_height(LineHeight::absolute(44.0)),
            )
            .align(TextAlign::Center),
        ))
        .sized(Length::FULL, Length::px(44.0));

        sub_card(
            "5. Typography, CJK/English Mixed Layout, Rich TextSpan & TextVisual",
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(align_row)
                .child(wrap_and_lines_row)
                .child(interactive_preview)
                .child(rich_text)
                .child(composed_text_visual),
        )
    }
}

impl Component for ModelSection {
    type Message = ModelMsg;

    fn init(&mut self, _ctx: &ModelContext<'_>, _events: &EventSender<Self::Message>) {
        self.ensure_images();
    }

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &ModelContext<'_>,
        _events: &EventSender<Self::Message>,
    ) {
        match message {
            ModelMsg::SetInspectUnclipped(unclipped) => {
                self.inspect_unclipped = unclipped;
            }
            ModelMsg::RegenerateWave => {
                self.wave_seed = self.wave_seed.wrapping_add(1);
                self.canvas_revision = self.canvas_revision.wrapping_add(1);
                self.ui_rebuilds = self.ui_rebuilds.wrapping_add(1);
            }
            ModelMsg::ShiftWavePhase => {
                self.wave_phase_step = self.wave_phase_step.wrapping_add(1);
                self.canvas_revision = self.canvas_revision.wrapping_add(1);
                self.ui_rebuilds = self.ui_rebuilds.wrapping_add(1);
            }
            ModelMsg::StepPlayhead => {
                self.playhead_step = self.playhead_step.wrapping_add(1);
                self.canvas_revision = self.canvas_revision.wrapping_add(1);
                self.ui_rebuilds = self.ui_rebuilds.wrapping_add(1);
            }
            ModelMsg::NoopUiRebuild => {
                self.ui_rebuilds = self.ui_rebuilds.wrapping_add(1);
            }
            ModelMsg::SetLargeImage(large) => {
                self.use_large_image = large;
            }
            ModelMsg::SetTextAlign(align) => {
                self.text_align = align;
            }
            ModelMsg::SetTextWrap(wrap) => {
                self.text_wrap = wrap;
            }
            ModelMsg::SetMaxLines(max_lines) => {
                self.max_lines = max_lines;
            }
        }
    }

    fn view(&mut self, _ctx: &ModelContext<'_>, events: EventSender<Self::Message>) -> impl View {
        self.ensure_images();

        section_card(
            "02 / Model & Visual Primitives",
            "Pure CPU-tessellated Shape2D, premultiplied-linear gradients, Surface/Clip masks, procedural Canvas caching, RGBA Image ContentFit, and Parley rich/CJK Text.",
            column()
                .gap(16.0)
                .cross_align(CrossAlign::Stretch)
                .child(self.build_shapes_and_brushes_card())
                .child(self.build_surface_clip_graphic_card(&events))
                .child(self.build_canvas_card(&events))
                .child(self.build_image_card(&events))
                .child(self.build_typography_card(&events)),
        )
    }
}

// ---------------------------------------------------------------------------
// Sub-card 1 helpers
// ---------------------------------------------------------------------------

fn shape_tile(
    title: &str,
    code_hint: &str,
    style: ShapeStyle,
    shape_w: f32,
    shape_h: f32,
) -> impl View {
    column()
        .gap(6.0)
        .cross_align(CrossAlign::Center)
        .child(
            Graphic::new(style)
                .sized_px(shape_w, shape_h)
                .center()
                .sized(Length::FULL, Length::px(68.0)),
        )
        .child(Text::new(title).style(body_style().font_size(13.0).font_weight(FontWeight::SEMI_BOLD)))
        .child(Text::new(code_hint).style(mono_style().font_size(11.0).color(TEXT_MUTED)))
        .padding_xy(10.0, 10.0)
        .surface(
            ShapeStyle::rounded(10.0)
                .fill(BG_SURFACE_ALT)
                .stroke(1.0, BORDER_SUBTLE),
        )
}

fn gradient_swatch(label: &str, gradient: LinearGradient) -> impl View {
    column()
        .gap(6.0)
        .cross_align(CrossAlign::Center)
        .child(
            Graphic::new(
                ShapeStyle::rounded(10.0)
                    .fill(Brush::LinearGradient(gradient))
                    .stroke(1.0, Color::WHITE.with_alpha(0.18)),
            )
            .sized(Length::FULL, Length::px(44.0)),
        )
        .child(Text::new(label).style(caption_style().color(TEXT_SECONDARY)))
}

fn border_chip(label: &str, width: f32, color: Color) -> impl View {
    Text::new(label)
        .style(mono_style().font_size(12.0).color(TEXT_PRIMARY))
        .center()
        .sized_px(64.0, 38.0)
        .surface(
            ShapeStyle::rounded(9.0)
                .fill(BG_WELL)
                .border(Border::new(width, color)),
        )
}

fn opacity_chip(label: &str, opacity: f32, color: Color) -> impl View {
    Stack::new()
        .alignment(Alignment::CENTER)
        .child(
            Graphic::new(ShapeStyle::rounded(9.0).fill(BG_WELL).stroke(1.0, BORDER_SUBTLE))
                .sized_px(64.0, 38.0),
        )
        .child(
            Graphic::new(
                ShapeStyle::rounded(9.0)
                    .fill(color)
                    .stroke(1.5, Color::WHITE)
                    .opacity(opacity),
            )
            .sized_px(64.0, 38.0),
        )
        .child(
            Text::new(label)
                .style(mono_style().font_size(12.0).font_weight(FontWeight::BOLD).color(Color::WHITE)),
        )
        .sized_px(64.0, 38.0)
}

// ---------------------------------------------------------------------------
// Sub-card 2 helpers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
enum ClipKind {
    Rect,
    Rounded,
    Circle,
    Nested,
}

fn overflowing_demo_scene(accent_primary: Color, accent_secondary: Color) -> impl View {
    Stack::new()
        .alignment(Alignment::CENTER)
        .positioned(
            Graphic::new(
                ShapeStyle::circle()
                    .fill(accent_primary.with_alpha(0.85))
                    .stroke(2.0, Color::WHITE.with_alpha(0.55)),
            )
            .sized_px(44.0, 44.0),
            Some(-16.0),
            Some(-12.0),
            None,
            None,
        )
        .positioned(
            Graphic::new(
                ShapeStyle::rounded(8.0)
                    .fill(LinearGradient::horizontal(accent_secondary, accent_primary))
                    .stroke(1.5, Color::WHITE.with_alpha(0.45)),
            )
            .sized_px(136.0, 24.0),
            Some(62.0),
            Some(48.0),
            None,
            None,
        )
        .child(
            Text::new("Child Stack")
                .style(caption_style().color(TEXT_PRIMARY).font_weight(FontWeight::SEMI_BOLD)),
        )
        .sized_px(164.0, 82.0)
}

fn clip_target_content(primary: Color, secondary: Color, box_w: f32, box_h: f32) -> impl View {
    Stack::new()
        .alignment(Alignment::CENTER)
        .child(
            Graphic::new(
                ShapeStyle::rect().fill(LinearGradient::new(
                    [0.0, 0.0],
                    [1.0, 1.0],
                    [
                        ColorStop::new(0.0, primary.with_alpha(0.85)),
                        ColorStop::new(0.5, secondary.with_alpha(0.85)),
                        ColorStop::new(1.0, PURPLE.with_alpha(0.9)),
                    ],
                )),
            )
            .sized_px(box_w + 14.0, box_h + 10.0),
        )
        .positioned(
            Graphic::new(
                ShapeStyle::circle()
                    .fill(WARNING.with_alpha(0.9))
                    .stroke(2.0, Color::WHITE),
            )
            .sized_px(32.0, 32.0),
            Some(-10.0),
            Some(-10.0),
            None,
            None,
        )
        .positioned(
            Graphic::new(
                ShapeStyle::rounded(6.0).fill(Color::WHITE.with_alpha(0.28)),
            )
            .sized_px(110.0, 16.0),
            Some(36.0),
            Some((box_h - 26.0).max(8.0)),
            None,
            None,
        )
        .sized_px(box_w, box_h)
}

fn postfix_clip_tile(title: &str, subtitle: &str, clip_active: bool, kind: ClipKind) -> impl View {
    let mut stage = Stack::new().alignment(Alignment::CENTER);

    // Ghost outline showing the clip boundary even when clipping is toggled off.
    let guide_shape = match kind {
        ClipKind::Rect => ShapeStyle::rect(),
        ClipKind::Rounded | ClipKind::Nested => ShapeStyle::rounded(18.0),
        ClipKind::Circle => ShapeStyle::circle(),
    };

    if clip_active {
        match kind {
            ClipKind::Rect => {
                stage = stage.child(clip_target_content(ACCENT, CYAN, 124.0, 76.0).clip_rect());
            }
            ClipKind::Rounded => {
                stage = stage
                    .child(clip_target_content(PURPLE, ACCENT, 124.0, 76.0).clip_rounded(18.0));
            }
            ClipKind::Circle => {
                stage = stage.child(
                    clip_target_content(CYAN, SUCCESS, 124.0, 76.0)
                        .clip_with(ShapeStyle::circle()),
                );
            }
            ClipKind::Nested => {
                // Nested clip chain: inner 112x112 circular clip intersected with
                // an outer 124x76 rounded(18) clip, carving a rounded-barrel mask.
                let inner = clip_target_content(WARNING, DANGER, 112.0, 112.0)
                    .clip_with(ShapeStyle::circle())
                    .center()
                    .sized_px(124.0, 76.0)
                    .clip_rounded(18.0);
                stage = stage.child(inner);
            }
        }
    } else {
        match kind {
            ClipKind::Rect => {
                stage = stage.child(clip_target_content(ACCENT, CYAN, 124.0, 76.0));
            }
            ClipKind::Rounded => {
                stage = stage.child(clip_target_content(PURPLE, ACCENT, 124.0, 76.0));
            }
            ClipKind::Circle => {
                stage = stage.child(clip_target_content(CYAN, SUCCESS, 124.0, 76.0));
            }
            ClipKind::Nested => {
                stage = stage.child(clip_target_content(WARNING, DANGER, 112.0, 112.0));
            }
        }
    }

    stage = stage.child(
        Graphic::new(guide_shape.stroke(1.5, Color::WHITE.with_alpha(0.55)))
            .sized_px(124.0, 76.0),
    );

    column()
        .gap(6.0)
        .cross_align(CrossAlign::Center)
        .child(stage.sized_px(148.0, 116.0))
        .child(Text::new(title).style(mono_style().font_size(12.0).color(TEXT_PRIMARY)))
        .child(Text::new(subtitle).style(caption_style()))
        .padding_xy(8.0, 10.0)
        .surface(
            ShapeStyle::rounded(10.0)
                .fill(BG_SURFACE_ALT)
                .stroke(1.0, BORDER_SUBTLE),
        )
}

fn status_dot_item(label: &str, color: Color) -> impl View {
    row()
        .gap(6.0)
        .cross_align(CrossAlign::Center)
        .child(
            Stack::new()
                .alignment(Alignment::CENTER)
                .child(
                    Graphic::new(
                        ShapeStyle::circle()
                            .fill(color.with_alpha(0.22))
                            .stroke(1.0, color.with_alpha(0.6)),
                    )
                    .sized_px(16.0, 16.0),
                )
                .child(Graphic::new(ShapeStyle::circle().fill(color)).sized_px(8.0, 8.0))
                .sized_px(16.0, 16.0),
        )
        .child(Text::new(label).style(caption_style().color(TEXT_PRIMARY)))
}

// ---------------------------------------------------------------------------
// Sub-card 3 helpers: Procedural Canvas waveform + timeline ruler + playhead
// ---------------------------------------------------------------------------

fn make_solid_texture(color: Color) -> TextureSource {
    let bytes = color.to_premultiplied_linear_f16_bytes();
    TextureSource::new(
        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba16Float),
        move |mut ctx| render_interface::upload_texture(&mut ctx.gpu, &ctx.target, &bytes),
    )
    .with_output_layout(PrepareOutputLayout::AnyRegion)
}

fn push_rect(
    sink: &mut PaintSink<'_>,
    rect: [f32; 4],
    texture: &TextureSource,
    opacity: f32,
) {
    let [x, y, w, h] = rect;
    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0
    {
        return;
    }
    let transform = Matrix4::new_translation(&Vector3::new(x, y, 0.0))
        * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0));
    sink.push(Paint {
        mesh: render_interface::unit_quad(),
        texture: texture.clone(),
        transform,
        opacity,
        mask: None,
        reads_backdrop: false,
    });
}

fn make_playhead_cap_mesh(cx: f32, top_y: f32, half_w: f32, height: f32) -> MeshSource {
    let verts: [Vertex; 3] = [
        Vertex {
            position: [cx - half_w, top_y, 0.0],
            uv: [0.5, 0.5],
        },
        Vertex {
            position: [cx + half_w, top_y, 0.0],
            uv: [0.5, 0.5],
        },
        Vertex {
            position: [cx, top_y + height, 0.0],
            uv: [0.5, 0.5],
        },
    ];
    let mut desc = MeshDescriptor::triangles(3, 0);
    desc.bounds = Some([
        [cx - half_w, top_y, 0.0],
        [cx + half_w, top_y + height, 0.0],
    ]);
    desc.non_overlapping = true;
    MeshSource::new(desc, move |mut ctx| {
        render_interface::upload_buffer(
            &mut ctx.gpu,
            ctx.target.vertices,
            bytemuck::cast_slice(&verts),
        )
    })
    .with_output_layout(PrepareOutputLayout::AnyRegion)
}

fn paint_audio_timeline(
    bounds: Bounds,
    sink: &mut PaintSink<'_>,
    seed: u32,
    phase: f32,
    playhead_norm: f32,
) {
    if !bounds.x.is_finite() || !bounds.y.is_finite() || bounds.x <= 8.0 || bounds.y <= 8.0 {
        return;
    }

    let ruler_bg = make_solid_texture(BG_SURFACE);
    let track_bg = make_solid_texture(BG_WELL);
    let grid_tex = make_solid_texture(BORDER_SUBTLE);
    let tick_major_tex = make_solid_texture(TEXT_SECONDARY);
    let tick_minor_tex = make_solid_texture(TEXT_MUTED);
    let wave_base_tex = make_solid_texture(ACCENT);
    let wave_hot_tex = make_solid_texture(CYAN);
    let wave_peak_tex = make_solid_texture(WARNING);
    let playhead_tex = make_solid_texture(DANGER);

    let ruler_h = 26.0_f32.min(bounds.y * 0.25);
    let pad_x = 14.0_f32;
    let inner_w = (bounds.x - pad_x * 2.0).max(1.0);
    let wave_top = ruler_h + 6.0;
    let wave_h = (bounds.y - wave_top - 8.0).max(1.0);
    let center_y = wave_top + wave_h * 0.5;
    let playhead_x = pad_x + inner_w * playhead_norm.clamp(0.02, 0.98);

    // Ruler and waveform track backgrounds.
    push_rect(sink, [0.0, 0.0, bounds.x, ruler_h], &ruler_bg, 1.0);
    push_rect(
        sink,
        [0.0, ruler_h, bounds.x, bounds.y - ruler_h],
        &track_bg,
        1.0,
    );
    push_rect(sink, [0.0, ruler_h, bounds.x, 1.0], &grid_tex, 0.9);

    // Timeline ruler ticks + subtle vertical beat gridlines.
    let tick_step = 18.0_f32;
    let tick_count = (inner_w / tick_step).floor().max(0.0) as usize;
    for i in 0..=tick_count {
        let x = pad_x + (i as f32) * tick_step;
        let is_major = i.is_multiple_of(5);
        if is_major {
            push_rect(sink, [x, ruler_h - 13.0, 1.5, 13.0], &tick_major_tex, 0.85);
            push_rect(
                sink,
                [x, ruler_h + 1.0, 1.0, bounds.y - ruler_h - 1.0],
                &grid_tex,
                0.28,
            );
        } else {
            push_rect(sink, [x, ruler_h - 6.0, 1.0, 6.0], &tick_minor_tex, 0.55);
        }
    }

    // Center 0 dB axis line.
    push_rect(sink, [pad_x, center_y - 0.5, inner_w, 1.0], &grid_tex, 0.7);

    // Procedural stereo audio waveform bars.
    let bar_count: usize = 72;
    let step = inner_w / (bar_count as f32);
    let bar_w = (step * 0.62).clamp(1.5, 9.0);
    let seed_f = (seed.wrapping_add(1)) as f32;

    for i in 0..bar_count {
        let u = (i as f32 + 0.5) / (bar_count as f32);
        let x = pad_x + (i as f32) * step + (step - bar_w) * 0.5;

        // Multi-harmonic envelope shaped like a real audio clip.
        let h1 = ((u * TAU * (2.5 + (seed % 3) as f32 * 0.7)) + phase + seed_f * 1.3).sin();
        let h2 = ((u * TAU * 7.0) - phase * 1.4 + seed_f * 2.1).cos() * 0.55;
        let h3 = ((u * TAU * 15.0) + phase * 2.1 + seed_f * 0.8).sin() * 0.30;
        let env = (u * std::f32::consts::PI).sin().powf(0.45);
        let amp = (((h1 + h2 + h3).abs() * 0.52) * env + 0.08).clamp(0.08, 0.96);

        let bar_h = amp * (wave_h * 0.88);
        let bar_y = center_y - bar_h * 0.5;
        let dist_to_playhead = (x - playhead_x).abs();

        let (tex, opacity) = if dist_to_playhead < 34.0 {
            (&wave_hot_tex, 0.98)
        } else if amp > 0.74 {
            (&wave_peak_tex, 0.90)
        } else if x < playhead_x {
            (&wave_base_tex, 0.88)
        } else {
            (&wave_base_tex, 0.48)
        };

        push_rect(sink, [x, bar_y, bar_w, bar_h], tex, opacity);
    }

    // Playhead vertical line + triangular handle cap in ruler band.
    push_rect(
        sink,
        [playhead_x - 1.0, 9.0, 2.0, bounds.y - 9.0],
        &playhead_tex,
        0.95,
    );
    sink.push(Paint {
        mesh: make_playhead_cap_mesh(playhead_x, 2.0, 7.0, 10.0),
        texture: playhead_tex,
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    });
}

// ---------------------------------------------------------------------------
// Sub-card 4 helpers: Procedural RGBA test pattern & ContentFit tiles
// ---------------------------------------------------------------------------

fn generate_test_pattern(width: u32, height: u32) -> Option<ImageData> {
    let pixel_count = usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)?;
    let mut rgba = Vec::with_capacity(pixel_count.checked_mul(4)?);

    let wf = width as f32;
    let hf = height as f32;
    let cx = wf * 0.5;
    let cy = hf * 0.5;
    let min_dim = wf.min(hf);
    let r_outer = min_dim * 0.40;
    let r_inner = min_dim * 0.21;
    let cell = (min_dim / 7.0).round().max(6.0) as u32;
    let corner_size = (min_dim * 0.16).round().max(6.0) as u32;
    let border_px: u32 = if width >= 150 { 3 } else { 2 };

    for y in 0..height {
        for x in 0..width {
            let u = (x as f32) / wf;
            let v = (y as f32) / hf;

            // Checkerboard base + vibrant diagonal color wash.
            let checker = ((x / cell) + (y / cell)).is_multiple_of(2);
            let base = if checker { 0.22_f32 } else { 0.11_f32 };
            let mut r = base + u * 0.52 + (1.0 - v) * 0.18;
            let mut g = base + (1.0 - u) * 0.24 + v * 0.46;
            let mut b = base + 0.36 + (1.0 - u) * 0.32;

            // Diagonal stripe accent.
            let diag = (u - v).abs();
            if diag < 0.035 {
                r = 0.95;
                g = 0.80;
                b = 0.25;
            }

            // Concentric target circles (makes Fill aspect distortion unmistakable).
            let dx = (x as f32) + 0.5 - cx;
            let dy = (y as f32) + 0.5 - cy;
            let dist = (dx * dx + dy * dy).sqrt();
            let ring_w = (min_dim * 0.045).max(1.5);
            if (dist - r_outer).abs() <= ring_w {
                r = 0.96;
                g = 0.97;
                b = 1.0;
            } else if (dist - r_inner).abs() <= ring_w * 0.85 {
                r = 0.22;
                g = 0.88;
                b = 0.95;
            } else if dist <= ring_w * 1.1 {
                r = 0.98;
                g = 0.35;
                b = 0.45;
            }

            // 4 color-coded corner blocks (makes Cover & None cropping obvious).
            if x < corner_size && y < corner_size {
                (r, g, b) = (0.20, 0.84, 0.55); // Top-left: green
            } else if x >= width.saturating_sub(corner_size) && y < corner_size {
                (r, g, b) = (0.98, 0.72, 0.20); // Top-right: amber
            } else if x < corner_size && y >= height.saturating_sub(corner_size) {
                (r, g, b) = (0.68, 0.42, 0.98); // Bottom-left: purple
            } else if x >= width.saturating_sub(corner_size)
                && y >= height.saturating_sub(corner_size)
            {
                (r, g, b) = (0.95, 0.32, 0.42); // Bottom-right: coral
            }

            // Crisp outer border frame.
            if x < border_px
                || y < border_px
                || x >= width.saturating_sub(border_px)
                || y >= height.saturating_sub(border_px)
            {
                (r, g, b) = (0.92, 0.94, 0.98);
            }

            rgba.push((r.clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba.push((g.clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba.push((b.clamp(0.0, 1.0) * 255.0).round() as u8);
            rgba.push(255);
        }
    }

    ImageData::from_rgba8_srgb(width, height, rgba).ok()
}

fn content_fit_tile(label: &str, desc: &str, img: ImageData, fit: ContentFit) -> impl View {
    let frame = Surface::new(
        Image::new(img)
            .fit(fit)
            .alignment(Alignment::CENTER)
            .sized(Length::FULL, Length::px(96.0))
            .clip_rounded(8.0),
        ShapeStyle::rounded(8.0)
            .fill(BG_WELL)
            .stroke(1.5, BORDER_STRONG),
    )
    .clip(true);

    column()
        .gap(6.0)
        .cross_align(CrossAlign::Center)
        .child(frame)
        .child(
            Text::new(label).style(
                mono_style()
                    .font_size(12.0)
                    .font_weight(FontWeight::SEMI_BOLD)
                    .color(TEXT_PRIMARY),
            ),
        )
        .child(
            Text::new(desc)
                .style(caption_style())
                .align(TextAlign::Center),
        )
        .padding_xy(8.0, 8.0)
        .surface(
            ShapeStyle::rounded(10.0)
                .fill(BG_SURFACE_ALT)
                .stroke(1.0, BORDER_SUBTLE),
        )
}
