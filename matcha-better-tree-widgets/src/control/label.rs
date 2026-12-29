//! Shared measurement and painting for control labels.

use std::sync::{Arc, OnceLock};

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Dirty, Draw, Mask, MeasureChildren, NextPoll, PollEffect, TreeContext, View, Widget,
    WidgetInput, WidgetRender, WidgetState,
};
use nalgebra::{Matrix4, Vector3};

use crate::model::resources::solid_mask_source;
use crate::model::text::{TextContent, build_text_paint};
use crate::model::{PaintSink, TextAlign, TextEngine, TextStyle, TextVisual, TextWrap, Visual};

/// An internal text leaf whose colors are resolved only during painting.
pub(super) trait StyledText:
    Clone + PartialEq + View<W = LabelWidget<Self>, ChildData = ()>
{
    const WRAP: TextWrap = TextWrap::Wrap;

    fn content(&self) -> &str;
    fn layout_style(&self) -> TextStyle;
    fn resolve_render(&self, ctx: &mut Context<'_>) -> TextStyle;
}

impl<V: StyledText> ControlLabel for V {
    fn update_label(&mut self, next: &Self) -> Dirty {
        let layout_changed = self.content() != next.content()
            || !self.layout_style().same_layout_as(&next.layout_style());
        let dirty = label_dirty(layout_changed, self != next);
        self.clone_from(next);
        dirty
    }

    fn measure_label(
        &self,
        constraints: Constraints,
        font: &LabelFontVersion,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let text = self.content();
        if text.is_empty() {
            return Measured::exact(Bounds::default());
        }
        let engine = font.engine(ctx);
        let style = self.layout_style();
        match V::WRAP {
            TextWrap::Wrap => measure_wrapped_text(&engine, text, &style, constraints.max_x()),
            TextWrap::NoWrap => measure_single_line(&engine, text, &style, TextAlign::Start),
        }
    }

    fn visual(&self, ctx: &mut Context<'_>) -> TextVisual {
        TextVisual::new(self.content())
            .style(self.resolve_render(ctx))
            .wrap(V::WRAP)
    }
}

/// Controls that draw their own labels establish the baseline during layout.
/// Until that first layout there's no geometry to invalidate.
pub(super) fn layout_font_changes(previous: &mut Option<(u64, u64)>, ctx: &Context<'_>) -> Dirty {
    if let Some(version) = previous
        && let Some(engine) = ctx.resource::<TextEngine>()
    {
        let current = engine.version();
        if *version != current {
            *version = current;
            return Dirty::LAYOUT | Dirty::RENDER;
        }
    }
    Dirty::empty()
}

/// Control labels carry their own styling data and keep a font baseline
/// across view updates. Only the control knows which changes affect sizing.
pub(super) trait ControlLabel: Clone + View<W = LabelWidget<Self>, ChildData = ()> {
    fn update_label(&mut self, next: &Self) -> Dirty;
    fn measure_label(
        &self,
        constraints: Constraints,
        font: &LabelFontVersion,
        ctx: &mut Context<'_>,
    ) -> Measured;
    fn visual(&self, ctx: &mut Context<'_>) -> TextVisual;
}

pub(super) struct LabelWidget<V> {
    label: V,
    font: LabelFontVersion,
}

impl<V: ControlLabel> LabelWidget<V> {
    pub fn apply(
        view: &V,
        widget: Option<Box<Self>>,
        mut ctx: TreeContext<'_>,
    ) -> (Box<Self>, Dirty) {
        if let Some(mut widget) = widget {
            let dirty = widget.font.poll(&ctx.context()) | widget.label.update_label(view);
            (widget, dirty)
        } else {
            let font = LabelFontVersion::new(&ctx.context());
            (
                Box::new(Self {
                    label: view.clone(),
                    font,
                }),
                Dirty::empty(),
            )
        }
    }
}

impl<V: ControlLabel> Widget for LabelWidget<V> {
    type V = V;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        state.effect(self.font.poll(&pass.context()), NextPoll::Wait)
    }

    fn measure(
        &self,
        constraints: Constraints,
        _: MeasureChildren<'_>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        self.label.measure_label(constraints, &self.font, ctx)
    }
}

impl<V: ControlLabel> WidgetInput for LabelWidget<V> {}

impl<V: ControlLabel> WidgetRender for LabelWidget<V> {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        self.label
            .visual(ctx)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

pub(super) fn label_dirty(layout_changed: bool, visual_changed: bool) -> Dirty {
    super::dirty_flags(layout_changed, layout_changed || visual_changed)
}

/// Remember the engine and font generation used for measurement or painting.
/// A table can paint many cells through a shared reference in one render pass.
#[derive(Default)]
pub(super) struct LabelFontVersion(OnceLock<(u64, u64)>);

impl LabelFontVersion {
    fn new(ctx: &Context<'_>) -> Self {
        ctx.resource::<TextEngine>()
            .map(|engine| Self(OnceLock::from(engine.version())))
            .unwrap_or_default()
    }

    pub fn engine(&self, ctx: &mut Context<'_>) -> Arc<TextEngine> {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        self.0.get_or_init(|| engine.version());
        engine
    }

    fn poll(&mut self, ctx: &Context<'_>) -> Dirty {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return Dirty::empty();
        };
        let current = engine.version();
        if *self.0.get_or_init(|| current) == current {
            return Dirty::empty();
        }
        self.0 = OnceLock::from(current);
        Dirty::LAYOUT | Dirty::RENDER
    }

    /// Fixed cell sizes are independent of font metrics.
    pub fn poll_cells(&mut self, state: WidgetState, mut pass: TreeContext<'_>) -> PollEffect {
        if self.0.get().is_none() {
            return state.default_effect();
        }
        state.effect(self.poll(&pass.context()) & Dirty::RENDER, NextPoll::Wait)
    }
}

#[must_use]
pub(super) fn measure_wrapped_text(
    engine: &TextEngine,
    text: &str,
    style: &TextStyle,
    max_x: f32,
) -> Measured {
    if text.is_empty() {
        return Measured::exact(Bounds::default());
    }
    engine
        .shape_plain(text, style)
        .measure_wrapped(max_x, TextAlign::Start, None)
}

#[must_use]
pub(super) fn text_style_same_layout(a: &TextStyle, b: &TextStyle) -> bool {
    a.family() == b.family()
        && a.fallback_families() == b.fallback_families()
        && a.size().to_bits() == b.size().to_bits()
        && a.weight() == b.weight()
        && a.style() == b.style()
        && a.height() == b.height()
        && a.spacing().to_bits() == b.spacing().to_bits()
}

pub(super) fn measure_single_line(
    engine: &TextEngine,
    text: &str,
    style: &TextStyle,
    align: TextAlign,
) -> Measured {
    engine
        .shape_plain_with_wrap(text, style, TextWrap::NoWrap)
        .measure_unwrapped(align, None)
}

/// Shapes, ellipsizes, vertically centers, and clips a single line of text to `rect` (`[x, y, w, h]`).
pub(super) fn paint_clipped_single_line_text(
    font: &LabelFontVersion,
    text: &str,
    style: &TextStyle,
    align: TextAlign,
    rect: [f32; 4],
    ctx: &mut Context<'_>,
    out: &mut Draw,
) {
    let [x, y, w, h] = rect;
    if text.is_empty() || !w.is_finite() || !h.is_finite() || w <= 0.0 || h <= 0.0 {
        return;
    }

    let engine = font.engine(ctx);
    let content = TextContent::Plain(text.to_owned());
    let layout = if let Some(ellipsized) = engine.shape_ellipsized(
        &content,
        style,
        w,
        TextWrap::NoWrap,
        align,
        Some(1),
        Some(h),
    ) {
        ellipsized
    } else {
        let mut layout = engine.shape_content(&content, style, TextWrap::NoWrap);
        layout.break_lines(Some(w), align, Some(1));
        layout
    };

    let Some(mut paint) = build_text_paint(&layout, 1.0, ctx) else {
        return;
    };
    let text_h = layout.size()[1];
    let offset_y = y + ((h - text_h) * 0.5).max(0.0);
    let translation = Matrix4::new_translation(&Vector3::new(x, offset_y, 0.0));
    paint.transform = translation * paint.transform;
    paint.mask = Some(Mask {
        mesh: render_interface::unit_quad(),
        mask: solid_mask_source(),
        transform: Matrix4::new_translation(&Vector3::new(x, y, 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0)),
    });
    out.color.push(paint);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::control::{
        Alert, Badge, ListBox, ListBoxItem, Table, TableColumn, TableRow, TreeNode, TreeView,
    };
    use crate::model::GenericFamily;
    use crate::test_support::load_noto_sans_jp_bytes;
    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;

    #[test]
    fn retained_labels_appear_after_font_registration() {
        let Some(bytes) = load_noto_sans_jp_bytes() else {
            return;
        };
        fn check(view: &impl View, expected: Dirty, bytes: &Arc<[u8]>) {
            let env = FrameEnv::default();
            let bounds = Bounds::xy(300.0, 100.0);
            let mut ui = StandaloneUi::new();
            ui.resources_mut().insert_resource(TextEngine::empty());
            ui.update(view, env);
            let _ = ui.poll(env);
            ui.layout(bounds, env);
            let before = ui.render(env).expect("empty font collection");

            let engine = ui.resources().resource::<TextEngine>().expect("engine");
            assert!(engine.register_font_bytes(bytes.clone()) > 0);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            assert_eq!(ui.poll(env).dirty, expected);
            ui.layout(bounds, env);
            let after = ui.render(env).expect("registered font");
            assert!(after.phases[0].objects.len() > before.phases[0].objects.len());
            assert!(ui.poll(env).dirty.is_empty());
        }

        let resize = Dirty::LAYOUT | Dirty::RENDER;
        check(&Alert::new("通知"), resize, &bytes);
        check(&Badge::new("新着"), resize, &bytes);
        check(
            &ListBox::single([ListBoxItem::new("項目")], None),
            resize,
            &bytes,
        );
        check(
            &TreeView::new([TreeNode::leaf(1, "項目")]),
            Dirty::RENDER,
            &bytes,
        );
        check(
            &Table::new(
                [TableColumn::new("名前")],
                [TableRow::new(["項目".to_owned()])],
            ),
            Dirty::RENDER,
            &bytes,
        );
    }
}
