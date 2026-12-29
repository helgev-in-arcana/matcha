//! Shared label and geometry for checkboxes and switches.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, LayoutEffect, MeasureChildren, TreeContext, View,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{deflate_range, sanitize_limit, sanitize_measured, sanitize_non_negative};
use crate::model::{Color, TextStyle, TextVisual};

use super::label::{
    ControlLabel, LabelFontVersion, LabelWidget, label_dirty, measure_wrapped_text,
};
use super::style::{Appearance, ControlPalette, resolve_axis_fit};

#[derive(Clone, Copy, PartialEq)]
pub(super) struct ToggleLayout {
    indicator: Bounds,
    gap: f32,
}

impl ToggleLayout {
    pub fn new(width: f32, height: f32, gap: f32) -> Self {
        Self {
            indicator: Bounds::xy(sanitize_non_negative(width), sanitize_non_negative(height)),
            gap: sanitize_non_negative(gap),
        }
    }

    pub fn measure(
        self,
        constraints: Constraints,
        children: MeasureChildren<'_>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if children.is_empty() {
            return Measured::exact(self.indicator);
        }
        let prefix = self.indicator.x + self.gap;
        let proposal = Constraints::new(
            deflate_range(constraints.x, prefix),
            [0.0, sanitize_limit(constraints.y[1])],
            constraints.z,
        );
        let label = children.measure_passthrough(proposal, ctx);
        let combined =
            |text: Bounds| Bounds::new(prefix + text.x, self.indicator.y.max(text.y), text.z);
        sanitize_measured(
            combined(label.min),
            combined(label.preferred),
            combined(label.max),
        )
    }

    pub fn layout(
        self,
        bounds: Bounds,
        mut children: Children<'_>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let prefix = self.indicator.x + self.gap;
        let width = (bounds.x - prefix).max(0.0);
        let height = bounds.y.max(0.0);
        let available = Bounds::new(width, height, bounds.z.max(0.0));
        children.for_each(|_, mut child| {
            let label = child.measure(Constraints::from_max_bounds(available), ctx);
            let w = resolve_axis_fit(width, label.min.x, label.max.x);
            let h = resolve_axis_fit(height, label.min.y, label.max.y);
            let y = ((height - h) * 0.5).max(0.0);
            child.layout(
                Position {
                    bounds: Bounds::new(w, h, label.preferred.z),
                    affine: Matrix4::new_translation(&Vector3::new(prefix, y, 0.0)),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }
}

pub(super) trait ToggleStyle:
    Clone + Default + PartialEq + utils::MaybeSendSync + 'static
{
    fn geometry(&self) -> ToggleLayout;
    fn inherited(palette: &ControlPalette) -> Self;
    fn text_style(&self) -> &TextStyle;
    fn disabled_text_color(&self) -> Color;
}

impl<S: ToggleStyle> Appearance<S> {
    pub fn toggle_layout(&self) -> ToggleLayout {
        self.layout_style().geometry()
    }
}

#[derive(Clone)]
pub(super) struct ToggleLabel<S> {
    pub text: Option<String>,
    pub disabled: bool,
    pub appearance: Appearance<S>,
}

impl<S: ToggleStyle> ToggleLabel<S> {
    pub fn new() -> Self {
        Self {
            text: None,
            disabled: false,
            appearance: Appearance::Inherited,
        }
    }

    pub fn declare(&self, ctx: TreeContext<'_>) {
        ctx.children(|children| {
            if self.text.is_some() {
                children.child(self);
            }
        });
    }
}

impl<S: ToggleStyle> View for ToggleLabel<S> {
    type W = LabelWidget<Self>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        LabelWidget::apply(self, widget, ctx)
    }
}

impl<S: ToggleStyle> ControlLabel for ToggleLabel<S> {
    fn update_label(&mut self, next: &Self) -> Dirty {
        let layout_changed = self.text != next.text
            || self.appearance.layout_style().text_style()
                != next.appearance.layout_style().text_style();
        let visual_changed = self.appearance != next.appearance || self.disabled != next.disabled;
        self.text.clone_from(&next.text);
        self.disabled = next.disabled;
        self.appearance = next.appearance.clone();
        label_dirty(layout_changed, visual_changed)
    }

    fn measure_label(
        &self,
        constraints: Constraints,
        font: &LabelFontVersion,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let text = self.text.as_deref().unwrap_or_default();
        if text.is_empty() {
            return Measured::exact(Bounds::default());
        }
        let engine = font.for_measure(ctx);
        let style = self.appearance.layout_style();
        measure_wrapped_text(&engine, text, style.text_style(), constraints.max_x())
    }

    fn visual(&self, ctx: &mut Context<'_>) -> TextVisual {
        let style = self.appearance.resolve(ctx, S::inherited);
        let mut text_style = style.text_style().clone();
        if self.disabled {
            text_style = text_style.color(style.disabled_text_color());
        }
        TextVisual::new(self.text.as_deref().unwrap_or_default()).style(text_style)
    }
}
