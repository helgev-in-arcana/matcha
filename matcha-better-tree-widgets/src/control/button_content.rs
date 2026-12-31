//! A built-in single-line label or a custom child, centered inside a button.

use std::fmt;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{Children, Dirty, LayoutEffect, TreeContext, View};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::EdgeInsets;
use crate::model::{Color, FontWeight, TextAlign, TextStyle, TextVisual, TextWrap};

use super::label::{ControlLabel, LabelFontVersion, LabelWidget, label_dirty, measure_single_line};
use super::style::{control_text_style, resolve_axis_fit};

pub(super) trait ButtonLabelProps:
    Clone + PartialEq + fmt::Debug + utils::MaybeSendSync + 'static
{
    const DEBUG_NAME: &'static str;
    fn label_color(&self, ctx: &mut Context<'_>) -> Color;
}

#[derive(Debug, Clone)]
pub(super) enum ButtonContent<V, P: ButtonLabelProps> {
    Label(ButtonLabel<P>),
    Custom(V, P),
}

impl<V: View, P: ButtonLabelProps> ButtonContent<V, P> {
    pub fn props(&self) -> &P {
        match self {
            Self::Label(label) => &label.props,
            Self::Custom(_, props) => props,
        }
    }

    pub fn props_mut(&mut self) -> &mut P {
        match self {
            Self::Label(label) => &mut label.props,
            Self::Custom(_, props) => props,
        }
    }

    pub fn declare(&self, ctx: TreeContext<'_>) {
        ctx.children(|children| match self {
            Self::Label(label) => children.child(label),
            Self::Custom(child, _) => children.child(child),
        });
    }
}

#[derive(Clone)]
pub(super) struct ButtonLabel<P> {
    pub text: String,
    pub props: P,
}

impl<P: ButtonLabelProps> fmt::Debug for ButtonLabel<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct(P::DEBUG_NAME)
            .field("text", &self.text)
            .field("props", &self.props)
            .finish()
    }
}

fn button_text(color: Color) -> TextStyle {
    control_text_style(color).font_weight(FontWeight::MEDIUM)
}

impl<P: ButtonLabelProps> View for ButtonLabel<P> {
    type W = LabelWidget<Self>;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        LabelWidget::apply(self, widget, ctx)
    }
}

impl<P: ButtonLabelProps> ControlLabel for ButtonLabel<P> {
    fn update_label(&mut self, next: &Self) -> Dirty {
        let text_changed = self.text != next.text;
        let visual_changed = self.props != next.props;
        self.text.clone_from(&next.text);
        if visual_changed {
            self.props.clone_from(&next.props);
        }
        label_dirty(text_changed, visual_changed)
    }

    fn measure_label(
        &self,
        _constraints: Constraints,
        font: &LabelFontVersion,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if self.text.is_empty() {
            return Measured::exact(Bounds::default());
        }
        let engine = font.engine(ctx);
        let style = button_text(Color::WHITE);
        measure_single_line(&engine, &self.text, &style, TextAlign::Start)
    }

    fn visual(&self, ctx: &mut Context<'_>) -> TextVisual {
        let fg = self.props.label_color(ctx);
        TextVisual::new(self.text.clone())
            .style(button_text(fg))
            .wrap(TextWrap::NoWrap)
    }
}

/// A button fits each child to the padded area and centers it within that area.
pub(super) fn layout_button_content(
    padding: EdgeInsets,
    bounds: Bounds,
    mut children: Children<'_>,
    ctx: &mut Context<'_>,
) -> LayoutEffect {
    let inner = padding.deflate_bounds(bounds);
    children.for_each(|_, mut child| {
        let measured = child.measure(Constraints::from_max_bounds(inner), ctx);
        let width = resolve_axis_fit(inner.x, measured.min.x, measured.max.x);
        let height = resolve_axis_fit(inner.y, measured.min.y, measured.max.y);
        let x = padding.left() + (inner.x - width) * 0.5;
        let y = padding.top() + (inner.y - height) * 0.5;
        child.layout(
            Position {
                bounds: Bounds::new(width, height, measured.preferred.z),
                affine: Matrix4::new_translation(&Vector3::new(x, y, padding.front())),
            },
            ctx,
        );
    });
    LayoutEffect::Unchanged
}
