//! Layout of a checkbox or switch and its optional text label.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{Children, LayoutEffect, MeasureChildren};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{deflate_range, sanitize_limit, sanitize_measured, sanitize_non_negative};

use super::style::resolve_axis_fit;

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
