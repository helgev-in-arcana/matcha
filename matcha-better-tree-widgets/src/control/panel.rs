//! A header above an optional padded body, used by tabs and disclosures.

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{Children, LayoutEffect, MeasureChildren, TreeContext, View};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{EdgeInsets, sanitize_limit, sanitize_measured, sanitize_range};

const HEADER: u8 = 0;
const CONTENT: u8 = 1;

pub(super) fn declare(ctx: TreeContext<'_, u8>, header: &impl View, content: Option<&impl View>) {
    ctx.children(|children| {
        children.child_with(header, HEADER);
        if let Some(content) = content {
            children.child_with(content, CONTENT);
        }
    });
}

pub(super) fn measure(
    padding: EdgeInsets,
    constraints: Constraints,
    mut children: MeasureChildren<'_, u8>,
    ctx: &mut Context<'_>,
) -> Measured {
    let width = sanitize_range(constraints.x);
    let max_height = sanitize_limit(constraints.y[1]);
    let header_constraints = Constraints::new(width, [0.0, max_height], constraints.z);

    let mut header = Measured::default();
    let mut content = None;
    children.for_each(|&role, mut child| match role {
        HEADER => {
            header = child.measure(header_constraints, ctx);
        }
        CONTENT => {
            let remaining_height = (max_height - header.preferred.y).max(0.0);
            let outer = Constraints::new(width, [0.0, remaining_height], constraints.z);
            let inner = padding.deflate_constraints(outer);
            content = Some(padding.inflate_measured(child.measure(inner, ctx)));
        }
        _ => {}
    });

    let Some(content) = content else {
        return header;
    };

    // Both measurements are sanitized. Unbounded maxima propagate through max and addition.
    let stacked = |a: Bounds, b: Bounds| Bounds::new(a.x.max(b.x), a.y + b.y, a.z.max(b.z));
    sanitize_measured(
        stacked(header.min, content.min),
        stacked(header.preferred, content.preferred),
        stacked(header.max, content.max),
    )
}

pub(super) fn layout(
    padding: EdgeInsets,
    bounds: Bounds,
    mut children: Children<'_, u8>,
    ctx: &mut Context<'_>,
) -> LayoutEffect {
    let avail_w = bounds.x.max(0.0);
    let avail_h = bounds.y.max(0.0);
    let z_range = [0.0, bounds.z.max(0.0)];
    let header_constraints = Constraints::new([0.0, avail_w], [0.0, avail_h], z_range);

    let mut header_h = 0.0;
    children.for_each(|&role, mut child| match role {
        HEADER => {
            let hm = child.measure(header_constraints, ctx);
            header_h = hm.preferred.y.min(avail_h).max(0.0);
            child.layout(
                Position {
                    bounds: Bounds::new(avail_w, header_h, hm.preferred.z),
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        }
        CONTENT => {
            let rem_h = (avail_h - header_h).max(0.0);
            let inner = padding.deflate_bounds(Bounds::new(avail_w, rem_h, bounds.z));
            let affine = Matrix4::new_translation(&Vector3::new(
                padding.left(),
                header_h + padding.top(),
                padding.front(),
            ));
            child.layout(
                Position {
                    bounds: inner,
                    affine,
                },
                ctx,
            );
        }
        _ => {}
    });
    LayoutEffect::Unchanged
}
