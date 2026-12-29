//! Solid, non-overlapping icon meshes used by the standard controls.
use std::f32::consts::FRAC_1_SQRT_2;

use matcha_better_tree::context::Context;
use matcha_better_tree::widget::Paint;
use nalgebra::Matrix4;
use render_interface::Vertex;

use crate::model::Color;
use crate::model::resources::{mesh_from_triangles, solid_texture};

fn icon_paint(
    vertices: Vec<Vertex>,
    indices: Vec<u32>,
    bounds: [[f32; 3]; 2],
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    let mesh = mesh_from_triangles(vertices, indices, Some(bounds), true)?;
    Some(Paint {
        mesh,
        texture: solid_texture(color, ctx),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    })
}

fn box_icon(
    points: &[[f32; 2]],
    indices: Vec<u32>,
    origin: [f32; 2],
    box_size: f32,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    let vertices = points
        .iter()
        .map(|&[x, y]| Vertex {
            position: [x, y, 0.0],
            uv: [0.5, 0.5],
        })
        .collect();
    icon_paint(
        vertices,
        indices,
        [
            [origin[0], origin[1], 0.0],
            [origin[0] + box_size, origin[1] + box_size, 0.0],
        ],
        color,
        ctx,
    )
}

/// Tessellates a crisp, strictly non-overlapping 12-vertex `×` cross centered at `center`.
pub(super) fn build_cross_paint(
    center: [f32; 2],
    arm_half_len: f32,
    half_stroke: f32,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !arm_half_len.is_finite()
        || !half_stroke.is_finite()
        || arm_half_len <= 0.0
        || half_stroke <= 0.0
    {
        return None;
    }
    let h = half_stroke.min(arm_half_len * 0.45);
    let r = arm_half_len.max(h * 1.5);

    // Axis-aligned `+` decomposed into 5 edge-sharing rectangles (zero overlap),
    // then rotated +45 degrees into an `×`.
    let local_pts = [
        [-h, -h], // 0: center TL
        [h, -h],  // 1: center TR
        [h, h],   // 2: center BR
        [-h, h],  // 3: center BL
        [-h, -r], // 4: top L
        [h, -r],  // 5: top R
        [r, -h],  // 6: right T
        [r, h],   // 7: right B
        [h, r],   // 8: bottom R
        [-h, r],  // 9: bottom L
        [-r, h],  // 10: left B
        [-r, -h], // 11: left T
    ];

    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    let vertices: Vec<Vertex> = local_pts
        .into_iter()
        .map(|[lx, ly]| {
            let x = center[0] + (lx - ly) * FRAC_1_SQRT_2;
            let y = center[1] + (lx + ly) * FRAC_1_SQRT_2;
            min_x = min_x.min(x);
            min_y = min_y.min(y);
            max_x = max_x.max(x);
            max_y = max_y.max(y);
            Vertex {
                position: [x, y, 0.0],
                uv: [0.5, 0.5],
            }
        })
        .collect();

    let indices = vec![
        0, 1, 2, 0, 2, 3, // center square
        4, 5, 1, 4, 1, 0, // top arm
        1, 6, 7, 1, 7, 2, // right arm
        3, 2, 8, 3, 8, 9, // bottom arm
        11, 0, 3, 11, 3, 10, // left arm
    ];

    icon_paint(
        vertices,
        indices,
        [[min_x, min_y, 0.0], [max_x, max_y, 0.0]],
        color,
        ctx,
    )
}

/// Two segments with a miter join, shared by checkmarks and disclosure arrows.
pub(super) fn build_mitered_polyline_paint(
    [p0, p1, p2]: [[f32; 2]; 3],
    half_w: f32,
    origin: [f32; 2],
    box_size: f32,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    let d1 = [p1[0] - p0[0], p1[1] - p0[1]];
    let len1 = d1[0].hypot(d1[1]);
    let d2 = [p2[0] - p1[0], p2[1] - p1[1]];
    let len2 = d2[0].hypot(d2[1]);
    if len1 <= 1e-4 || len2 <= 1e-4 {
        return None;
    }

    let t1 = [d1[0] / len1, d1[1] / len1];
    let t2 = [d2[0] / len2, d2[1] / len2];
    // Left-of-travel normals in Y-down screen space.
    let n1 = [t1[1], -t1[0]];
    let n2 = [t2[1], -t2[0]];

    let bis = [n1[0] + n2[0], n1[1] + n2[1]];
    let bis_len = bis[0].hypot(bis[1]);
    if bis_len <= 1e-4 {
        return None;
    }
    let bis_unit = [bis[0] / bis_len, bis[1] / bis_len];
    let cos_half = bis_unit[0] * n1[0] + bis_unit[1] * n1[1];
    if cos_half.abs() <= 1e-4 {
        return None;
    }
    let miter = half_w / cos_half;

    let pts = [
        [p0[0] + n1[0] * half_w, p0[1] + n1[1] * half_w],
        [p0[0] - n1[0] * half_w, p0[1] - n1[1] * half_w],
        [p1[0] + bis_unit[0] * miter, p1[1] + bis_unit[1] * miter],
        [p1[0] - bis_unit[0] * miter, p1[1] - bis_unit[1] * miter],
        [p2[0] + n2[0] * half_w, p2[1] + n2[1] * half_w],
        [p2[0] - n2[0] * half_w, p2[1] - n2[1] * half_w],
    ];

    box_icon(
        &pts,
        vec![0, 2, 3, 0, 3, 1, 2, 4, 5, 2, 5, 3],
        origin,
        box_size,
        color,
        ctx,
    )
}

/// Tessellates a crisp, non-overlapping geometric chevron triangle (`▸` closed / `▾` open)
/// inside a `box_size x box_size` square offset by `origin`.
pub(super) fn build_chevron_paint(
    box_size: f32,
    origin: [f32; 2],
    open: bool,
    color: Color,
    ctx: &mut Context<'_>,
) -> Option<Paint> {
    if !box_size.is_finite() || box_size <= 0.0 {
        return None;
    }
    let cx = origin[0] + box_size * 0.5;
    let cy = origin[1] + box_size * 0.5;
    let r = box_size * 0.44;

    // Clockwise winding in Y-down screen space; open is a +90 degree clockwise rotation of closed.
    let pts = if open {
        [
            [cx + r * 0.78, cy - r * 0.45],
            [cx, cy + r * 0.65],
            [cx - r * 0.78, cy - r * 0.45],
        ]
    } else {
        [
            [cx - r * 0.45, cy - r * 0.78],
            [cx + r * 0.65, cy],
            [cx - r * 0.45, cy + r * 0.78],
        ]
    };

    box_icon(&pts, vec![0, 1, 2], origin, box_size, color, ctx)
}
