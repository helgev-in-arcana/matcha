//! Visual divider control ([`Separator`] and [`SeparatorStyle`]).
//!
//! `Separator` renders a crisp horizontal or vertical rule that passively stretches
//! along its primary [`Axis`] (`min = 0`, `preferred = 0`, `max = UNBOUNDED`, matching
//! [`Scrollbar`](super::Scrollbar)) while occupying a fixed `thickness + 2 * margin`
//! cross-axis extent. Its retained `Widget` stays private behind [`View::build`].

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, Paint, View, Widget,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::unit_quad;

use crate::metrics::{Axis, AxisMeasured, sanitize_non_negative};
use crate::model::Color;
use crate::model::resources::{has_positive_xy, solid_texture};

use super::style::ControlPalette;

/// Visual styling descriptor for [`Separator`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeparatorStyle {
    /// Rule stroke thickness in logical pixels (default `1.0`).
    pub thickness: f32,
    /// Rule fill color.
    pub color: Color,
    /// Symmetric cross-axis margin around the rule in logical pixels (default `0.0`).
    pub margin: f32,
}

impl SeparatorStyle {
    /// Derives a [`SeparatorStyle`] from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            thickness: 1.0,
            color: palette.border,
            margin: 0.0,
        }
    }
}

impl Default for SeparatorStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

/// Horizontal or vertical visual divider rule.
///
/// Along its primary [`Axis`], `Separator` reports `min = 0`, `preferred = 0`,
/// `max = UNBOUNDED` so it stretches across containers with `CrossAlign::Stretch`
/// (or explicit [`Length::FULL`](crate::metrics::Length::FULL) wrappers) without
/// inflating its parent's intrinsic size under finite constraints. Along its cross
/// axis, it requests an exact `thickness + 2.0 * margin` logical pixels.
#[derive(Debug, Clone, PartialEq)]
pub struct Separator {
    axis: Axis,
    style: SeparatorStyle,
    key: Option<u64>,
    label: Option<String>,
}

impl Separator {
    /// Creates a `Separator` running along `axis`.
    #[must_use]
    pub fn new(axis: Axis) -> Self {
        Self {
            axis,
            style: SeparatorStyle::default(),
            key: None,
            label: None,
        }
    }

    /// Creates a horizontal `Separator` stretching across available width.
    #[must_use]
    pub fn horizontal() -> Self {
        Self::new(Axis::Horizontal)
    }

    /// Creates a vertical `Separator` stretching across available height.
    #[must_use]
    pub fn vertical() -> Self {
        Self::new(Axis::Vertical)
    }

    /// Replaces the [`SeparatorStyle`].
    #[must_use]
    pub fn style(mut self, style: SeparatorStyle) -> Self {
        self.style = style;
        self
    }

    /// Applies a [`SeparatorStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(SeparatorStyle::from_palette(palette))
    }

    /// Sets the rule thickness in logical pixels (sanitized to finite non-negative).
    #[must_use]
    pub fn thickness(mut self, thickness: f32) -> Self {
        self.style.thickness = sanitize_non_negative(thickness);
        self
    }

    /// Sets the rule [`Color`].
    #[must_use]
    pub const fn color(mut self, color: Color) -> Self {
        self.style.color = color;
        self
    }

    /// Sets symmetric cross-axis margin in logical pixels (sanitized to finite non-negative).
    #[must_use]
    pub fn margin(mut self, margin: f32) -> Self {
        self.style.margin = sanitize_non_negative(margin);
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl View for Separator {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SeparatorWidget {
            axis: self.axis,
            thickness: sanitize_non_negative(self.style.thickness),
            margin: sanitize_non_negative(self.style.margin),
            color: self.style.color,
        }
    }
}

struct SeparatorWidget {
    axis: Axis,
    thickness: f32,
    margin: f32,
    color: Color,
}

impl Widget for SeparatorWidget {
    type V = Separator;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let thickness = sanitize_non_negative(view.style.thickness);
        let margin = sanitize_non_negative(view.style.margin);
        let layout_changed =
            self.axis != view.axis || self.thickness != thickness || self.margin != margin;
        let render_changed = layout_changed || self.color != view.style.color;

        self.axis = view.axis;
        self.thickness = thickness;
        self.margin = margin;
        self.color = view.style.color;

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let main = AxisMeasured::new(0.0, 0.0, Constraints::UNBOUNDED);
        let cross = AxisMeasured::exact(self.thickness + 2.0 * self.margin);
        self.axis.measured(main, cross, AxisMeasured::exact(0.0))
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) || self.thickness <= 0.0 || self.color.is_transparent() {
            return draw;
        }

        let (x, y, w, h) = match self.axis {
            Axis::Horizontal => {
                let h = self.thickness.min(bounds.y);
                let y = ((bounds.y - h) * 0.5).max(0.0);
                (0.0, y, bounds.x, h)
            }
            Axis::Vertical => {
                let w = self.thickness.min(bounds.x);
                let x = ((bounds.x - w) * 0.5).max(0.0);
                (x, 0.0, w, bounds.y)
            }
        };

        if w <= 0.0 || h <= 0.0 {
            return draw;
        }

        let transform = Matrix4::new_translation(&Vector3::new(x, y, 0.0))
            * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0));
        draw.color.push(Paint {
            mesh: unit_quad(),
            texture: solid_texture(self.color, ctx),
            transform,
            opacity: 1.0,
            mask: None,
            reads_backdrop: false,
        });
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::marker::PhantomData;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;

    struct MeasureProbe<V: View> {
        constraints: Constraints,
        observed: Arc<Mutex<Option<Measured>>>,
        child: V,
    }

    impl<V: View> View for MeasureProbe<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureProbeWidget::<V> {
                constraints: self.constraints,
                observed: Arc::clone(&self.observed),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureProbeWidget<V: View> {
        constraints: Constraints,
        observed: Arc<Mutex<Option<Measured>>>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.constraints = view.constraints;
            Dirty::LAYOUT
        }

        fn measure(
            &self,
            _: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(self.constraints, ctx);
            });
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            children.for_each(|_, mut child| {
                let m = child.measure(self.constraints, ctx);
                *self.observed.lock().expect("probe lock") = Some(m);
                child.layout(
                    Position {
                        bounds,
                        affine: Matrix4::identity(),
                    },
                    ctx,
                );
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    #[test]
    fn horizontal_and_vertical_separators_measure_and_render() {
        let observed = Arc::new(Mutex::new(None));
        let sep = Separator::horizontal()
            .thickness(2.0)
            .margin(6.0)
            .key(11)
            .label("h-sep");
        assert_eq!(View::key(&sep), Some(11));
        assert_eq!(View::label(&sep), Some("h-sep"));

        let probe = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(240.0, 100.0)),
            observed: Arc::clone(&observed),
            child: sep,
        };

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&probe, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(240.0, 14.0), env, &mut services);

        let m = observed.lock().expect("probe lock").expect("measured");
        assert_eq!(m.min, Bounds::xy(0.0, 14.0));
        assert_eq!(m.preferred, Bounds::xy(0.0, 14.0));
        assert_eq!(m.max, Bounds::new(Constraints::UNBOUNDED, 14.0, 0.0));

        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert_eq!(scene.phases[0].objects.len(), 1);

        // Vertical separator passively stretches height and fixes width = thickness + 2*margin.
        let v_observed = Arc::new(Mutex::new(None));
        let v_probe = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(100.0, 180.0)),
            observed: Arc::clone(&v_observed),
            child: Separator::vertical()
                .palette(&ControlPalette::light())
                .thickness(1.0)
                .margin(4.0),
        };
        let mut v_tree = Tree::new();
        v_tree.update(&v_probe, env, &mut services);
        let _ = poll::poll(&mut v_tree, env, &mut services);
        layout::layout(&mut v_tree, Bounds::xy(9.0, 180.0), env, &mut services);

        let vm = v_observed.lock().expect("probe lock").expect("measured");
        assert_eq!(vm.min, Bounds::xy(9.0, 0.0));
        assert_eq!(vm.preferred, Bounds::xy(9.0, 0.0));
        assert_eq!(vm.max, Bounds::new(9.0, Constraints::UNBOUNDED, 0.0));
    }

    #[test]
    fn vertical_separator_in_stretched_row_inside_column_does_not_inflate_row_height() {
        use crate::layout::{Empty, LayoutExt, column, row};
        use crate::metrics::CrossAlign;

        let row_with_sep = row()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .expand(Empty::new().sized_px(100.0, 80.0), 1.0)
            .child(Separator::vertical().thickness(1.0).margin(2.0))
            .expand(Empty::new().sized_px(100.0, 60.0), 1.0);

        let observed_row = Arc::new(Mutex::new(None));
        let probed_row = MeasureProbe {
            constraints: Constraints::from_max_bounds(Bounds::xy(300.0, 1000.0)),
            observed: Arc::clone(&observed_row),
            child: row_with_sep,
        };

        // Sibling column has plenty of height (1000px); Flex::layout re-measures children
        // under finite `[0.0, available_main]`, which must NOT inflate the row via Separator.
        let page = column()
            .cross_align(CrossAlign::Stretch)
            .child(probed_row)
            .child(Empty::new().sized_px(300.0, 800.0));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&page, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(300.0, 1000.0), env, &mut services);

        let row_m = observed_row.lock().expect("probe lock").expect("measured");
        assert_eq!(row_m.preferred.y, 80.0);
    }

    #[test]
    fn transparent_or_zero_thickness_separator_emits_no_paint() {
        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();

        let view = Separator::horizontal().thickness(0.0);
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 10.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene.phases[0].objects.is_empty());

        let transparent = Separator::horizontal().color(Color::TRANSPARENT);
        tree.update(&transparent, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(100.0, 10.0), env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene.phases[0].objects.is_empty());
    }
}
