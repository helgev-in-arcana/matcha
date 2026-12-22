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

#[derive(Debug, Clone, Copy, PartialEq)]
enum SeparatorAppearance {
    Inherited { thickness: f32, margin: f32 },
    Explicit(SeparatorStyle),
}

impl SeparatorAppearance {
    #[inline]
    #[must_use]
    const fn thickness(&self) -> f32 {
        match self {
            Self::Inherited { thickness, .. } => *thickness,
            Self::Explicit(style) => style.thickness,
        }
    }

    #[inline]
    #[must_use]
    const fn margin(&self) -> f32 {
        match self {
            Self::Inherited { margin, .. } => *margin,
            Self::Explicit(style) => style.margin,
        }
    }

    #[inline]
    #[must_use]
    const fn explicit_color(&self) -> Option<Color> {
        match self {
            Self::Inherited { .. } => None,
            Self::Explicit(style) => Some(style.color),
        }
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
    appearance: SeparatorAppearance,
    key: Option<u64>,
    label: Option<String>,
}

impl Separator {
    /// Creates a `Separator` running along `axis`.
    #[must_use]
    pub fn new(axis: Axis) -> Self {
        Self {
            axis,
            appearance: SeparatorAppearance::Inherited {
                thickness: 1.0,
                margin: 0.0,
            },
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
        self.appearance = SeparatorAppearance::Explicit(style);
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
        let thickness = sanitize_non_negative(thickness);
        match &mut self.appearance {
            SeparatorAppearance::Inherited {
                thickness: slot, ..
            } => *slot = thickness,
            SeparatorAppearance::Explicit(style) => style.thickness = thickness,
        }
        self
    }

    /// Sets the rule [`Color`].
    #[must_use]
    pub const fn color(mut self, color: Color) -> Self {
        self.appearance = match self.appearance {
            SeparatorAppearance::Inherited { thickness, margin } => {
                SeparatorAppearance::Explicit(SeparatorStyle {
                    thickness,
                    color,
                    margin,
                })
            }
            SeparatorAppearance::Explicit(mut style) => {
                style.color = color;
                SeparatorAppearance::Explicit(style)
            }
        };
        self
    }

    /// Sets symmetric cross-axis margin in logical pixels (sanitized to finite non-negative).
    #[must_use]
    pub fn margin(mut self, margin: f32) -> Self {
        let margin = sanitize_non_negative(margin);
        match &mut self.appearance {
            SeparatorAppearance::Inherited { margin: slot, .. } => *slot = margin,
            SeparatorAppearance::Explicit(style) => style.margin = margin,
        }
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
            thickness: sanitize_non_negative(self.appearance.thickness()),
            margin: sanitize_non_negative(self.appearance.margin()),
            explicit_color: self.appearance.explicit_color(),
        }
    }
}

struct SeparatorWidget {
    axis: Axis,
    thickness: f32,
    margin: f32,
    explicit_color: Option<Color>,
}

impl Widget for SeparatorWidget {
    type V = Separator;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let thickness = sanitize_non_negative(view.appearance.thickness());
        let margin = sanitize_non_negative(view.appearance.margin());
        let explicit_color = view.appearance.explicit_color();
        let layout_changed =
            self.axis != view.axis || self.thickness != thickness || self.margin != margin;
        let render_changed = layout_changed || self.explicit_color != explicit_color;

        self.axis = view.axis;
        self.thickness = thickness;
        self.margin = margin;
        self.explicit_color = explicit_color;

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
        if !has_positive_xy(bounds) || self.thickness <= 0.0 {
            return draw;
        }
        let color = match self.explicit_color {
            Some(color) => color,
            None => ctx
                .inherited::<ControlPalette>()
                .map_or_else(|| ControlPalette::default().border, |p| p.border),
        };
        if color.is_transparent() {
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
            texture: solid_texture(color, ctx),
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

    #[test]
    fn separator_inherits_palette_switches_live_shadows_and_respects_overrides() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default();
        let mut services = Services::new();
        let bounds = Bounds::xy(100.0, 10.0);

        let mut hidden_palette = ControlPalette::light();
        hidden_palette.border = Color::TRANSPARENT;

        // Inherited separator with thickness/margin overrides switches live Dark -> Light.
        let sep = Separator::horizontal().thickness(2.0).margin(4.0);
        let mut tree = Tree::new();
        tree.update(&Provide::new(ControlPalette::dark(), sep.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let dark_scene = render::render(&mut tree, env, &mut services).expect("dark");
        assert_eq!(dark_scene.phases[0].objects.len(), 1);

        tree.update(&Provide::new(ControlPalette::light(), sep.clone()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        tree.update(&Provide::new(hidden_palette, sep), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let hidden_scene = render::render(&mut tree, env, &mut services).expect("hidden");
        assert!(hidden_scene.phases[0].objects.is_empty());

        // Subtree shadowing: inner Provide overrides outer Provide and prunes outer changes.
        let shadow_sep = Separator::horizontal();
        let mut shadow_tree = Tree::new();
        shadow_tree.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(hidden_palette, shadow_sep.clone()),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        layout::layout(&mut shadow_tree, bounds, env, &mut services);
        let shadow_1 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 1");
        assert!(shadow_1.phases[0].objects.is_empty());

        shadow_tree.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(hidden_palette, shadow_sep),
            ),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut shadow_tree, env, &mut services);
        let shadow_2 = render::render(&mut shadow_tree, env, &mut services).expect("shadow 2");
        assert!(shadow_2.phases[0].objects.is_empty());

        // Explicit .palette(&dark) ignores Provide switches.
        let explicit = Separator::horizontal().palette(&ControlPalette::dark());
        let mut exp_tree = Tree::new();
        exp_tree.update(
            &Provide::new(ControlPalette::dark(), explicit.clone()),
            env,
            &mut services,
        );
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        layout::layout(&mut exp_tree, bounds, env, &mut services);
        let exp_dark = render::render(&mut exp_tree, env, &mut services).expect("exp dark");
        exp_tree.update(&Provide::new(hidden_palette, explicit), env, &mut services);
        let _ = poll::poll(&mut exp_tree, env, &mut services);
        let exp_light = render::render(&mut exp_tree, env, &mut services).expect("exp light");
        assert_eq!(exp_light.phases[0].objects.len(), 1);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_light.phases[0].objects[0].texture
        );
    }
}
