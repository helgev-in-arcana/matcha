//! Styled rounded surface container with padding ([`Card`] and [`CardStyle`]).
//!
//! `Card` combines inner [`EdgeInsets`] padding with a rounded background and optional
//! border in a single lightweight retained `Widget` hidden behind [`View::build`].

use std::marker::PhantomData;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, MouseRay, View, Widget,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{EdgeInsets, sanitize_non_negative};
use crate::model::{Color, CornerRadius, PaintSink, ShapeStyle, Visual};

use super::style::ControlPalette;

/// Visual and spacing descriptor for [`Card`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CardStyle {
    /// Card surface fill color.
    pub background: Color,
    /// Inner border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Inner border color.
    pub border_color: Color,
    /// Rounded corner radii (default `10.0` uniform).
    pub radius: CornerRadius,
    /// Inner content padding (default `16.0` uniform).
    pub padding: EdgeInsets,
}

impl CardStyle {
    /// Derives a [`CardStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface_subtle,
            border_width: 1.0,
            border_color: palette.border,
            radius: CornerRadius::all(10.0),
            padding: EdgeInsets::all(16.0),
        }
    }
}

impl Default for CardStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

/// Padded rounded container grouping related controls or content.
#[derive(Debug, Clone, PartialEq)]
pub struct Card<V: View> {
    child: V,
    style: CardStyle,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> Card<V> {
    /// Creates a `Card` wrapping `child` with the default dark [`CardStyle`].
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            child,
            style: CardStyle::default(),
            key: None,
            label: None,
        }
    }

    /// Replaces the [`CardStyle`].
    #[must_use]
    pub fn style(mut self, style: CardStyle) -> Self {
        self.style = style;
        self
    }

    /// Applies colors from `palette` while preserving the default card radii and padding.
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        self.style = CardStyle::from_palette(palette);
        self
    }

    /// Sets the inner content [`EdgeInsets`].
    #[must_use]
    pub fn padding(mut self, padding: EdgeInsets) -> Self {
        self.style.padding = padding;
        self
    }

    /// Sets the card fill [`Color`].
    #[must_use]
    pub const fn background(mut self, background: Color) -> Self {
        self.style.background = background;
        self
    }

    /// Sets uniform corner radius in logical pixels.
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        self.style.radius = CornerRadius::all(radius);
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

impl<V: View> View for Card<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        CardWidget::<V> {
            style: self.style,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct CardWidget<V: View> {
    style: CardStyle,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> CardWidget<V> {
    fn surface_shape(&self) -> ShapeStyle {
        let mut shape =
            ShapeStyle::rounded_corners(self.style.radius).fill(self.style.background);
        let bw = sanitize_non_negative(self.style.border_width);
        if bw > 0.0 && !self.style.border_color.is_transparent() {
            shape = shape.stroke(bw, self.style.border_color);
        }
        shape
    }
}

impl<V: View> Widget for CardWidget<V> {
    type V = Card<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let layout_changed = self.style.padding != view.style.padding;
        let render_changed = self.style.background != view.style.background
            || sanitize_non_negative(self.style.border_width)
                != sanitize_non_negative(view.style.border_width)
            || self.style.border_color != view.style.border_color
            || self.style.radius != view.style.radius;

        self.style = view.style;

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

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        ShapeStyle::rounded_corners(self.style.radius).hit_test(bounds, ray, ctx)
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let inner = self.style.padding.deflate_constraints(constraints);
        let mut child_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(inner, ctx);
            if child_m.is_none() {
                child_m = Some(m);
            }
        });
        self.style
            .padding
            .inflate_measured(child_m.unwrap_or_default())
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let inner = self.style.padding.deflate_bounds(bounds);
        let affine = Matrix4::new_translation(&Vector3::new(
            self.style.padding.left(),
            self.style.padding.top(),
            0.0,
        ));
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: inner,
                    affine,
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        self.surface_shape()
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;

    #[derive(Clone)]
    struct FixedLeaf {
        size: Bounds,
        laid_out: Arc<Mutex<Vec<Bounds>>>,
    }

    impl View for FixedLeaf {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for FixedLeaf {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.size = view.size;
            Dirty::empty()
        }

        fn measure(
            &self,
            _: Constraints,
            _: MeasureChildren<'_, ()>,
            _: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _: Children<'_, ()>,
            _: &mut Context<'_>,
        ) -> LayoutEffect {
            self.laid_out.lock().expect("lock").push(bounds);
            LayoutEffect::Unchanged
        }

        fn render(&self, _: Bounds, _: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    #[test]
    fn card_inflates_padding_places_child_and_renders_surface_and_border() {
        let laid_out = Arc::new(Mutex::new(Vec::new()));
        let card = Card::new(FixedLeaf {
            size: Bounds::xy(100.0, 50.0),
            laid_out: Arc::clone(&laid_out),
        })
        .padding(EdgeInsets::symmetric(20.0, 12.0))
        .background(Color::from_hex(0x20_25_35))
        .radius(12.0)
        .key(7)
        .label("profile-card");

        assert_eq!(View::key(&card), Some(7));
        assert_eq!(View::label(&card), Some("profile-card"));

        let env = FrameEnv::default();
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&card, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(140.0, 74.0), env, &mut services);

        assert_eq!(*laid_out.lock().expect("lock"), vec![Bounds::xy(100.0, 50.0)]);

        let scene = render::render(&mut tree, env, &mut services).expect("render");
        // Fill + border = 2 paint objects.
        assert_eq!(scene.phases[0].objects.len(), 2);
    }

    #[test]
    fn card_style_from_palette_reflects_light_and_dark_palettes() {
        let dark = CardStyle::from_palette(&ControlPalette::dark());
        let light = CardStyle::from_palette(&ControlPalette::light());
        assert_eq!(CardStyle::default(), dark);
        assert_ne!(dark.background, light.background);
        assert_ne!(dark.border_color, light.border_color);
        assert_eq!(dark.padding, EdgeInsets::all(16.0));
        assert_eq!(dark.radius, CornerRadius::all(10.0));
    }
}
