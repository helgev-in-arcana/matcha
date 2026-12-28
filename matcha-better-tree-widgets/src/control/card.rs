//! Styled rounded surface container with padding ([`Card`] and [`CardStyle`]).
//!
//! `Card` combines inner [`EdgeInsets`] padding with a rounded background and optional
//! border in a single lightweight retained `Widget`.

use std::marker::PhantomData;

use matcha_better_tree::context::Context;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::widget::{
    Children, Dirty, Draw, LayoutEffect, MeasureChildren, MouseRay, TreeContext, View, Widget,
    WidgetInput, WidgetRender,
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

#[derive(Debug, Clone, Copy, PartialEq)]
enum CardAppearance {
    Inherited {
        background: Option<Color>,
        radius: CornerRadius,
        padding: EdgeInsets,
    },
    Explicit(CardStyle),
}

impl CardAppearance {
    #[inline]
    #[must_use]
    const fn padding(&self) -> EdgeInsets {
        match self {
            Self::Inherited { padding, .. } => *padding,
            Self::Explicit(style) => style.padding,
        }
    }

    #[inline]
    #[must_use]
    const fn radius(&self) -> CornerRadius {
        match self {
            Self::Inherited { radius, .. } => *radius,
            Self::Explicit(style) => style.radius,
        }
    }

    #[must_use]
    fn resolve_render(&self, ctx: &mut Context<'_>) -> CardStyle {
        match self {
            Self::Explicit(style) => *style,
            Self::Inherited {
                background,
                radius,
                padding,
            } => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                let mut style = CardStyle::from_palette(&palette);
                if let Some(bg) = background {
                    style.background = *bg;
                }
                style.radius = *radius;
                style.padding = *padding;
                style
            }
        }
    }
}

/// Padded rounded container grouping related controls or content.
#[derive(Debug, Clone, PartialEq)]
pub struct Card<V: View> {
    child: V,
    appearance: CardAppearance,
    key: Option<u64>,
    label: Option<String>,
}

impl<V: View> Card<V> {
    /// Creates a `Card` wrapping `child`, inheriting [`ControlPalette`] from the nearest
    /// ancestor [`Provide`](matcha_better_tree::provide::Provide) or falling back to dark.
    #[must_use]
    pub fn new(child: V) -> Self {
        Self {
            child,
            appearance: CardAppearance::Inherited {
                background: None,
                radius: CornerRadius::all(10.0),
                padding: EdgeInsets::all(16.0),
            },
            key: None,
            label: None,
        }
    }

    /// Replaces the [`CardStyle`].
    #[must_use]
    pub fn style(mut self, style: CardStyle) -> Self {
        self.appearance = CardAppearance::Explicit(style);
        self
    }

    /// Applies colors from `palette` while preserving the default card radii and padding.
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        self.appearance = CardAppearance::Explicit(CardStyle::from_palette(palette));
        self
    }

    /// Sets the inner content [`EdgeInsets`].
    #[must_use]
    pub fn padding(mut self, padding: EdgeInsets) -> Self {
        match &mut self.appearance {
            CardAppearance::Inherited { padding: slot, .. } => *slot = padding,
            CardAppearance::Explicit(style) => style.padding = padding,
        }
        self
    }

    /// Sets the card fill [`Color`].
    #[must_use]
    pub const fn background(mut self, background: Color) -> Self {
        match &mut self.appearance {
            CardAppearance::Inherited {
                background: slot, ..
            } => *slot = Some(background),
            CardAppearance::Explicit(style) => style.background = background,
        }
        self
    }

    /// Sets uniform corner radius in logical pixels.
    #[must_use]
    pub fn radius(mut self, radius: f32) -> Self {
        let corners = CornerRadius::all(radius);
        match &mut self.appearance {
            CardAppearance::Inherited { radius: slot, .. } => *slot = corners,
            CardAppearance::Explicit(style) => style.radius = corners,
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

impl<V: View> View for Card<V> {
    type W = CardWidget<V>;
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            let layout_changed = widget.appearance.padding() != self.appearance.padding();
            let render_changed = widget.appearance != self.appearance;

            widget.appearance = self.appearance;

            let mut dirty = Dirty::empty();
            if layout_changed {
                dirty |= Dirty::LAYOUT;
            }
            if render_changed {
                dirty |= Dirty::RENDER;
            }
            (widget, dirty)
        } else {
            (
                Box::new(CardWidget::<V> {
                    appearance: self.appearance,
                    _marker: PhantomData,
                }),
                Dirty::empty(),
            )
        };
        ctx.children(|children| children.child(&self.child));
        (widget, dirty)
    }
}

pub struct CardWidget<V: View> {
    appearance: CardAppearance,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> CardWidget<V> {
    fn surface_shape(style: CardStyle) -> ShapeStyle {
        let mut shape = ShapeStyle::rounded_corners(style.radius).fill(style.background);
        let bw = sanitize_non_negative(style.border_width);
        if bw > 0.0 && !style.border_color.is_transparent() {
            shape = shape.stroke(bw, style.border_color);
        }
        shape
    }
}

impl<V: View> Widget for CardWidget<V> {
    type V = Card<V>;

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let padding = self.appearance.padding();
        let inner = padding.deflate_constraints(constraints);
        let mut child_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(inner, ctx);
            if child_m.is_none() {
                child_m = Some(m);
            }
        });
        padding.inflate_measured(child_m.unwrap_or_default())
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let padding = self.appearance.padding();
        let inner = padding.deflate_bounds(bounds);
        let affine = Matrix4::new_translation(&Vector3::new(
            padding.left(),
            padding.top(),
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
}

impl<V: View> WidgetInput for CardWidget<V> {
    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        ShapeStyle::rounded_corners(self.appearance.radius()).hit_test(bounds, ray, ctx)
    }
}

impl<V: View> WidgetRender for CardWidget<V> {
    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let style = self.appearance.resolve_render(ctx);
        let mut draw = Draw::default();
        Self::surface_shape(style).paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::env::FrameEnv;

    #[derive(Clone)]
    struct FixedLeaf {
        size: Bounds,
        laid_out: Arc<Mutex<Vec<Bounds>>>,
    }

    impl View for FixedLeaf {
        type W = Self;
        type ChildData = ();

        fn apply(&self, widget: Option<Box<Self::W>>, _: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
            if let Some(mut widget) = widget {
                widget.size = self.size;
                (widget, Dirty::empty())
            } else {
                (Box::new(self.clone()), Dirty::empty())
            }
        }
    }

    impl Widget for FixedLeaf {
        type V = Self;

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
    }

    impl WidgetInput for FixedLeaf {}

    impl WidgetRender for FixedLeaf {}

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
        let mut ui = StandaloneUi::new();
        ui.update(&card, env);
        let _ = ui.poll(env);
        ui.layout(Bounds::xy(140.0, 74.0), env);

        assert_eq!(*laid_out.lock().expect("lock"), vec![Bounds::xy(100.0, 50.0)]);

        let scene = ui.render(env).expect("render");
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

    #[test]
    fn card_inherits_palette_switches_live_shadows_and_respects_explicit_overrides() {
        use matcha_better_tree::provide::Provide;

        let leaf = FixedLeaf {
            size: Bounds::xy(80.0, 40.0),
            laid_out: Arc::new(Mutex::new(Vec::new())),
        };
        let env = FrameEnv::default();
        let bounds = Bounds::xy(120.0, 80.0);

        let mut borderless = ControlPalette::light();
        borderless.border = Color::TRANSPARENT;

        // 1. Inherited Card (with non-color overrides) updates live when Provide switches Dark -> Light.
        let card = Card::new(leaf.clone())
            .padding(EdgeInsets::all(12.0))
            .radius(6.0);
        let mut ui = StandaloneUi::new();
        ui.update(&Provide::new(ControlPalette::dark(), card.clone()), env);
        let _ = ui.poll(env);
        ui.layout(bounds, env);
        let dark_scene = ui.render(env).expect("dark");
        assert_eq!(dark_scene.phases[0].objects.len(), 2);

        // Equal Provide preserves cached Draw.
        ui.update(&Provide::new(ControlPalette::dark(), card.clone()), env);
        let _ = ui.poll(env);
        let dark_same = ui.render(env).expect("dark same");
        assert_eq!(
            dark_scene.phases[0].objects[0].texture,
            dark_same.phases[0].objects[0].texture
        );

        // Distinct Provide selectively invalidates and re-renders.
        ui.update(&Provide::new(ControlPalette::light(), card.clone()), env);
        let _ = ui.poll(env);
        let light_scene = ui.render(env).expect("light");
        assert_ne!(
            dark_scene.phases[0].objects[0].texture,
            light_scene.phases[0].objects[0].texture
        );

        // Transparent border in provided palette removes border paint object (proving actual color read).
        ui.update(&Provide::new(borderless, card), env);
        let _ = ui.poll(env);
        let borderless_scene = ui.render(env).expect("borderless");
        assert_eq!(borderless_scene.phases[0].objects.len(), 1);

        // 2. Subtree shadowing: inner Provide shadows outer Provide (outer changes do not invalidate).
        let shadow_card = Card::new(leaf.clone());
        let mut shadow_ui = StandaloneUi::new();
        shadow_ui.update(
            &Provide::new(
                ControlPalette::dark(),
                Provide::new(borderless, shadow_card.clone()),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        shadow_ui.layout(bounds, env);
        let shadow_1 = shadow_ui.render(env).expect("shadow 1");
        assert_eq!(shadow_1.phases[0].objects.len(), 1);

        shadow_ui.update(
            &Provide::new(
                ControlPalette::light(),
                Provide::new(borderless, shadow_card),
            ),
            env,
        );
        let _ = shadow_ui.poll(env);
        let shadow_2 = shadow_ui.render(env).expect("shadow 2");
        assert_eq!(
            shadow_1.phases[0].objects[0].texture,
            shadow_2.phases[0].objects[0].texture
        );

        // 3. Explicit .palette(&dark) ignores ancestor Provide switches (never calls ctx.inherited).
        let explicit = Card::new(leaf.clone()).palette(&ControlPalette::dark());
        let mut exp_ui = StandaloneUi::new();
        exp_ui.update(&Provide::new(ControlPalette::dark(), explicit.clone()), env);
        let _ = exp_ui.poll(env);
        exp_ui.layout(bounds, env);
        let exp_dark = exp_ui.render(env).expect("exp dark");

        exp_ui.update(&Provide::new(borderless, explicit), env);
        let _ = exp_ui.poll(env);
        let exp_after = exp_ui.render(env).expect("exp after");
        assert_eq!(exp_after.phases[0].objects.len(), 2);
        assert_eq!(
            exp_dark.phases[0].objects[0].texture,
            exp_after.phases[0].objects[0].texture
        );

        // 4. Explicit .style(...) also ignores ancestor Provide.
        let custom_style = CardStyle::from_palette(&ControlPalette::dark());
        let styled = Card::new(leaf).style(custom_style);
        let mut style_ui = StandaloneUi::new();
        style_ui.update(&Provide::new(ControlPalette::dark(), styled.clone()), env);
        let _ = style_ui.poll(env);
        style_ui.layout(bounds, env);
        let styled_1 = style_ui.render(env).expect("styled 1");

        style_ui.update(&Provide::new(borderless, styled), env);
        let _ = style_ui.poll(env);
        let styled_2 = style_ui.render(env).expect("styled 2");
        assert_eq!(styled_2.phases[0].objects.len(), 2);
        assert_eq!(
            styled_1.phases[0].objects[0].texture,
            styled_2.phases[0].objects[0].texture
        );
    }
}
