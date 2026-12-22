//! Controlled anchored popover overlay control ([`Popover`] and [`PopoverStyle`]).
//!
//! `Popover` wraps a `trigger` [`View`] and, while `open` is `true`, mounts a styled panel
//! containing `content` in [`Layer::Overlay`](matcha_better_tree::layer::Layer::Overlay)
//! positioned relative to `trigger` via [`Anchored`]. Clicking outside the panel (when
//! [`Popover::dismiss_on_outside_click`] is enabled) or pressing unmodified `Escape` (when
//! [`Popover::dismiss_on_escape`] is enabled) invokes [`Popover::on_dismiss`]. Retained
//! `Widget` types remain private behind [`View::build`].

use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::layer::Overlay;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, DeviceEvent, Dirty, Draw, FocusPolicy, FocusScope, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, PointerCapture, Propagation, View, Widget,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::SharedCallback;
use crate::layout::{AnchorPlacement, Anchored};
use crate::metrics::{
    sanitize_bounds, sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, PaintSink, ShapeStyle, Visual};

use super::style::ControlPalette;

/// Visual, spacing, and positioning descriptor for [`Popover`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PopoverStyle {
    /// Popover panel surface fill color.
    pub surface_color: Color,
    /// Popover panel border stroke color.
    pub border_color: Color,
    /// Popover panel border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Uniform corner radius in logical pixels (default `8.0`).
    pub radius: f32,
    /// Uniform inner panel padding in logical pixels (default `12.0`).
    pub padding: f32,
    /// Gap between the trigger anchor and popover panel in logical pixels (default `6.0`).
    pub offset: f32,
    /// Minimum inset from viewport edges in logical pixels (default `8.0`).
    pub viewport_margin: f32,
    /// Maximum popover panel width in logical pixels (default `320.0`).
    pub max_width: f32,
}

impl PopoverStyle {
    /// Derives a [`PopoverStyle`] from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            surface_color: palette.surface,
            border_color: palette.border_strong,
            border_width: 1.0,
            radius: 8.0,
            padding: 12.0,
            offset: 6.0,
            viewport_margin: 8.0,
            max_width: 320.0,
        }
    }
}

impl Default for PopoverStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Clone)]
struct PopoverConfig {
    placement: AnchorPlacement,
    match_anchor_width: bool,
    dismiss_on_outside_click: bool,
    dismiss_on_escape: bool,
    trap_focus: bool,
    on_dismiss: Option<SharedCallback<()>>,
    style: PopoverStyle,
    explicit_palette: bool,
}

impl Default for PopoverConfig {
    fn default() -> Self {
        Self {
            placement: AnchorPlacement::BottomStart,
            match_anchor_width: false,
            dismiss_on_outside_click: true,
            dismiss_on_escape: true,
            trap_focus: true,
            on_dismiss: None,
            style: PopoverStyle::default(),
            explicit_palette: false,
        }
    }
}

#[must_use]
const fn apply_popover_palette(base: PopoverStyle, palette: &ControlPalette) -> PopoverStyle {
    let themed = PopoverStyle::from_palette(palette);
    PopoverStyle {
        surface_color: themed.surface_color,
        border_color: themed.border_color,
        ..base
    }
}

/// Controlled floating popover panel anchored to `trigger`.
///
/// The caller owns the authoritative `open` flag. When `open` is `false`, only `trigger`
/// is declared and zero overlay nodes are mounted. When `open` is `true`, `content` is
/// presented inside a styled panel anchored to `trigger` in the window-global [`Overlay`]
/// layer with optional outside-click light-dismiss and `Escape` dismissal.
pub struct Popover<T: View, C: View> {
    open: bool,
    trigger: T,
    pending_content: Mutex<Option<C>>,
    overlay: OnceLock<Overlay<PopoverBackdrop<C>>>,
    config: PopoverConfig,
    key: Option<u64>,
    label: Option<String>,
}

impl<T: View, C: View> fmt::Debug for Popover<T, C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Popover")
            .field("open", &self.open)
            .field("placement", &self.config.placement)
            .field("match_anchor_width", &self.config.match_anchor_width)
            .field(
                "dismiss_on_outside_click",
                &self.config.dismiss_on_outside_click,
            )
            .field("dismiss_on_escape", &self.config.dismiss_on_escape)
            .field("trap_focus", &self.config.trap_focus)
            .field("has_on_dismiss", &self.config.on_dismiss.is_some())
            .field("style", &self.config.style)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<T: View, C: View> Popover<T, C> {
    /// Creates a controlled `Popover` anchored to `trigger` with default placement
    /// (`AnchorPlacement::BottomStart`), outside-click light-dismiss enabled, and `Escape`
    /// dismissal enabled.
    #[must_use]
    pub fn new(open: bool, trigger: T, content: C) -> Self {
        Self {
            open,
            trigger,
            pending_content: Mutex::new(Some(content)),
            overlay: OnceLock::new(),
            config: PopoverConfig::default(),
            key: None,
            label: None,
        }
    }

    /// Sets the preferred [`AnchorPlacement`] relative to `trigger` (default `AnchorPlacement::BottomStart`).
    #[must_use]
    pub fn placement(mut self, placement: AnchorPlacement) -> Self {
        self.config.placement = placement;
        self
    }

    /// When enabled, sets the popover's minimum width to match the trigger anchor's width (default `false`).
    #[must_use]
    pub fn match_anchor_width(mut self, match_width: bool) -> Self {
        self.config.match_anchor_width = match_width;
        self
    }

    /// Controls whether primary clicks outside the popover panel invoke [`Self::on_dismiss`]
    /// and block clicks from passing through to the default layer (default `true`).
    #[must_use]
    pub fn dismiss_on_outside_click(mut self, dismiss: bool) -> Self {
        self.config.dismiss_on_outside_click = dismiss;
        self
    }

    /// Controls whether pressing unmodified `Escape` invokes [`Self::on_dismiss`] (default `true`).
    #[must_use]
    pub fn dismiss_on_escape(mut self, dismiss: bool) -> Self {
        self.config.dismiss_on_escape = dismiss;
        self
    }

    /// Controls whether `Tab` / `Shift+Tab` traversal is trapped within the open popover
    /// (default `true`). Prior focus is still restored on close when focus remains inside.
    #[must_use]
    pub fn trap_focus(mut self, trap: bool) -> Self {
        self.config.trap_focus = trap;
        self
    }

    /// Registers a callback invoked when the user requests to close the popover.
    #[must_use]
    pub fn on_dismiss(mut self, handler: impl Fn() + utils::MaybeSendSync + 'static) -> Self {
        self.config.on_dismiss = Some(Arc::new(move |()| handler()));
        self
    }

    /// Applies color tokens from `palette` while preserving custom sizing and spacing overrides.
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        self.config.style = apply_popover_palette(self.config.style, palette);
        self.config.explicit_palette = true;
        self
    }

    /// Replaces the full [`PopoverStyle`].
    #[must_use]
    pub fn style(mut self, style: PopoverStyle) -> Self {
        self.config.style = style;
        self.config.explicit_palette = true;
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub fn with_key(mut self, key: u64) -> Self {
        self.key = Some(key);
        self
    }

    /// Assigns a diagnostic label for this node.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }
}

impl<T: View, C: View> View for Popover<T, C> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        PopoverWidget::<T, C>(PhantomData)
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.trigger);
        if self.open {
            let overlay = self.overlay.get_or_init(|| {
                let content = self
                    .pending_content
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take();
                let panel = PopoverPanel {
                    content,
                    style: self.config.style,
                    explicit_palette: self.config.explicit_palette,
                };
                let anchored = Anchored::new(panel)
                    .placement(self.config.placement)
                    .match_anchor_width(self.config.match_anchor_width)
                    .offset(self.config.style.offset)
                    .viewport_margin(self.config.style.viewport_margin);
                Overlay::new(PopoverBackdrop {
                    dismiss_on_outside_click: self.config.dismiss_on_outside_click,
                    dismiss_on_escape: self.config.dismiss_on_escape,
                    trap_focus: self.config.trap_focus,
                    on_dismiss: self.config.on_dismiss.clone(),
                    anchored,
                })
            });
            children.child(overlay);
        }
    }
}

struct PopoverWidget<T: View, C: View>(PhantomData<fn() -> (T, C)>);

impl<T: View, C: View> Widget for PopoverWidget<T, C> {
    type V = Popover<T, C>;

    fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let mut measured = None;
        children.for_each(|_, mut child| {
            let m = child.measure(constraints, ctx);
            if measured.is_none() {
                measured = Some(m);
            }
        });
        let raw = measured.unwrap_or_default();
        sanitize_measured(raw.min, raw.preferred, raw.max)
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe_bounds = sanitize_bounds(bounds);
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: safe_bounds,
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

struct PopoverBackdrop<C: View> {
    dismiss_on_outside_click: bool,
    dismiss_on_escape: bool,
    trap_focus: bool,
    on_dismiss: Option<SharedCallback<()>>,
    anchored: Anchored<PopoverPanel<C>>,
}

impl<C: View> View for PopoverBackdrop<C> {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ctx.context().request_focus_within();
        PopoverBackdropWidget::<C> {
            dismiss_on_outside_click: self.dismiss_on_outside_click,
            dismiss_on_escape: self.dismiss_on_escape,
            trap_focus: self.trap_focus,
            on_dismiss: self.on_dismiss.clone(),
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.anchored);
    }
}

struct PopoverBackdropWidget<C: View> {
    dismiss_on_outside_click: bool,
    dismiss_on_escape: bool,
    trap_focus: bool,
    on_dismiss: Option<SharedCallback<()>>,
    _marker: PhantomData<fn() -> C>,
}

impl<C: View> PopoverBackdropWidget<C> {
    fn trigger_dismiss(&self) {
        if let Some(cb) = &self.on_dismiss {
            cb(());
        }
    }

    fn handle_keyboard(&self, key: &KeyInput) -> InputEffect {
        if !self.dismiss_on_escape {
            return InputEffect::default();
        }
        let no_cmd_mods = !key.ctrl_held() && !key.alt_held() && !key.super_held();
        if no_cmd_mods
            && matches!(key.logical_key(), Key::Named(NamedKey::Escape))
            && matches!(key.state(), ElementState::Pressed(_))
            && !key.is_repeat()
        {
            self.trigger_dismiss();
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            };
        }
        InputEffect::default()
    }
}

impl<C: View> Widget for PopoverBackdropWidget<C> {
    type V = PopoverBackdrop<C>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        self.dismiss_on_outside_click = view.dismiss_on_outside_click;
        self.dismiss_on_escape = view.dismiss_on_escape;
        self.trap_focus = view.trap_focus;
        self.on_dismiss = view.on_dismiss.clone();
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        if self.dismiss_on_outside_click {
            HitPolicy::OPAQUE
        } else {
            HitPolicy::PASSTHROUGH
        }
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::Focusable
    }

    fn focus_scope(&self) -> FocusScope {
        FocusScope::new(self.trap_focus, true)
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Pressed(_),
                        button: MouseLogicalButton::Primary,
                    }),
                ..
            } if self.dismiss_on_outside_click => {
                // Presses inside `PopoverPanel` stop propagation before reaching this backdrop.
                self.trigger_dismiss();
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::LongPressed(_) | ElementState::Released(_),
                        button: MouseLogicalButton::Primary,
                    }),
                ..
            } if self.dismiss_on_outside_click => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            },
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let [min_x, max_x] = sanitize_range(constraints.x);
        let [min_y, max_y] = sanitize_range(constraints.y);
        let [min_z, max_z] = sanitize_range(constraints.z);
        let pref_x = if max_x.is_finite() { max_x } else { min_x };
        let pref_y = if max_y.is_finite() { max_y } else { min_y };
        let pref_z = if max_z.is_finite() { max_z } else { min_z };
        sanitize_measured(
            Bounds::default(),
            Bounds::new(pref_x, pref_y, pref_z),
            Bounds::new(
                Constraints::UNBOUNDED,
                Constraints::UNBOUNDED,
                Constraints::UNBOUNDED,
            ),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe_bounds = sanitize_bounds(bounds);
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: safe_bounds,
                    affine: Matrix4::identity(),
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

struct PopoverPanel<C: View> {
    content: Option<C>,
    style: PopoverStyle,
    explicit_palette: bool,
}

impl<C: View> View for PopoverPanel<C> {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        PopoverPanelWidget::<C> {
            style: self.style,
            explicit_palette: self.explicit_palette,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if let Some(content) = &self.content {
            children.child(content);
        }
    }
}

struct PopoverPanelWidget<C: View> {
    style: PopoverStyle,
    explicit_palette: bool,
    _marker: PhantomData<fn() -> C>,
}

impl<C: View> PopoverPanelWidget<C> {
    #[must_use]
    fn resolve_style(&self, ctx: &mut Context<'_>) -> PopoverStyle {
        if self.explicit_palette {
            return self.style;
        }
        let palette = ctx
            .inherited::<ControlPalette>()
            .map_or_else(ControlPalette::default, |p| *p);
        apply_popover_palette(self.style, &palette)
    }
}

impl<C: View> Widget for PopoverPanelWidget<C> {
    type V = PopoverPanel<C>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let layout_changed = sanitize_non_negative(self.style.padding)
            != sanitize_non_negative(view.style.padding)
            || sanitize_limit(self.style.max_width) != sanitize_limit(view.style.max_width);
        let render_changed = self.explicit_palette != view.explicit_palette
            || self.style.surface_color != view.style.surface_color
            || self.style.border_color != view.style.border_color
            || sanitize_non_negative(self.style.border_width)
                != sanitize_non_negative(view.style.border_width)
            || sanitize_non_negative(self.style.radius) != sanitize_non_negative(view.style.radius);

        self.style = view.style;
        self.explicit_palette = view.explicit_palette;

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
        HitPolicy::OPAQUE
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        ShapeStyle::rounded(sanitize_non_negative(self.style.radius)).hit_test(bounds, ray, ctx)
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        // Stop primary pointer clicks after children so clicks inside the panel never dismiss it.
        if matches!(
            event.event(),
            DeviceEventData::MouseInput {
                event: Some(MouseInput::Click {
                    click_state: ElementState::Pressed(_)
                        | ElementState::LongPressed(_)
                        | ElementState::Released(_),
                    button: MouseLogicalButton::Primary,
                }),
                ..
            }
        ) {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            };
        }
        InputEffect::default()
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let pad = sanitize_non_negative(self.style.padding);
        let style_max_w = sanitize_limit(self.style.max_width);
        let [in_min_x, in_max_x] = sanitize_range(constraints.x);
        let in_max_y = sanitize_limit(constraints.y[1]);

        let cap_max_x = in_max_x.min(style_max_w.max(in_min_x));
        let inner_min_x = (in_min_x - 2.0 * pad).max(0.0);
        let inner_max_x = if cap_max_x.is_finite() {
            (cap_max_x - 2.0 * pad).max(inner_min_x)
        } else {
            Constraints::UNBOUNDED
        };
        let inner_max_y = if in_max_y.is_finite() {
            (in_max_y - 2.0 * pad).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };

        let child_constraints = Constraints::new(
            [inner_min_x, inner_max_x],
            [0.0, inner_max_y],
            constraints.z,
        );
        let mut child_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if child_m.is_none() {
                child_m = Some(m);
            }
        });
        let raw = child_m.unwrap_or_default();
        let m = sanitize_measured(raw.min, raw.preferred, raw.max);

        let pad2 = 2.0 * pad;
        let min_w = (m.min.x + pad2).max(in_min_x);
        let pref_w = (m.preferred.x + pad2).max(in_min_x);
        let max_w = if m.max.x.is_finite() {
            (m.max.x + pad2).max(pref_w)
        } else {
            Constraints::UNBOUNDED
        };
        let min_h = m.min.y + pad2;
        let pref_h = m.preferred.y + pad2;
        let max_h = if m.max.y.is_finite() {
            m.max.y + pad2
        } else {
            Constraints::UNBOUNDED
        };

        sanitize_measured(
            Bounds::new(min_w, min_h, m.min.z),
            Bounds::new(pref_w, pref_h, m.preferred.z),
            Bounds::new(max_w, max_h, m.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let safe = sanitize_bounds(bounds);
        let pad = sanitize_non_negative(self.style.padding);
        let inner = Bounds::new(
            (safe.x - 2.0 * pad).max(0.0),
            (safe.y - 2.0 * pad).max(0.0),
            safe.z,
        );
        let affine = Matrix4::new_translation(&Vector3::new(pad, pad, 0.0));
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
        if !has_positive_xy(bounds) {
            return draw;
        }
        let style = self.resolve_style(ctx);
        let mut shape = ShapeStyle::rounded(sanitize_non_negative(style.radius));
        if !style.surface_color.is_transparent() {
            shape = shape.fill(style.surface_color);
        }
        let bw = sanitize_non_negative(style.border_width);
        if bw > 0.0 && !style.border_color.is_transparent() {
            shape = shape.stroke(bw, style.border_color);
        }
        shape.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput, KeyboardState,
        Location, Modifiers, MouseInput, NamedKey,
    };

    use crate::control::Button;
    use crate::function::{ScrollOffset, ScrollState, ScrollView};
    use crate::layout::{Align, Empty, SizedBox, Stack, column};
    use crate::metrics::Alignment;

    fn click_at(
        tree: &mut Tree,
        state: &mut DeviceEventState,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let moved = state
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                event: Some(MouseInput::Moved { position: pos }),
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
            }))
            .expect("moved");
        let _ = input::input(tree, &moved, env, services);

        let pressed = state
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
            }))
            .expect("pressed");
        let _ = input::input(tree, &pressed, env, services);

        let released = state
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
            }))
            .expect("released");
        let _ = input::input(tree, &released, env, services);
    }

    fn key_escape(modifiers: Modifiers) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(modifiers);
        DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: Code::Escape,
            logical_key: Key::Named(NamedKey::Escape),
            text: None,
            location: Location::Standard,
            state: ElementState::Pressed(1),
            repeat: false,
            snapshot,
        }))
    }

    #[test]
    fn popover_open_closed_toggle_mounts_and_unmounts_overlay() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let mut services = Services::new();
        let mut tree = Tree::new();

        let closed = Popover::new(
            false,
            SizedBox::fixed(80.0, 30.0, Empty::new()),
            SizedBox::fixed(120.0, 60.0, Empty::new()),
        )
        .with_key(7)
        .with_label("options-popover");
        assert_eq!(View::key(&closed), Some(7));
        assert_eq!(View::label(&closed), Some("options-popover"));

        tree.update(&closed, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_closed = render::render(&mut tree, env, &mut services).expect("render closed");
        assert!(scene_closed.phases[0].objects.is_empty());

        let opened = Popover::new(
            true,
            SizedBox::fixed(80.0, 30.0, Empty::new()),
            SizedBox::fixed(120.0, 60.0, Empty::new()),
        );
        tree.update(&opened, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_open = render::render(&mut tree, env, &mut services).expect("render open");
        assert!(
            !scene_open.phases[0].objects.is_empty(),
            "open popover should render panel surface"
        );

        // Toggle back to closed -> overlay unmounts.
        tree.update(&closed, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_reclosed =
            render::render(&mut tree, env, &mut services).expect("render reclosed");
        assert!(scene_reclosed.phases[0].objects.is_empty());
    }

    #[test]
    fn outside_click_light_dismisses_and_blocks_underlying_widgets() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);
        let bg_clicks_c = Arc::clone(&bg_clicks);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_clicks_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(250.0),
                Some(20.0),
                None,
                None,
            )
            .positioned(
                Popover::new(
                    true,
                    SizedBox::fixed(80.0, 30.0, Empty::new()),
                    SizedBox::fixed(100.0, 40.0, Empty::new()),
                )
                .on_dismiss(move || {
                    dismissals_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(20.0),
                Some(20.0),
                None,
                None,
            );

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();
        tree.update(&root, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        // Click on the background button outside the popover panel -> dismisses without hitting background button.
        click_at(&mut tree, &mut event_state, [270.0, 32.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn dismiss_on_outside_click_false_passes_clicks_through_without_dismissing() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);
        let bg_clicks_c = Arc::clone(&bg_clicks);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_clicks_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(250.0),
                Some(20.0),
                None,
                None,
            )
            .positioned(
                Popover::new(
                    true,
                    SizedBox::fixed(80.0, 30.0, Empty::new()),
                    SizedBox::fixed(100.0, 40.0, Empty::new()),
                )
                .dismiss_on_outside_click(false)
                .on_dismiss(move || {
                    dismissals_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(20.0),
                Some(20.0),
                None,
                None,
            );

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();
        tree.update(&root, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        click_at(&mut tree, &mut event_state, [270.0, 32.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn inside_click_reaches_content_child_without_dismissing() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let content_clicks = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);
        let content_clicks_c = Arc::clone(&content_clicks);

        // Trigger at (20, 20) size 80x30 -> BottomStart + offset 6 -> panel top-left at (20, 56).
        // Panel padding = 12 -> button sits at (32, 68).
        let root = Align::new(
            Alignment::TOP_LEFT,
            Stack::new().positioned(
                Popover::new(
                    true,
                    SizedBox::fixed(80.0, 30.0, Empty::new()),
                    Button::new("Inside Action").on_click(move || {
                        content_clicks_c.fetch_add(1, Ordering::Relaxed);
                    }),
                )
                .on_dismiss(move || {
                    dismissals_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(20.0),
                Some(20.0),
                None,
                None,
            ),
        );

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();
        tree.update(&root, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        // Click on the panel padding (inside panel, outside button) -> no dismiss.
        click_at(&mut tree, &mut event_state, [24.0, 60.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);
        assert_eq!(content_clicks.load(Ordering::Relaxed), 0);

        // Click on the button inside content -> fires button callback, does NOT dismiss.
        click_at(&mut tree, &mut event_state, [55.0, 80.0], env, &mut services);
        assert_eq!(content_clicks.load(Ordering::Relaxed), 1);
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn escape_dismisses_unmodified_and_passes_through_with_command_modifiers() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);

        let view = Popover::new(
            true,
            SizedBox::fixed(80.0, 30.0, Empty::new()),
            SizedBox::fixed(100.0, 40.0, Empty::new()),
        )
        .on_dismiss(move || {
            dismissals_c.fetch_add(1, Ordering::Relaxed);
        });

        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        // Sync pending focus requested in `PopoverBackdrop::build()`.
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        // Command-modified Escape must pass through without dismissing.
        for mods in [Modifiers::CONTROL, Modifiers::ALT, Modifiers::META] {
            let eff = input::input(&mut tree, &key_escape(mods), env, &mut services);
            assert_eq!(eff.propagation, Propagation::Continue);
        }
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);

        // Unmodified Escape dismisses and stops propagation.
        let eff = input::input(&mut tree, &key_escape(Modifiers::empty()), env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);

        // dismiss_on_escape(false) ignores Escape and continues propagation.
        let dismissals2 = Arc::new(AtomicUsize::new(0));
        let dismissals2_c = Arc::clone(&dismissals2);
        let view2 = Popover::new(
            true,
            SizedBox::fixed(80.0, 30.0, Empty::new()),
            SizedBox::fixed(100.0, 40.0, Empty::new()),
        )
        .dismiss_on_escape(false)
        .on_dismiss(move || {
            dismissals2_c.fetch_add(1, Ordering::Relaxed);
        });
        let mut services2 = Services::new();
        let mut tree2 = Tree::new();
        tree2.update(&view2, env, &mut services2);
        let _ = poll::poll(&mut tree2, env, &mut services2);
        layout::layout(&mut tree2, viewport, env, &mut services2);
        let _ = input::sync_input_state(&mut tree2, env, &mut services2);
        let eff2 = input::input(&mut tree2, &key_escape(Modifiers::empty()), env, &mut services2);
        assert_eq!(eff2.propagation, Propagation::Continue);
        assert_eq!(dismissals2.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn popover_tracks_scroll_anchor_with_zero_frame_lag() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let scroll_state = ScrollState::new();

        // Tall 800px scrollable content with trigger positioned at y = 120.
        let build_tree_view = |state: &ScrollState| {
            ScrollView::new(
                SizedBox::fixed(
                    400.0,
                    800.0,
                    Stack::new().positioned(
                        Popover::new(
                            true,
                            SizedBox::fixed(80.0, 30.0, Empty::new()),
                            SizedBox::fixed(100.0, 40.0, Empty::new()),
                        )
                        .placement(AnchorPlacement::BottomStart),
                        Some(40.0),
                        Some(120.0),
                        None,
                        None,
                    ),
                ),
            )
            .state(state.clone())
        };

        let mut services = Services::new();
        let mut tree = Tree::new();
        let view = build_tree_view(&scroll_state);
        tree.update(&view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene0 = render::render(&mut tree, env, &mut services).expect("render 0");
        // Popover panel at y = 120 + 30 + 6 = 156.
        let y0 = scene0.phases[0].objects[0].transform[(1, 3)];
        assert!((y0 - 156.0).abs() < 1e-3, "expected initial y=156, got {y0}");

        // Scroll down by 50px; on the very next poll+layout pass the popover moves up by 50px (0-frame lag).
        scroll_state.set_offset(ScrollOffset::new(0.0, 50.0));
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene1 = render::render(&mut tree, env, &mut services).expect("render 1");
        let y1 = scene1.phases[0].objects[0].transform[(1, 3)];
        assert!(
            (y1 - 106.0).abs() < 1e-3,
            "expected scrolled y=106 with 0-frame lag, got {y1}"
        );
    }

    #[test]
    fn popover_style_from_palette_supports_dark_and_light() {
        let dark = PopoverStyle::from_palette(&ControlPalette::dark());
        let light = PopoverStyle::from_palette(&ControlPalette::light());
        assert_eq!(PopoverStyle::default(), dark);
        assert_ne!(dark.surface_color, light.surface_color);
        assert_ne!(dark.border_color, light.border_color);
        assert_eq!(dark.offset, 6.0);
        assert_eq!(dark.viewport_margin, 8.0);
        assert_eq!(dark.max_width, 320.0);
    }

    fn key_event(logical_key: Key, state: ElementState, modifiers: Modifiers) -> DeviceEvent {
        let mut snapshot = KeyboardState::new();
        snapshot.modifiers_changed(modifiers);
        DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
            physical_key: Code::Unidentified,
            logical_key,
            text: None,
            location: Location::Standard,
            state,
            repeat: false,
            snapshot,
        }))
    }

    fn press_key(
        tree: &mut Tree,
        logical_key: Key,
        modifiers: Modifiers,
        env: FrameEnv,
        services: &mut Services,
    ) -> InputEffect {
        let down = key_event(logical_key.clone(), ElementState::Pressed(1), modifiers);
        let eff = input::input(tree, &down, env, services);
        let up = key_event(logical_key, ElementState::Released(1), modifiers);
        let _ = input::input(tree, &up, env, services);
        eff
    }

    fn update_and_sync<V: View>(
        tree: &mut Tree,
        view: &V,
        viewport: Bounds,
        env: FrameEnv,
        services: &mut Services,
    ) {
        tree.update(view, env, services);
        let _ = poll::poll(tree, env, services);
        layout::layout(tree, viewport, env, services);
        let _ = input::sync_input_state(tree, env, services);
    }

    #[test]
    fn popover_traps_tab_and_shift_tab_and_focuses_first_tab_stop() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let trigger_clicks = Arc::new(AtomicUsize::new(0));
        let action1_clicks = Arc::new(AtomicUsize::new(0));
        let action2_clicks = Arc::new(AtomicUsize::new(0));

        let bg_c = Arc::clone(&bg_clicks);
        let trig_c = Arc::clone(&trigger_clicks);
        let a1_c = Arc::clone(&action1_clicks);
        let a2_c = Arc::clone(&action2_clicks);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(250.0),
                Some(20.0),
                None,
                None,
            )
            .positioned(
                Popover::new(
                    true,
                    Button::new("Trigger").on_click(move || {
                        trig_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    column()
                        .child(Button::new("Action 1").on_click(move || {
                            a1_c.fetch_add(1, Ordering::Relaxed);
                        }))
                        .child(Button::new("Action 2").on_click(move || {
                            a2_c.fetch_add(1, Ordering::Relaxed);
                        })),
                ),
                Some(20.0),
                Some(20.0),
                None,
                None,
            );

        let mut services = Services::new();
        let mut tree = Tree::new();
        update_and_sync(&mut tree, &root, viewport, env, &mut services);

        // Initial focus lands on the first TabStop ("Action 1") inside the popover.
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(action1_clicks.load(Ordering::Relaxed), 1);

        // Tab -> "Action 2"
        let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(action2_clicks.load(Ordering::Relaxed), 1);

        // Tab wraps back to "Action 1" (trapped; never escapes to Trigger or Background).
        let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(action1_clicks.load(Ordering::Relaxed), 2);

        // Shift+Tab wraps back to "Action 2".
        let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::SHIFT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(action2_clicks.load(Ordering::Relaxed), 2);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 0);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn popover_closing_via_escape_backdrop_and_programmatic_close_restores_trigger_focus() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let trigger_clicks = Arc::new(AtomicUsize::new(0));
        let inside_clicks = Arc::new(AtomicUsize::new(0));
        let dismissals = Arc::new(AtomicUsize::new(0));

        let build = |open: bool| {
            let trig_c = Arc::clone(&trigger_clicks);
            let inside_c = Arc::clone(&inside_clicks);
            let dism_c = Arc::clone(&dismissals);
            Stack::new().positioned(
                Popover::new(
                    open,
                    Button::new("Trigger").on_click(move || {
                        trig_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    Button::new("Inside").on_click(move || {
                        inside_c.fetch_add(1, Ordering::Relaxed);
                    }),
                )
                .on_dismiss(move || {
                    dism_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(20.0),
                Some(20.0),
                None,
                None,
            )
        };

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();
        update_and_sync(&mut tree, &build(false), viewport, env, &mut services);

        // Focus trigger via pointer click.
        click_at(&mut tree, &mut event_state, [45.0, 35.0], env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 1);

        // 1. Escape -> dismisses and restores focus to Trigger.
        update_and_sync(&mut tree, &build(true), viewport, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(inside_clicks.load(Ordering::Relaxed), 1);

        let esc = input::input(&mut tree, &key_escape(Modifiers::empty()), env, &mut services);
        assert_eq!(esc.propagation, Propagation::Stop);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);
        update_and_sync(&mut tree, &build(false), viewport, env, &mut services);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 2);

        // 2. Backdrop (outside) click -> dismisses and restores focus to Trigger.
        update_and_sync(&mut tree, &build(true), viewport, env, &mut services);
        click_at(&mut tree, &mut event_state, [350.0, 250.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 2);
        update_and_sync(&mut tree, &build(false), viewport, env, &mut services);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 3);

        // 3. Programmatic close while focus is inside -> restores focus to Trigger.
        update_and_sync(&mut tree, &build(true), viewport, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(inside_clicks.load(Ordering::Relaxed), 2);
        update_and_sync(&mut tree, &build(false), viewport, env, &mut services);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn popover_does_not_steal_focus_if_focus_moved_externally_before_close() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let trigger_clicks = Arc::new(AtomicUsize::new(0));
        let external_clicks = Arc::new(AtomicUsize::new(0));

        // Part A: External click with `dismiss_on_outside_click(false)` moves focus outside;
        // closing the popover afterwards must NOT steal focus back to Trigger.
        let build_click_out = |open: bool| {
            let trig_c = Arc::clone(&trigger_clicks);
            let ext_c = Arc::clone(&external_clicks);
            Stack::new()
                .positioned(
                    Button::new("External").on_click(move || {
                        ext_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    Some(250.0),
                    Some(20.0),
                    None,
                    None,
                )
                .positioned(
                    Popover::new(
                        open,
                        Button::new("Trigger").on_click(move || {
                            trig_c.fetch_add(1, Ordering::Relaxed);
                        }),
                        Button::new("Inside"),
                    )
                    .dismiss_on_outside_click(false),
                    Some(20.0),
                    Some(20.0),
                    None,
                    None,
                )
        };

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();
        update_and_sync(&mut tree, &build_click_out(false), viewport, env, &mut services);

        // Focus trigger -> open popover -> click External button -> close popover.
        click_at(&mut tree, &mut event_state, [45.0, 35.0], env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 1);

        update_and_sync(&mut tree, &build_click_out(true), viewport, env, &mut services);
        click_at(&mut tree, &mut event_state, [270.0, 32.0], env, &mut services);
        assert_eq!(external_clicks.load(Ordering::Relaxed), 1);

        update_and_sync(&mut tree, &build_click_out(false), viewport, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(
            external_clicks.load(Ordering::Relaxed),
            2,
            "focus must stay on External button instead of being stolen back to Trigger"
        );
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 1);

        // Part B: Tabbing out with `trap_focus(false)` moves focus outside; closing must NOT steal focus.
        let build_tab_out = |open: bool| {
            let trig_c = Arc::clone(&trigger_clicks);
            let ext_c = Arc::clone(&external_clicks);
            Stack::new()
                .positioned(
                    Popover::new(
                        open,
                        Button::new("Trigger").on_click(move || {
                            trig_c.fetch_add(1, Ordering::Relaxed);
                        }),
                        Button::new("Inside"),
                    )
                    .trap_focus(false),
                    Some(20.0),
                    Some(20.0),
                    None,
                    None,
                )
                .positioned(
                    Button::new("External").on_click(move || {
                        ext_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    Some(250.0),
                    Some(20.0),
                    None,
                    None,
                )
        };

        let mut services2 = Services::new();
        let mut tree2 = Tree::new();
        let mut event_state2 = DeviceEventState::default();
        update_and_sync(&mut tree2, &build_tab_out(false), viewport, env, &mut services2);

        click_at(&mut tree2, &mut event_state2, [45.0, 35.0], env, &mut services2);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 2);

        update_and_sync(&mut tree2, &build_tab_out(true), viewport, env, &mut services2);
        // Declaration order of TabStops: Trigger -> Inside (via Overlay under Popover) -> External.
        // Initial focus is on Inside; pressing Tab with `trap_focus(false)` moves to External!
        let _ = press_key(&mut tree2, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services2);
        update_and_sync(&mut tree2, &build_tab_out(false), viewport, env, &mut services2);

        let _ = press_key(&mut tree2, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services2);
        assert_eq!(
            external_clicks.load(Ordering::Relaxed),
            3,
            "focus tabbed out with trap_focus(false) must remain on External after close"
        );
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 2);
    }

    fn scene_textures(scene: &render_interface::Scene) -> Vec<render_interface::TextureId> {
        scene
            .phases
            .iter()
            .flat_map(|p| p.objects.iter().map(|o| o.texture))
            .collect()
    }

    #[test]
    fn popover_inherits_provided_palette_across_overlay_live_switch_and_nested_overlay() {
        use matcha_better_tree::provide::Provide;

        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let mut services = Services::new();
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        let probe = ControlPalette {
            surface: Color::TRANSPARENT,
            border_strong: Color::TRANSPARENT,
            ..light
        };

        // Nested Popover inside an open outer Popover verifies multi-level Overlay inheritance!
        let make = |palette: ControlPalette| {
            Provide::new(
                palette,
                Popover::new(
                    true,
                    SizedBox::fixed(80.0, 30.0, Empty::new()),
                    Popover::new(
                        true,
                        SizedBox::fixed(60.0, 24.0, Empty::new()),
                        SizedBox::fixed(90.0, 40.0, Empty::new()),
                    )
                    .placement(AnchorPlacement::RightStart),
                )
                .placement(AnchorPlacement::BottomStart),
            )
        };

        let mut tree = Tree::new();
        update_and_sync(&mut tree, &make(dark), viewport, env, &mut services);
        let dark_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("dark"));
        // 2 panels * (fill + border) = 4 paint objects.
        assert_eq!(dark_tex.len(), 4);

        // Live switch Dark -> Light while both nested Popover overlays are OPEN!
        update_and_sync(&mut tree, &make(light), viewport, env, &mut services);
        let light_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("light"));
        assert_eq!(light_tex.len(), 4);
        assert!(
            dark_tex.iter().zip(&light_tex).all(|(a, b)| a != b),
            "both outer and nested popover panels must re-render on live palette switch"
        );

        // Transparent surface + border probe empties both outer and nested panels.
        update_and_sync(&mut tree, &make(probe), viewport, env, &mut services);
        let probe_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("probe"));
        assert!(probe_tex.is_empty());

        // Explicit .palette(&dark) inside Provide(probe) keeps both fill + border and never re-renders.
        let make_explicit = |outer: ControlPalette| {
            Provide::new(
                outer,
                Popover::new(
                    true,
                    SizedBox::fixed(80.0, 30.0, Empty::new()),
                    SizedBox::fixed(100.0, 40.0, Empty::new()),
                )
                .palette(&dark),
            )
        };
        let mut exp_tree = Tree::new();
        update_and_sync(&mut exp_tree, &make_explicit(probe), viewport, env, &mut services);
        let tex1 =
            scene_textures(&render::render(&mut exp_tree, env, &mut services).expect("exp 1"));
        assert_eq!(tex1.len(), 2);

        update_and_sync(&mut exp_tree, &make_explicit(light), viewport, env, &mut services);
        let tex2 =
            scene_textures(&render::render(&mut exp_tree, env, &mut services).expect("exp 2"));
        assert_eq!(tex1, tex2);
    }
}
