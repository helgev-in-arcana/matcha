//! Controlled modal dialog overlay control ([`Dialog`] and [`DialogStyle`]).
//!
//! `Dialog` mounts a centered modal panel over a full-viewport translucent scrim in
//! [`Layer::Overlay`](matcha_better_tree::layer::Layer::Overlay) whenever `open` is `true`,
//! and unmounts cleanly with zero overlay overhead when `open` is `false`. Its retained
//! `Widget` implementations stay private behind [`View::build`].

use std::f32::consts::FRAC_1_SQRT_2;
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::layer::Overlay;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, FocusScope, HitPolicy,
    InputEffect, LayoutEffect, MeasureChildren, MouseRay, Paint, PointerCapture, PollEffect,
    PollInfo, Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};
use render_interface::Vertex;

use crate::function::SharedCallback;
use crate::metrics::{sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range};
use crate::model::resources::{has_positive_xy, mesh_from_triangles, solid_texture};
use crate::model::{
    Color, FontFamily, FontWeight, LineHeight, PaintSink, ShapeStyle, TextAlign, TextEngine,
    TextStyle, TextVisual, TextWrap, Visual,
};

use super::style::{ControlPalette, paint_visual_at};

const CLOSE_BUTTON_SIZE: f32 = 26.0;
const CLOSE_BUTTON_RADIUS: f32 = 6.0;
const CLOSE_GAP: f32 = 12.0;

/// Visual, typography, and layout styling descriptor for [`Dialog`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DialogStyle {
    /// Translucent full-viewport backdrop scrim color behind the dialog panel.
    pub backdrop_color: Color,
    /// Modal panel surface fill color.
    pub surface_color: Color,
    /// Modal panel border stroke color.
    pub border_color: Color,
    /// Modal panel border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Modal panel uniform corner radius in logical pixels (default `10.0`).
    pub radius: f32,
    /// Inner uniform panel padding in logical pixels (default `20.0`).
    pub padding: f32,
    /// Vertical spacing between title and description in logical pixels (default `6.0`).
    pub header_gap: f32,
    /// Vertical spacing between header block and body content in logical pixels (default `16.0`).
    pub content_gap: f32,
    /// Foreground color of the optional dialog title.
    pub title_color: Color,
    /// Foreground color of the optional dialog description.
    pub description_color: Color,
    /// Resting foreground color of the optional `×` close button.
    pub close_color: Color,
    /// Hovered/pressed foreground color of the optional `×` close button.
    pub close_hover_color: Color,
    /// Hovered/pressed background highlight of the optional `×` close button.
    pub close_hover_bg: Color,
    /// Title font size in logical pixels (default `16.0`).
    pub title_size: f32,
    /// Description font size in logical pixels (default `13.0`).
    pub description_size: f32,
    /// Maximum dialog panel width in logical pixels (default `440.0`).
    pub max_width: f32,
    /// Minimum margin between the dialog panel and viewport edges in logical pixels (default `24.0`).
    pub viewport_margin: f32,
}

impl DialogStyle {
    /// Derives a [`DialogStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        let lin = palette.surface.to_premultiplied_linear_f32();
        let luminance = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2];
        let backdrop_alpha = if luminance > 0.5 { 0.38 } else { 0.56 };

        Self {
            backdrop_color: Color::rgba(0.0, 0.0, 0.0, backdrop_alpha),
            surface_color: palette.surface,
            border_color: palette.border_strong,
            border_width: 1.0,
            radius: 10.0,
            padding: 20.0,
            header_gap: 6.0,
            content_gap: 16.0,
            title_color: palette.text,
            description_color: palette.text_muted,
            close_color: palette.text_muted,
            close_hover_color: palette.text,
            close_hover_bg: palette.surface_hover,
            title_size: 16.0,
            description_size: 13.0,
            max_width: 440.0,
            viewport_margin: 24.0,
        }
    }
}

impl Default for DialogStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Clone)]
struct DialogProps {
    title: Option<String>,
    description: Option<String>,
    style: DialogStyle,
    explicit_palette: bool,
    dismiss_on_backdrop: bool,
    dismiss_on_escape: bool,
    on_dismiss: Option<SharedCallback<()>>,
}

impl Default for DialogProps {
    fn default() -> Self {
        Self {
            title: None,
            description: None,
            style: DialogStyle::default(),
            explicit_palette: false,
            dismiss_on_backdrop: true,
            dismiss_on_escape: true,
            on_dismiss: None,
        }
    }
}

#[must_use]
fn apply_dialog_palette(base: DialogStyle, palette: &ControlPalette) -> DialogStyle {
    let themed = DialogStyle::from_palette(palette);
    DialogStyle {
        backdrop_color: themed.backdrop_color,
        surface_color: themed.surface_color,
        border_color: themed.border_color,
        title_color: themed.title_color,
        description_color: themed.description_color,
        close_color: themed.close_color,
        close_hover_color: themed.close_hover_color,
        close_hover_bg: themed.close_hover_bg,
        ..base
    }
}

/// Controlled modal dialog [`View`] rendered in the window-global
/// [`Overlay`] layer when `open` is `true`.
///
/// The caller owns the authoritative `open` state. Clicking the backdrop (when
/// [`Self::dismiss_on_backdrop`] is enabled), clicking the `×` close button, or pressing
/// unmodified `Escape` (when [`Self::dismiss_on_escape`] is enabled) invokes
/// [`Self::on_dismiss`].
pub struct Dialog<C: View> {
    open: bool,
    props: Arc<Mutex<DialogProps>>,
    overlay: Overlay<DialogSurface<C>>,
    key: Option<u64>,
    label: Option<String>,
}

impl<C: View> Dialog<C> {
    /// Creates a controlled modal `Dialog` wrapping `content`.
    ///
    /// When `open` is `false`, no overlay is mounted. When `open` is `true`, `content`
    /// is presented inside a centered modal panel over a full-viewport backdrop scrim.
    #[must_use]
    pub fn new(open: bool, content: C) -> Self {
        let props = Arc::new(Mutex::new(DialogProps::default()));
        let overlay = Overlay::new(DialogSurface {
            props: Arc::clone(&props),
            content,
        });
        Self {
            open,
            props,
            overlay,
            key: None,
            label: None,
        }
    }

    fn with_props_mut(&mut self, f: impl FnOnce(&mut DialogProps)) {
        let mut guard = self.props.lock().unwrap_or_else(PoisonError::into_inner);
        f(&mut guard);
    }

    /// Sets the dialog heading displayed at the top of the panel.
    #[must_use]
    pub fn title(mut self, title: impl Into<String>) -> Self {
        let title = title.into();
        self.with_props_mut(|p| p.title = Some(title));
        self
    }

    /// Sets the secondary description text displayed below the title.
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        let description = description.into();
        self.with_props_mut(|p| p.description = Some(description));
        self
    }

    /// Sets the maximum dialog panel width in logical pixels.
    #[must_use]
    pub fn max_width(mut self, max_width: f32) -> Self {
        let max_width = sanitize_limit(max_width);
        self.with_props_mut(|p| p.style.max_width = max_width);
        self
    }

    /// Controls whether clicking the backdrop outside the panel invokes [`Self::on_dismiss`]
    /// (default `true`).
    #[must_use]
    pub fn dismiss_on_backdrop(mut self, dismiss: bool) -> Self {
        self.with_props_mut(|p| p.dismiss_on_backdrop = dismiss);
        self
    }

    /// Controls whether pressing unmodified `Escape` invokes [`Self::on_dismiss`]
    /// (default `true`).
    #[must_use]
    pub fn dismiss_on_escape(mut self, dismiss: bool) -> Self {
        self.with_props_mut(|p| p.dismiss_on_escape = dismiss);
        self
    }

    /// Registers a callback invoked when the user requests to dismiss the dialog via the
    /// `×` close button, backdrop click, or `Escape`.
    #[must_use]
    pub fn on_dismiss(mut self, handler: impl Fn() + utils::MaybeSendSync + 'static) -> Self {
        let cb: SharedCallback<()> = Arc::new(move |()| handler());
        self.with_props_mut(|p| p.on_dismiss = Some(cb));
        self
    }

    /// Applies color tokens from `palette` while preserving any custom sizing/spacing overrides.
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        self.with_props_mut(|p| {
            p.style = apply_dialog_palette(p.style, palette);
            p.explicit_palette = true;
        });
        self
    }

    /// Replaces the full [`DialogStyle`] explicitly.
    #[must_use]
    pub fn style(mut self, style: DialogStyle) -> Self {
        self.with_props_mut(|p| {
            p.style = style;
            p.explicit_palette = true;
        });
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

impl<C: View> fmt::Debug for Dialog<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let props = self.props.lock().unwrap_or_else(PoisonError::into_inner);
        f.debug_struct("Dialog")
            .field("open", &self.open)
            .field("title", &props.title)
            .field("description", &props.description)
            .field("style", &props.style)
            .field("dismiss_on_backdrop", &props.dismiss_on_backdrop)
            .field("dismiss_on_escape", &props.dismiss_on_escape)
            .field("has_on_dismiss", &props.on_dismiss.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<C: View> View for Dialog<C> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        DialogHostWidget::<C>(PhantomData)
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        if self.open {
            children.child(&self.overlay);
        }
    }
}

struct DialogHostWidget<C: View>(PhantomData<fn() -> C>);

impl<C: View> Widget for DialogHostWidget<C> {
    type V = Dialog<C>;

    fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn hit_test(&self, _bounds: Bounds, _ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        false
    }

    fn measure(
        &self,
        _constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        Measured::default()
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

struct DialogSurface<C: View> {
    props: Arc<Mutex<DialogProps>>,
    content: C,
}

impl<C: View> DialogSurface<C> {
    fn snapshot_props(&self) -> DialogProps {
        self.props
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl<C: View> View for DialogSurface<C> {
    type ChildData = ();

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        ctx.context().request_focus_within();
        let props = self.snapshot_props();
        DialogSurfaceWidget::<C> {
            title: props.title,
            description: props.description,
            style: props.style,
            explicit_palette: props.explicit_palette,
            dismiss_on_backdrop: props.dismiss_on_backdrop,
            dismiss_on_escape: props.dismiss_on_escape,
            on_dismiss: props.on_dismiss,
            layout: DialogLayout::default(),
            font_version: None,
            close_hovered: false,
            press: DialogPress::None,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.content);
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct DialogRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl DialogRect {
    #[inline]
    #[must_use]
    fn contains(self, [px, py]: [f32; 2]) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && (self.x..=(self.x + self.w)).contains(&px)
            && (self.y..=(self.y + self.h)).contains(&py)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
struct DialogLayout {
    panel: DialogRect,
    title: Option<DialogRect>,
    description: Option<DialogRect>,
    close: Option<DialogRect>,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
enum DialogPress {
    #[default]
    None,
    Backdrop,
    Close {
        pointer_inside: bool,
    },
}

struct DialogSurfaceWidget<C: View> {
    title: Option<String>,
    description: Option<String>,
    style: DialogStyle,
    explicit_palette: bool,
    dismiss_on_backdrop: bool,
    dismiss_on_escape: bool,
    on_dismiss: Option<SharedCallback<()>>,
    layout: DialogLayout,
    font_version: Option<(u64, u64)>,
    close_hovered: bool,
    press: DialogPress,
    _marker: PhantomData<fn() -> C>,
}

impl<C: View> DialogSurfaceWidget<C> {
    #[must_use]
    fn resolve_style(&self, ctx: &mut Context<'_>) -> DialogStyle {
        if self.explicit_palette {
            return self.style;
        }
        let palette = ctx
            .inherited::<ControlPalette>()
            .map_or_else(ControlPalette::default, |p| *p);
        apply_dialog_palette(self.style, &palette)
    }
    #[inline]
    #[must_use]
    fn title_text(&self) -> Option<&str> {
        self.title.as_deref().filter(|s| !s.is_empty())
    }

    #[inline]
    #[must_use]
    fn description_text(&self) -> Option<&str> {
        self.description.as_deref().filter(|s| !s.is_empty())
    }

    #[inline]
    #[must_use]
    fn has_header_text(&self) -> bool {
        self.title_text().is_some() || self.description_text().is_some()
    }

    #[inline]
    #[must_use]
    fn is_close_highlighted(&self) -> bool {
        match self.press {
            DialogPress::Close { pointer_inside } => pointer_inside,
            DialogPress::Backdrop => false,
            DialogPress::None => self.close_hovered,
        }
    }

    #[inline]
    #[must_use]
    fn hit_close_button(&self, ray: MouseRay) -> bool {
        let Some(rect) = self.layout.close else {
            return false;
        };
        ray.intersect_xy().is_some_and(|pt| rect.contains(pt))
    }

    #[inline]
    #[must_use]
    fn hit_panel(&self, ray: MouseRay) -> bool {
        ray.intersect_xy()
            .is_some_and(|pt| self.layout.panel.contains(pt))
    }

    #[inline]
    fn dirty_close(&self, was_highlighted: bool) -> Dirty {
        if self.is_close_highlighted() != was_highlighted {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn trigger_dismiss(&self) {
        if let Some(cb) = &self.on_dismiss {
            cb(());
        }
    }

    fn handle_mouse(&mut self, event: &DeviceEvent, mouse_event: Option<MouseInput>) -> InputEffect {
        let prev_highlight = self.is_close_highlighted();
        let ray = event.mouse_ray();

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if ray.is_some_and(|r| self.hit_close_button(r)) {
                    self.press = DialogPress::Close {
                        pointer_inside: true,
                    };
                    self.close_hovered = true;
                    return InputEffect {
                        dirty: self.dirty_close(prev_highlight),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::Shared,
                    };
                }
                if ray.is_some_and(|r| !self.hit_panel(r)) {
                    self.press = DialogPress::Backdrop;
                    return InputEffect {
                        dirty: self.dirty_close(prev_highlight),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::Shared,
                    };
                }
                self.press = DialogPress::None;
                InputEffect {
                    dirty: self.dirty_close(prev_highlight),
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::LongPressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let capture = match self.press {
                    DialogPress::None => PointerCapture::None,
                    DialogPress::Backdrop | DialogPress::Close { .. } => PointerCapture::Shared,
                };
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let press = std::mem::take(&mut self.press);
                let over_close = ray.is_some_and(|r| self.hit_close_button(r));
                self.close_hovered = over_close;
                let dirty = self.dirty_close(prev_highlight);

                match press {
                    DialogPress::Close { .. } if over_close => {
                        self.trigger_dismiss();
                    }
                    DialogPress::Backdrop
                        if self.dismiss_on_backdrop && ray.is_some_and(|r| !self.hit_panel(r)) =>
                    {
                        self.trigger_dismiss();
                    }
                    DialogPress::None | DialogPress::Backdrop | DialogPress::Close { .. } => {}
                }

                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::None,
                }
            }
            Some(MouseInput::Click { .. } | MouseInput::Scroll { .. }) => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: match self.press {
                    DialogPress::None => PointerCapture::None,
                    DialogPress::Backdrop | DialogPress::Close { .. } => PointerCapture::Shared,
                },
            },
            _ => {
                if matches!(mouse_event, None | Some(MouseInput::Moved { .. })) {
                    let over_close = ray.is_some_and(|r| self.hit_close_button(r));
                    self.close_hovered = over_close;
                    if let DialogPress::Close { pointer_inside } = &mut self.press {
                        *pointer_inside = over_close;
                    }
                }
                let capture = match self.press {
                    DialogPress::None => PointerCapture::None,
                    DialogPress::Backdrop | DialogPress::Close { .. } => PointerCapture::Shared,
                };
                InputEffect {
                    dirty: self.dirty_close(prev_highlight),
                    propagation: Propagation::Continue,
                    capture,
                }
            }
        }
    }

    fn handle_keyboard(&self, key: &KeyInput) -> InputEffect {
        if !self.dismiss_on_escape {
            return InputEffect::default();
        }
        // Let modified global shortcuts pass through untouched.
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect::default();
        }
        if matches!(key.logical_key(), Key::Named(NamedKey::Escape))
            && matches!(key.state(), ElementState::Pressed(_))
        {
            if !key.is_repeat() {
                self.trigger_dismiss();
            }
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::None,
            };
        }
        InputEffect::default()
    }
}

impl<C: View> Widget for DialogSurfaceWidget<C> {
    type V = DialogSurface<C>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let next = view.snapshot_props();
        let was_dismissible = self.on_dismiss.is_some();
        let now_dismissible = next.on_dismiss.is_some();

        let layout_changed = self.title != next.title
            || self.description != next.description
            || was_dismissible != now_dismissible
            || sanitize_non_negative(self.style.padding)
                != sanitize_non_negative(next.style.padding)
            || sanitize_non_negative(self.style.header_gap)
                != sanitize_non_negative(next.style.header_gap)
            || sanitize_non_negative(self.style.content_gap)
                != sanitize_non_negative(next.style.content_gap)
            || sanitize_non_negative(self.style.title_size)
                != sanitize_non_negative(next.style.title_size)
            || sanitize_non_negative(self.style.description_size)
                != sanitize_non_negative(next.style.description_size)
            || sanitize_limit(self.style.max_width) != sanitize_limit(next.style.max_width)
            || sanitize_non_negative(self.style.viewport_margin)
                != sanitize_non_negative(next.style.viewport_margin);

        let render_changed = layout_changed
            || self.style != next.style
            || self.explicit_palette != next.explicit_palette;

        self.title = next.title;
        self.description = next.description;
        self.style = next.style;
        self.explicit_palette = next.explicit_palette;
        self.dismiss_on_backdrop = next.dismiss_on_backdrop;
        self.dismiss_on_escape = next.dismiss_on_escape;
        self.on_dismiss = next.on_dismiss;

        if was_dismissible && !now_dismissible {
            self.close_hovered = false;
            if matches!(self.press, DialogPress::Close { .. }) {
                self.press = DialogPress::None;
            }
        }

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT;
        }
        if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let mut effect = info.phase.default_effect();
        if self.has_header_text()
            && let Some(engine) = ctx.resource::<TextEngine>()
        {
            let version = engine.version();
            if self.font_version.is_some() && self.font_version != Some(version) {
                self.font_version = Some(version);
                match &mut effect {
                    PollEffect::Keep { dirty, .. } | PollEffect::Enter { dirty, .. } => {
                        *dirty |= Dirty::LAYOUT | Dirty::RENDER;
                    }
                    PollEffect::FinishExit => {}
                }
            }
        }
        effect
    }

    fn input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(event, *mouse_event),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        let prev_highlight = self.is_close_highlighted();
        match event {
            WidgetEvent::HoverChanged(presence) => {
                if !presence.is_direct() {
                    self.close_hovered = false;
                }
            }
            WidgetEvent::CaptureLost => {
                self.press = DialogPress::None;
            }
            WidgetEvent::ActiveChanged(_) | WidgetEvent::FocusChanged { .. } => {}
        }
        self.dirty_close(prev_highlight)
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::Focusable
    }

    fn focus_scope(&self) -> FocusScope {
        FocusScope::MODAL
    }

    fn cursor(&self, _bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.hit_close_button(ray) {
            Some(CursorIcon::Pointer)
        } else {
            None
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        _ctx: &mut Context<'_>,
    ) -> Measured {
        let [x_min, x_max] = sanitize_range(constraints.x);
        let [y_min, y_max] = sanitize_range(constraints.y);
        let [z_min, z_max] = sanitize_range(constraints.z);
        let pref_x = if x_max.is_finite() { x_max } else { x_min };
        let pref_y = if y_max.is_finite() { y_max } else { y_min };
        let pref_z = if z_max.is_finite() { z_max } else { z_min };
        sanitize_measured(
            Bounds::new(x_min, y_min, z_min),
            Bounds::new(pref_x, pref_y, pref_z),
            Bounds::new(x_max, y_max, z_max),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        // Deliberately do NOT call `ctx.anchor()` so background scrolling never invalidates
        // this modal dialog's layout cache.
        let margin = sanitize_non_negative(self.style.viewport_margin);
        let max_w = sanitize_limit(self.style.max_width);
        let pad = sanitize_non_negative(self.style.padding);
        let header_gap = sanitize_non_negative(self.style.header_gap);
        let content_gap = sanitize_non_negative(self.style.content_gap);

        let avail_w = (bounds.x - 2.0 * margin).max(0.0);
        let avail_h = (bounds.y - 2.0 * margin).max(0.0);
        let panel_w = max_w.min(avail_w);
        let inner_w = (panel_w - 2.0 * pad).max(0.0);

        let has_close = self.on_dismiss.is_some();
        let close_size = if has_close {
            CLOSE_BUTTON_SIZE.min(inner_w).max(0.0)
        } else {
            0.0
        };
        let header_row_w = if has_close {
            (inner_w - close_size - CLOSE_GAP).max(0.0)
        } else {
            inner_w
        };

        let title_text = self.title_text().map(str::to_owned);
        let desc_text = self.description_text().map(str::to_owned);
        let engine = if title_text.is_some() || desc_text.is_some() {
            let eng = ctx.get_or_init_resource(TextEngine::new);
            self.font_version = Some(eng.version());
            Some(eng)
        } else {
            None
        };

        // Relative offsets inside the panel's inner content area (relative to panel top-left).
        let mut rel_title: Option<DialogRect> = None;
        let mut rel_desc: Option<DialogRect> = None;
        let mut rel_close: Option<DialogRect> = None;
        let header_h: f32;

        if has_close && close_size > 0.0 {
            rel_close = Some(DialogRect {
                x: pad + inner_w - close_size,
                y: pad,
                w: close_size,
                h: close_size,
            });
        }

        match (title_text.as_deref(), desc_text.as_deref(), engine.as_deref()) {
            (Some(title), maybe_desc, Some(eng)) => {
                let title_h = measure_wrapped_height(
                    eng,
                    title,
                    &title_text_style(&self.style),
                    header_row_w,
                );
                let top_row_h = title_h.max(close_size);
                let title_y = pad + ((close_size - title_h) * 0.5).max(0.0);
                rel_title = Some(DialogRect {
                    x: pad,
                    y: title_y,
                    w: header_row_w,
                    h: title_h,
                });

                if let Some(desc) = maybe_desc {
                    let desc_h = measure_wrapped_height(
                        eng,
                        desc,
                        &description_text_style(&self.style),
                        inner_w,
                    );
                    let desc_y = pad + top_row_h + header_gap;
                    rel_desc = Some(DialogRect {
                        x: pad,
                        y: desc_y,
                        w: inner_w,
                        h: desc_h,
                    });
                    header_h = top_row_h + header_gap + desc_h;
                } else {
                    header_h = top_row_h;
                }
            }
            (None, Some(desc), Some(eng)) => {
                let desc_h = measure_wrapped_height(
                    eng,
                    desc,
                    &description_text_style(&self.style),
                    header_row_w,
                );
                let desc_y = pad + ((close_size - desc_h) * 0.5).max(0.0);
                rel_desc = Some(DialogRect {
                    x: pad,
                    y: desc_y,
                    w: header_row_w,
                    h: desc_h,
                });
                header_h = desc_h.max(close_size);
            }
            _ => {
                header_h = close_size;
            }
        }

        let header_total_h = if header_h > 0.0 {
            header_h + content_gap
        } else {
            0.0
        };

        let avail_content_h = (avail_h - 2.0 * pad - header_total_h).max(0.0);
        let content_constraints = Constraints::new(
            [0.0, inner_w],
            [0.0, avail_content_h],
            [0.0, bounds.z.max(0.0)],
        );

        let mut content_h = 0.0_f32;
        let mut content_z = 0.0_f32;
        children.for_each(|_, mut child| {
            let cm = child.measure(content_constraints, ctx);
            content_h = cm.preferred.y.clamp(0.0, avail_content_h);
            content_z = cm.preferred.z;
        });

        let panel_h = (2.0 * pad + header_total_h + content_h)
            .min(avail_h)
            .max(0.0);
        let panel_x = ((bounds.x - panel_w) * 0.5).max(0.0);
        let panel_y = ((bounds.y - panel_h) * 0.5).max(0.0);

        let content_x = panel_x + pad;
        let content_y = panel_y + pad + header_total_h;
        children.for_each(|_, mut child| {
            child.layout(
                Position {
                    bounds: Bounds::new(inner_w, content_h, content_z),
                    affine: Matrix4::new_translation(&Vector3::new(content_x, content_y, 0.0)),
                },
                ctx,
            );
        });

        let translate = |r: DialogRect| DialogRect {
            x: panel_x + r.x,
            y: panel_y + r.y,
            w: r.w,
            h: r.h,
        };
        let next_layout = DialogLayout {
            panel: DialogRect {
                x: panel_x,
                y: panel_y,
                w: panel_w,
                h: panel_h,
            },
            title: rel_title.map(translate),
            description: rel_desc.map(translate),
            close: rel_close.map(translate),
        };

        if self.layout != next_layout {
            self.layout = next_layout;
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.resolve_style(ctx);

        // 1. Full-viewport translucent backdrop scrim.
        if !style.backdrop_color.is_transparent() {
            ShapeStyle::rect()
                .fill(style.backdrop_color)
                .paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        }

        // 2. Centered modal panel surface & border.
        let panel = self.layout.panel;
        if panel.w > 0.0 && panel.h > 0.0 {
            let mut panel_shape = ShapeStyle::rounded(sanitize_non_negative(style.radius));
            if !style.surface_color.is_transparent() {
                panel_shape = panel_shape.fill(style.surface_color);
            }
            let bw = sanitize_non_negative(style.border_width);
            if bw > 0.0 && !style.border_color.is_transparent() {
                panel_shape = panel_shape.stroke(bw, style.border_color);
            }
            paint_visual_at(
                &panel_shape,
                Bounds::xy(panel.w, panel.h),
                [panel.x, panel.y],
                ctx,
                &mut draw,
            );
        }

        // 3. Optional title.
        if let (Some(title), Some(rect)) = (self.title_text(), self.layout.title)
            && rect.w > 0.0
            && rect.h > 0.0
        {
            let visual = TextVisual::new(title)
                .style(title_text_style(&style))
                .wrap(TextWrap::Wrap);
            paint_visual_at(
                &visual,
                Bounds::xy(rect.w, rect.h),
                [rect.x, rect.y],
                ctx,
                &mut draw,
            );
        }

        // 4. Optional description.
        if let (Some(desc), Some(rect)) = (self.description_text(), self.layout.description)
            && rect.w > 0.0
            && rect.h > 0.0
        {
            let visual = TextVisual::new(desc)
                .style(description_text_style(&style))
                .wrap(TextWrap::Wrap);
            paint_visual_at(
                &visual,
                Bounds::xy(rect.w, rect.h),
                [rect.x, rect.y],
                ctx,
                &mut draw,
            );
        }

        // 5. Optional top-right `×` close button.
        if let Some(rect) = self.layout.close
            && rect.w > 0.0
            && rect.h > 0.0
        {
            let highlighted = self.is_close_highlighted();
            if highlighted && !style.close_hover_bg.is_transparent() {
                let bg = ShapeStyle::rounded(CLOSE_BUTTON_RADIUS).fill(style.close_hover_bg);
                paint_visual_at(
                    &bg,
                    Bounds::xy(rect.w, rect.h),
                    [rect.x, rect.y],
                    ctx,
                    &mut draw,
                );
            }
            let icon_color = if highlighted {
                style.close_hover_color
            } else {
                style.close_color
            };
            if !icon_color.is_transparent() {
                let center = [rect.x + rect.w * 0.5, rect.y + rect.h * 0.5];
                let arm = rect.w.min(rect.h) * 0.22;
                let half_stroke = 0.9;
                if let Some(paint) = build_cross_paint(center, arm, half_stroke, icon_color, ctx) {
                    draw.color.push(paint);
                }
            }
        }

        draw
    }
}

#[must_use]
fn title_text_style(style: &DialogStyle) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(sanitize_non_negative(style.title_size))
        .font_weight(FontWeight::SEMI_BOLD)
        .color(style.title_color)
        .line_height(LineHeight::font_size_relative(1.3))
}

#[must_use]
fn description_text_style(style: &DialogStyle) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(sanitize_non_negative(style.description_size))
        .color(style.description_color)
        .line_height(LineHeight::font_size_relative(1.4))
}

#[must_use]
fn measure_wrapped_height(engine: &TextEngine, text: &str, style: &TextStyle, width: f32) -> f32 {
    let mut layout = engine.shape_plain(text, style);
    layout.break_lines(Some(width), TextAlign::Start, None);
    layout.size()[1]
}

/// Tessellates a crisp, non-overlapping 12-vertex `×` cross centered at `center`.
fn build_cross_paint(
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

    let local_pts = [
        [-h, -h],
        [h, -h],
        [h, h],
        [-h, h],
        [-h, -r],
        [h, -r],
        [r, -h],
        [r, h],
        [h, r],
        [-h, r],
        [-r, h],
        [-r, -h],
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
        0, 1, 2, 0, 2, 3,
        4, 5, 1, 4, 1, 0,
        1, 6, 7, 1, 7, 2,
        3, 2, 8, 3, 8, 9,
        11, 0, 3, 11, 3, 10,
    ];

    let mesh = mesh_from_triangles(
        vertices,
        indices,
        Some([[min_x, min_y, 0.0], [max_x, max_y, 0.0]]),
        true,
    )?;

    Some(Paint {
        mesh,
        texture: solid_texture(color, ctx),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    })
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
        Code, DeviceEventState, KeyboardState, Location, Modifiers,
    };

    use crate::control::Button;
    use crate::layout::{Empty, Stack, Transform, column, row};

    const VIEWPORT: Bounds = Bounds::xy(800.0, 600.0);

    #[derive(Clone)]
    struct LayoutProbe {
        size: Bounds,
        placements: Arc<Mutex<Vec<Bounds>>>,
        layout_calls: Arc<AtomicUsize>,
    }

    impl LayoutProbe {
        fn new(size: Bounds) -> (Self, Arc<Mutex<Vec<Bounds>>>, Arc<AtomicUsize>) {
            let placements = Arc::new(Mutex::new(Vec::new()));
            let calls = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    size,
                    placements: Arc::clone(&placements),
                    layout_calls: Arc::clone(&calls),
                },
                placements,
                calls,
            )
        }
    }

    impl View for LayoutProbe {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            self.clone()
        }
    }

    impl Widget for LayoutProbe {
        type V = Self;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.size = view.size;
            Dirty::empty()
        }

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            self.layout_calls.fetch_add(1, Ordering::Relaxed);
            self.placements.lock().expect("lock").push(bounds);
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    struct OverlayHost<V: View> {
        inner: Overlay<V>,
    }

    impl<V: View> View for OverlayHost<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            OverlayHostWidget::<V>(PhantomData)
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.inner);
        }
    }

    struct OverlayHostWidget<V: View>(PhantomData<fn() -> V>);

    impl<V: View> Widget for OverlayHostWidget<V> {
        type V = OverlayHost<V>;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
        }

        fn measure(
            &self,
            _constraints: Constraints,
            _children: MeasureChildren<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> Measured {
            Measured::exact(Bounds::xy(120.0, 40.0))
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            _children: Children<'_, ()>,
            _ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    /// Places a single child at an explicit top-left window coordinate inside a full-viewport overlay.
    struct FixedOverlayBox<V: View> {
        origin: [f32; 2],
        size: Bounds,
        child: V,
    }

    impl<V: View> View for FixedOverlayBox<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            FixedOverlayBoxWidget::<V> {
                origin: self.origin,
                size: self.size,
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct FixedOverlayBoxWidget<V: View> {
        origin: [f32; 2],
        size: Bounds,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for FixedOverlayBoxWidget<V> {
        type V = FixedOverlayBox<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.origin = view.origin;
            self.size = view.size;
            Dirty::empty()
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
            Measured::exact(self.size)
        }

        fn layout(
            &mut self,
            _bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            let affine = Matrix4::new_translation(&Vector3::new(self.origin[0], self.origin[1], 0.0));
            children.for_each(|_, mut child| {
                child.layout(
                    Position {
                        bounds: self.size,
                        affine,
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

    fn setup_tree<V: View>(view: &V, bounds: Bounds) -> (Tree, Services, FrameEnv) {
        let env = FrameEnv::default().with_viewport_size([bounds.x, bounds.y]);
        let mut services = Services::new();
        let mut tree = Tree::new();
        tree.update(view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        (tree, services, env)
    }

    fn mouse_event(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        sub: MouseInput,
        env: FrameEnv,
        services: &mut Services,
    ) -> InputEffect {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(sub),
            }))
            .expect("mouse event");
        input::input(tree, &ev, env, services)
    }

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) -> InputEffect {
        let _ = mouse_event(device, tree, MouseInput::Moved { position: pos }, env, services);
        let _ = mouse_event(
            device,
            tree,
            MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            },
            env,
            services,
        );
        mouse_event(
            device,
            tree,
            MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            },
            env,
            services,
        )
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

    #[test]
    fn dialog_style_from_palette_dark_light_and_defaults() {
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        let dark_style = DialogStyle::from_palette(&dark);
        let light_style = DialogStyle::from_palette(&light);

        assert_eq!(DialogStyle::default(), dark_style);
        assert_eq!(dark_style.backdrop_color, Color::rgba(0.0, 0.0, 0.0, 0.56));
        assert_eq!(light_style.backdrop_color, Color::rgba(0.0, 0.0, 0.0, 0.38));
        assert_eq!(dark_style.surface_color, dark.surface);
        assert_eq!(dark_style.border_color, dark.border_strong);
        assert_eq!(dark_style.border_width, 1.0);
        assert_eq!(dark_style.radius, 10.0);
        assert_eq!(dark_style.padding, 20.0);
        assert_eq!(dark_style.header_gap, 6.0);
        assert_eq!(dark_style.content_gap, 16.0);
        assert_eq!(dark_style.title_color, dark.text);
        assert_eq!(dark_style.description_color, dark.text_muted);
        assert_eq!(dark_style.close_color, dark.text_muted);
        assert_eq!(dark_style.close_hover_color, dark.text);
        assert_eq!(dark_style.close_hover_bg, dark.surface_hover);
        assert_eq!(dark_style.title_size, 16.0);
        assert_eq!(dark_style.description_size, 13.0);
        assert_eq!(dark_style.max_width, 440.0);
        assert_eq!(dark_style.viewport_margin, 24.0);
        assert_ne!(dark_style.surface_color, light_style.surface_color);
    }

    #[test]
    fn closed_dialog_mounts_no_overlay_and_allows_background_clicks() {
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let bg_clicks_c = Arc::clone(&bg_clicks);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_clicks_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(0.0),
            )
            .child(
                Dialog::new(false, Empty::new())
                    .title("Hidden")
                    .on_dismiss(move || {
                        dismissals_c.fetch_add(1, Ordering::Relaxed);
                    }),
            );

        let (mut tree, mut services, env) = setup_tree(&root, VIEWPORT);
        let mut device = DeviceEventState::default();
        let _ = click_at(&mut device, &mut tree, [40.0, 40.0], env, &mut services);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 1);
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);

        let esc = key_event(
            Key::Named(NamedKey::Escape),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &esc, env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn open_dialog_centers_panel_clamps_width_and_blocks_background_clicks() {
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let bg_clicks_c = Arc::clone(&bg_clicks);
        let inner_clicks = Arc::new(AtomicUsize::new(0));
        let inner_clicks_c = Arc::clone(&inner_clicks);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_clicks_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(0.0),
            )
            .child(
                Dialog::new(true, Empty::new())
                    .title("Delete item?")
                    .description("This action cannot be undone.")
                    .max_width(400.0)
                    .on_dismiss(move || {
                        dismissals_c.fetch_add(1, Ordering::Relaxed);
                    }),
            );

        let (mut tree, mut services, env) = setup_tree(&root, VIEWPORT);
        let mut device = DeviceEventState::default();

        // Click on backdrop corner (well outside 400px-wide centered panel at x=[200..600]).
        let res = click_at(&mut device, &mut tree, [20.0, 20.0], env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 0);

        // Click inside the panel header/body (must NOT trigger backdrop dismiss or background button).
        let _ = click_at(&mut device, &mut tree, [400.0, 260.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 0);

        // Click on the interactive Confirm button inside the dialog content.
        // With empty/default TextEngine, title/description sit in the upper part of the panel
        // and the Confirm button sits in the lower half of the centered panel.
        let confirm_dialog = Dialog::new(
            true,
            Button::new("Confirm").on_click(move || {
                inner_clicks_c.fetch_add(1, Ordering::Relaxed);
            }),
        )
        .max_width(400.0);
        let (mut tree_btn, mut services_btn, env_btn) = setup_tree(&confirm_dialog, VIEWPORT);
        let mut device_btn = DeviceEventState::default();
        let _ = click_at(&mut device_btn, &mut tree_btn, [400.0, 300.0], env_btn, &mut services_btn);
        assert_eq!(inner_clicks.load(Ordering::Relaxed), 1);

        // Confirm narrow viewport clamps width to `bounds.x - 2 * viewport_margin`.
        let (probe, placements, _) = LayoutProbe::new(Bounds::xy(100.0, 40.0));
        let narrow_dialog = Dialog::new(true, probe).max_width(440.0);
        let _ = setup_tree(&narrow_dialog, Bounds::xy(300.0, 400.0));
        // avail_w = 300 - 2*24 = 252; inner_w = 252 - 2*20 = 212.
        let laid = placements.lock().expect("lock");
        assert_eq!(laid.last().copied(), Some(Bounds::xy(212.0, 40.0)));
    }

    #[test]
    fn dismiss_on_backdrop_false_blocks_clicks_without_dismissing() {
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let bg_clicks_c = Arc::clone(&bg_clicks);
        let dismissals = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_clicks_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(0.0),
                Some(0.0),
                Some(0.0),
                Some(0.0),
            )
            .child(
                Dialog::new(true, Empty::new())
                    .dismiss_on_backdrop(false)
                    .on_dismiss(move || {
                        dismissals_c.fetch_add(1, Ordering::Relaxed);
                    }),
            );

        let (mut tree, mut services, env) = setup_tree(&root, VIEWPORT);
        let mut device = DeviceEventState::default();
        let res = click_at(&mut device, &mut tree, [15.0, 15.0], env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn close_button_triggers_on_dismiss_and_drag_off_cancels() {
        let dismissals = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);

        let (probe, _, _) = LayoutProbe::new(Bounds::xy(100.0, 40.0));
        let dialog = Dialog::new(true, probe)
            .max_width(400.0)
            .on_dismiss(move || {
                dismissals_c.fetch_add(1, Ordering::Relaxed);
            });

        let (mut tree, mut services, env) = setup_tree(&dialog, VIEWPORT);
        // Geometry:
        // panel_w = 400, panel_x = (800 - 400)/2 = 200
        // header_h = close_size (26), header_total_h = 26 + 16 = 42
        // panel_h = 20*2 + 42 + 40 = 122, panel_y = (600 - 122)/2 = 239
        // close rect: x = 200 + 20 + (360 - 26) = 554, y = 239 + 20 = 259, size = 26x26
        let close_center = [567.0, 272.0];

        let mut device = DeviceEventState::default();
        // Press on close button, drag off to panel body, release -> should NOT dismiss.
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::Moved {
                position: close_center,
            },
            env,
            &mut services,
        );
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            },
            env,
            &mut services,
        );
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::Moved {
                position: [300.0, 300.0],
            },
            env,
            &mut services,
        );
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            },
            env,
            &mut services,
        );
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);

        // Press and release directly on close button -> dismisses once.
        let _ = click_at(&mut device, &mut tree, close_center, env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);

        // Pressing inside panel and dragging out to backdrop -> must NOT trigger backdrop dismiss.
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::Moved {
                position: [400.0, 300.0],
            },
            env,
            &mut services,
        );
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            },
            env,
            &mut services,
        );
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::Moved {
                position: [10.0, 10.0],
            },
            env,
            &mut services,
        );
        let _ = mouse_event(
            &mut device,
            &mut tree,
            MouseInput::ButtonInput {
                state: ElementState::Released(0),
                button: PhysicalMouseButton::Left,
            },
            env,
            &mut services,
        );
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn escape_dismisses_immediately_on_mount_and_respects_modifiers_and_flag() {
        let dismissals = Arc::new(AtomicUsize::new(0));
        let dismissals_c = Arc::clone(&dismissals);

        let dialog = Dialog::new(true, Button::new("Inside"))
            .title("Confirm")
            .on_dismiss(move || {
                dismissals_c.fetch_add(1, Ordering::Relaxed);
            });

        let (mut tree, mut services, env) = setup_tree(&dialog, VIEWPORT);

        // Modified Escape must be ignored and continue propagation so global shortcuts work.
        for mods in [Modifiers::CONTROL, Modifiers::ALT, Modifiers::META] {
            let ev = key_event(Key::Named(NamedKey::Escape), ElementState::Pressed(1), mods);
            let res = input::input(&mut tree, &ev, env, &mut services);
            assert_eq!(res.propagation, Propagation::Continue);
        }
        assert_eq!(dismissals.load(Ordering::Relaxed), 0);

        // Unmodified Escape works immediately on mount without requiring an extra click first.
        let esc = key_event(
            Key::Named(NamedKey::Escape),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let res = input::input(&mut tree, &esc, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);

        // Focus child Button via Tab, then press Escape -> bubbles up to DialogSurface and dismisses.
        let tab = key_event(
            Key::Named(NamedKey::Tab),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        let res = input::input(&mut tree, &esc, env, &mut services);
        assert_eq!(res.propagation, Propagation::Stop);
        assert_eq!(dismissals.load(Ordering::Relaxed), 2);

        // With dismiss_on_escape(false), Escape does not dismiss.
        let dismissals_disabled = Arc::new(AtomicUsize::new(0));
        let dd_c = Arc::clone(&dismissals_disabled);
        let dialog_no_esc = Dialog::new(true, Empty::new())
            .dismiss_on_escape(false)
            .on_dismiss(move || {
                dd_c.fetch_add(1, Ordering::Relaxed);
            });
        let (mut tree2, mut services2, env2) = setup_tree(&dialog_no_esc, VIEWPORT);
        let res = input::input(&mut tree2, &esc, env2, &mut services2);
        assert_eq!(res.propagation, Propagation::Continue);
        assert_eq!(dismissals_disabled.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn nested_overlay_inside_dialog_renders_above_and_receives_clicks() {
        let dialog_dismissals = Arc::new(AtomicUsize::new(0));
        let dd_c = Arc::clone(&dialog_dismissals);
        let nested_clicks = Arc::new(AtomicUsize::new(0));
        let nc_c = Arc::clone(&nested_clicks);

        // Nested overlay positioned at [40, 40] (completely outside the centered dialog panel),
        // simulating a Select dropdown or Tooltip opened from inside the Dialog.
        let nested_overlay = OverlayHost {
            inner: Overlay::new(FixedOverlayBox {
                origin: [40.0, 40.0],
                size: Bounds::xy(140.0, 44.0),
                child: Button::new("Dropdown Item").on_click(move || {
                    nc_c.fetch_add(1, Ordering::Relaxed);
                }),
            }),
        };

        let dialog = Dialog::new(true, nested_overlay)
            .title("Settings")
            .on_dismiss(move || {
                dd_c.fetch_add(1, Ordering::Relaxed);
            });

        let (mut tree, mut services, env) = setup_tree(&dialog, VIEWPORT);

        // Verify scene renders dialog paints first and nested overlay paints after (on top).
        let scene = render::render(&mut tree, env, &mut services).expect("render");
        assert!(scene.phases[0].objects.len() >= 4);

        // Click inside the nested overlay button at [100, 60] (outside dialog panel!).
        let mut device = DeviceEventState::default();
        let _ = click_at(&mut device, &mut tree, [100.0, 60.0], env, &mut services);
        assert_eq!(nested_clicks.load(Ordering::Relaxed), 1);
        assert_eq!(dialog_dismissals.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn dialog_does_not_depend_on_anchor_when_background_shifts() {
        let (probe, _, layout_calls) = LayoutProbe::new(Bounds::xy(160.0, 50.0));
        let make_view = |scroll_y: f32| {
            Transform::new(Dialog::new(true, probe.clone()).title("Anchored Scroll Test"))
                .translate(0.0, scroll_y)
        };

        let env = FrameEnv::default().with_viewport_size([VIEWPORT.x, VIEWPORT.y]);
        let mut services = Services::new();
        let mut tree = Tree::new();

        let v1 = make_view(0.0);
        tree.update(&v1, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, VIEWPORT, env, &mut services);
        let calls_after_first = layout_calls.load(Ordering::Relaxed);
        assert_eq!(calls_after_first, 1);

        // Shift declaring ancestor in Default layer (simulating background scroll).
        let v2 = make_view(-120.0);
        tree.update(&v2, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, VIEWPORT, env, &mut services);

        // Because DialogSurface never reads `ctx.anchor()`, its cached layout is NOT invalidated.
        assert_eq!(layout_calls.load(Ordering::Relaxed), calls_after_first);
    }

    #[test]
    fn builders_keys_labels_palette_commutativity_and_reopen_focus() {
        let light = ControlPalette::light();
        let a = Dialog::new(true, Empty::new())
            .max_width(520.0)
            .palette(&light)
            .with_key(42)
            .with_label("confirm-dialog");
        let b = Dialog::new(true, Empty::new())
            .palette(&light)
            .max_width(520.0);

        assert_eq!(View::key(&a), Some(42));
        assert_eq!(View::label(&a), Some("confirm-dialog"));
        let style_a = a.props.lock().expect("lock").style;
        let style_b = b.props.lock().expect("lock").style;
        assert_eq!(style_a, style_b);
        assert_eq!(style_a.max_width, 520.0);
        assert_eq!(style_a.surface_color, light.surface);

        // Toggle closed -> open -> closed -> open and verify Escape works on every open.
        let dismissals = Arc::new(AtomicUsize::new(0));
        let make_dialog = |open: bool| {
            let d = Arc::clone(&dismissals);
            Dialog::new(open, Empty::new()).on_dismiss(move || {
                d.fetch_add(1, Ordering::Relaxed);
            })
        };

        let env = FrameEnv::default().with_viewport_size([VIEWPORT.x, VIEWPORT.y]);
        let mut services = Services::new();
        let mut tree = Tree::new();
        let esc = key_event(
            Key::Named(NamedKey::Escape),
            ElementState::Pressed(1),
            Modifiers::empty(),
        );

        for expected in [1, 2] {
            let closed = make_dialog(false);
            tree.update(&closed, env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
            layout::layout(&mut tree, VIEWPORT, env, &mut services);
            let _ = input::sync_input_state(&mut tree, env, &mut services);

            let open = make_dialog(true);
            tree.update(&open, env, &mut services);
            let _ = poll::poll(&mut tree, env, &mut services);
            layout::layout(&mut tree, VIEWPORT, env, &mut services);
            let _ = input::sync_input_state(&mut tree, env, &mut services);

            let _ = input::input(&mut tree, &esc, env, &mut services);
            assert_eq!(dismissals.load(Ordering::Relaxed), expected);
        }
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
        bounds: Bounds,
        env: FrameEnv,
        services: &mut Services,
    ) {
        tree.update(view, env, services);
        let _ = poll::poll(tree, env, services);
        layout::layout(tree, bounds, env, services);
        let _ = input::sync_input_state(tree, env, services);
    }

    #[test]
    fn dialog_traps_tab_and_shift_tab_inside_content_and_focuses_first_tab_stop() {
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let first_clicks = Arc::new(AtomicUsize::new(0));
        let second_clicks = Arc::new(AtomicUsize::new(0));
        let bg_c = Arc::clone(&bg_clicks);
        let first_c = Arc::clone(&first_clicks);
        let second_c = Arc::clone(&second_clicks);

        let root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(20.0),
                Some(20.0),
                None,
                None,
            )
            .child(
                Dialog::new(
                    true,
                    row()
                        .child(Button::new("First").on_click(move || {
                            first_c.fetch_add(1, Ordering::Relaxed);
                        }))
                        .child(Button::new("Second").on_click(move || {
                            second_c.fetch_add(1, Ordering::Relaxed);
                        })),
                )
                .title("Trapped"),
            );

        let (mut tree, mut services, env) = setup_tree(&root, VIEWPORT);

        // Initial focus lands on the first TabStop ("First") via `request_focus_within()`.
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(first_clicks.load(Ordering::Relaxed), 1);

        // Tab -> "Second"
        let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(second_clicks.load(Ordering::Relaxed), 1);

        // Tab wraps back to "First" (never escapes to "Background")
        let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(first_clicks.load(Ordering::Relaxed), 2);

        // Shift+Tab wraps backwards to "Second"
        let _ = press_key(&mut tree, Key::Named(NamedKey::Tab), Modifiers::SHIFT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(second_clicks.load(Ordering::Relaxed), 2);
        assert_eq!(bg_clicks.load(Ordering::Relaxed), 0);

        // Dialog with no focusable children still traps Tab (never escapes to background)
        // and falls back to DialogSurfaceWidget so Escape still dismisses.
        let bg_empty_clicks = Arc::new(AtomicUsize::new(0));
        let bg_empty_c = Arc::clone(&bg_empty_clicks);
        let empty_dismissals = Arc::new(AtomicUsize::new(0));
        let empty_dismissals_c = Arc::clone(&empty_dismissals);

        let empty_root = Stack::new()
            .positioned(
                Button::new("Background").on_click(move || {
                    bg_empty_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(20.0),
                Some(20.0),
                None,
                None,
            )
            .child(Dialog::new(true, Empty::new()).on_dismiss(move || {
                empty_dismissals_c.fetch_add(1, Ordering::Relaxed);
            }));

        let (mut empty_tree, mut empty_services, env) = setup_tree(&empty_root, VIEWPORT);
        let _ = press_key(&mut empty_tree, Key::Named(NamedKey::Tab), Modifiers::empty(), env, &mut empty_services);
        let _ = press_key(&mut empty_tree, Key::Named(NamedKey::Tab), Modifiers::SHIFT, env, &mut empty_services);
        let _ = press_key(&mut empty_tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut empty_services);
        assert_eq!(bg_empty_clicks.load(Ordering::Relaxed), 0);

        let esc_res = press_key(&mut empty_tree, Key::Named(NamedKey::Escape), Modifiers::empty(), env, &mut empty_services);
        assert_eq!(esc_res.propagation, Propagation::Stop);
        assert_eq!(empty_dismissals.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn dialog_closing_via_escape_close_button_and_backdrop_restores_trigger_focus() {
        let trigger_clicks = Arc::new(AtomicUsize::new(0));
        let inside_clicks = Arc::new(AtomicUsize::new(0));
        let dismissals = Arc::new(AtomicUsize::new(0));

        let build = |open: bool| {
            let trig_c = Arc::clone(&trigger_clicks);
            let inside_c = Arc::clone(&inside_clicks);
            let dism_c = Arc::clone(&dismissals);
            Stack::new()
                .positioned(
                    Button::new("Open Dialog").on_click(move || {
                        trig_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    Some(20.0),
                    Some(20.0),
                    None,
                    None,
                )
                .child(
                    Dialog::new(
                        open,
                        Button::new("Inside Action").on_click(move || {
                            inside_c.fetch_add(1, Ordering::Relaxed);
                        }),
                    )
                    .max_width(400.0)
                    .on_dismiss(move || {
                        dism_c.fetch_add(1, Ordering::Relaxed);
                    }),
                )
        };

        let (mut tree, mut services, env) = setup_tree(&build(false), VIEWPORT);
        let mut device = DeviceEventState::default();

        // Focus trigger button via pointer click.
        let _ = click_at(&mut device, &mut tree, [45.0, 35.0], env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 1);

        // 1. Close via Escape -> restores focus to trigger.
        update_and_sync(&mut tree, &build(true), VIEWPORT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(inside_clicks.load(Ordering::Relaxed), 1);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Escape), Modifiers::empty(), env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 1);
        update_and_sync(&mut tree, &build(false), VIEWPORT, env, &mut services);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 2);

        // 2. Close via `×` close button -> restores focus to trigger.
        let (probe, _, _) = LayoutProbe::new(Bounds::xy(100.0, 40.0));
        let build_with_known_close = |open: bool| {
            let trig_c = Arc::clone(&trigger_clicks);
            let dism_c = Arc::clone(&dismissals);
            Stack::new()
                .positioned(
                    Button::new("Open Dialog").on_click(move || {
                        trig_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    Some(20.0),
                    Some(20.0),
                    None,
                    None,
                )
                .child(
                    Dialog::new(open, probe.clone())
                        .max_width(400.0)
                        .on_dismiss(move || {
                            dism_c.fetch_add(1, Ordering::Relaxed);
                        }),
                )
        };
        update_and_sync(&mut tree, &build_with_known_close(true), VIEWPORT, env, &mut services);
        // Same geometry as `close_button_triggers_on_dismiss_and_drag_off_cancels`: close center [567, 272].
        let _ = click_at(&mut device, &mut tree, [567.0, 272.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 2);
        update_and_sync(&mut tree, &build_with_known_close(false), VIEWPORT, env, &mut services);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 3);

        // 3. Close via backdrop click -> restores focus to trigger.
        update_and_sync(&mut tree, &build(true), VIEWPORT, env, &mut services);
        let _ = click_at(&mut device, &mut tree, [10.0, 10.0], env, &mut services);
        assert_eq!(dismissals.load(Ordering::Relaxed), 3);
        update_and_sync(&mut tree, &build(false), VIEWPORT, env, &mut services);

        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(trigger_clicks.load(Ordering::Relaxed), 4);
    }

    #[test]
    fn nested_overlay_inside_dialog_restores_inner_then_outer_trigger() {
        let outer_trigger_clicks = Arc::new(AtomicUsize::new(0));
        let inner_trigger_clicks = Arc::new(AtomicUsize::new(0));
        let inner_action_clicks = Arc::new(AtomicUsize::new(0));

        let build = |outer_open: bool, inner_open: bool| {
            let ot_c = Arc::clone(&outer_trigger_clicks);
            let it_c = Arc::clone(&inner_trigger_clicks);
            let ia_c = Arc::clone(&inner_action_clicks);
            Stack::new()
                .positioned(
                    Button::new("Outside Trigger").on_click(move || {
                        ot_c.fetch_add(1, Ordering::Relaxed);
                    }),
                    Some(20.0),
                    Some(20.0),
                    None,
                    None,
                )
                .child(
                    Dialog::new(
                        outer_open,
                        column()
                            .child(Button::new("Inner Trigger").on_click(move || {
                                it_c.fetch_add(1, Ordering::Relaxed);
                            }))
                            .child(
                                Dialog::new(
                                    inner_open,
                                    Button::new("Inner Confirm").on_click(move || {
                                        ia_c.fetch_add(1, Ordering::Relaxed);
                                    }),
                                )
                                .title("Nested"),
                            ),
                    )
                    .title("Outer"),
                )
        };

        let (mut tree, mut services, env) = setup_tree(&build(false, false), VIEWPORT);
        let mut device = DeviceEventState::default();

        // Focus outside trigger.
        let _ = click_at(&mut device, &mut tree, [45.0, 35.0], env, &mut services);
        assert_eq!(outer_trigger_clicks.load(Ordering::Relaxed), 1);

        // Open outer dialog -> focuses "Inner Trigger".
        update_and_sync(&mut tree, &build(true, false), VIEWPORT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(inner_trigger_clicks.load(Ordering::Relaxed), 1);

        // Open nested dialog -> focuses "Inner Confirm".
        update_and_sync(&mut tree, &build(true, true), VIEWPORT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(inner_action_clicks.load(Ordering::Relaxed), 1);

        // Close nested dialog -> restores focus to "Inner Trigger" inside outer dialog.
        update_and_sync(&mut tree, &build(true, false), VIEWPORT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(inner_trigger_clicks.load(Ordering::Relaxed), 2);
        assert_eq!(outer_trigger_clicks.load(Ordering::Relaxed), 1);

        // Close outer dialog -> restores focus to "Outside Trigger".
        update_and_sync(&mut tree, &build(false, false), VIEWPORT, env, &mut services);
        let _ = press_key(&mut tree, Key::Named(NamedKey::Enter), Modifiers::empty(), env, &mut services);
        assert_eq!(outer_trigger_clicks.load(Ordering::Relaxed), 2);
    }

    fn scene_textures(scene: &render_interface::Scene) -> Vec<render_interface::TextureId> {
        scene
            .phases
            .iter()
            .flat_map(|p| p.objects.iter().map(|o| o.texture))
            .collect()
    }

    #[test]
    fn dialog_inherits_provided_palette_across_nested_overlays_preserving_max_width_and_override() {
        use matcha_better_tree::provide::Provide;

        let env = FrameEnv::default().with_viewport_size([VIEWPORT.x, VIEWPORT.y]);
        let mut services = Services::new();
        let dark = ControlPalette::dark();
        let light = ControlPalette::light();
        let probe = ControlPalette {
            surface: Color::TRANSPARENT,
            border_strong: Color::TRANSPARENT,
            ..light
        };

        let (probe_view, placements, _) = LayoutProbe::new(Bounds::xy(200.0, 60.0));
        let make = |palette: ControlPalette| {
            Provide::new(
                palette,
                Dialog::new(
                    true,
                    column()
                        .cross_align(crate::metrics::CrossAlign::Stretch)
                        .child(probe_view.clone())
                        .child(
                            Dialog::new(true, Empty::new())
                                .title("Nested Modal")
                                .max_width(280.0),
                        ),
                )
                .title("Outer Modal")
                .description("Verifies overlay inheritance + max_width preservation.")
                .max_width(360.0),
            )
        };

        let mut tree = Tree::new();
        update_and_sync(&mut tree, &make(dark), VIEWPORT, env, &mut services);
        // Outer max_width(360.0) - 2*20px padding = 320.0px content width preserved!
        let inner_bounds = *placements.lock().expect("lock").last().expect("laid out");
        assert!((inner_bounds.x - 320.0).abs() < 0.5);

        let dark_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("dark"));
        assert!(dark_tex.len() >= 6);

        // Live switch Dark -> Light while BOTH outer and nested dialogs remain OPEN!
        update_and_sync(&mut tree, &make(light), VIEWPORT, env, &mut services);
        let light_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("light"));
        assert_eq!(light_tex.len(), dark_tex.len());
        assert!(
            dark_tex.iter().zip(&light_tex).all(|(a, b)| a != b),
            "both outer and nested dialogs must re-render on live palette switch"
        );

        // Transparent surface + border probe removes 2 paints per dialog (4 total across nested modals).
        update_and_sync(&mut tree, &make(probe), VIEWPORT, env, &mut services);
        let probe_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("probe"));
        assert_eq!(probe_tex.len() + 4, dark_tex.len());

        // Explicit .palette(&dark) inside Provide(probe) keeps dark surface + border and skips re-render.
        let make_explicit = |outer: ControlPalette| {
            Provide::new(
                outer,
                Dialog::new(true, Empty::new())
                    .title("Pinned Dark")
                    .max_width(340.0)
                    .palette(&dark),
            )
        };
        let mut exp_tree = Tree::new();
        update_and_sync(&mut exp_tree, &make_explicit(probe), VIEWPORT, env, &mut services);
        let tex1 =
            scene_textures(&render::render(&mut exp_tree, env, &mut services).expect("exp 1"));
        // Backdrop + surface + border + title = 4 objects (surface & border NOT omitted).
        assert_eq!(tex1.len(), 4);

        update_and_sync(&mut exp_tree, &make_explicit(light), VIEWPORT, env, &mut services);
        let tex2 =
            scene_textures(&render::render(&mut exp_tree, env, &mut services).expect("exp 2"));
        assert_eq!(tex1, tex2);
    }
}
