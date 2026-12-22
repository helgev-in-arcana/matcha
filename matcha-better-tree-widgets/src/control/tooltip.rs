//! Uncontrolled hover tooltip overlay control ([`Tooltip`] and [`TooltipStyle`]).
//!
//! `Tooltip` wraps any trigger [`View`] and presents a non-modal text pill in
//! [`Layer::Overlay`](matcha_better_tree::layer::Layer::Overlay) anchored to the trigger
//! via [`Anchored`]. Hover visibility is managed internally without requiring caller state
//! and with zero idle polling (`NextPoll::Wait` whenever idle or already shown). Its
//! retained `Widget` types stay private behind [`View::build`].

use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::layer::Overlay;
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Dirty, Draw, FocusPolicy, HitPolicy, LayoutEffect, MeasureChildren, NextPoll,
    PollEffect, PollInfo, Presence, View, Widget, WidgetEvent, WidgetPhase,
};
use nalgebra::Matrix4;

use crate::layout::{AnchorPlacement, Anchored};
use crate::metrics::{sanitize_bounds, sanitize_limit, sanitize_measured, sanitize_non_negative};
use crate::model::resources::has_positive_xy;
use crate::model::{
    Color, FontFamily, FontWeight, LineHeight, PaintSink, ShapeStyle, TextAlign, TextEngine,
    TextStyle, TextVisual, TextWrap, Visual,
};

use super::style::{ControlPalette, paint_visual_at};

const DEFAULT_DELAY: Duration = Duration::from_millis(300);

/// Visual, spacing, and positioning descriptor for [`Tooltip`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TooltipStyle {
    /// Tooltip pill surface fill color.
    pub background: Color,
    /// Tooltip pill inner border color.
    pub border_color: Color,
    /// Tooltip pill inner border width in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Uniform corner radius in logical pixels (default `6.0`).
    pub radius: f32,
    /// Horizontal inner padding in logical pixels (default `8.0`).
    pub padding_x: f32,
    /// Vertical inner padding in logical pixels (default `5.0`).
    pub padding_y: f32,
    /// Tooltip text foreground color.
    pub text_color: Color,
    /// Tooltip text font size in logical pixels (default `12.0`).
    pub text_size: f32,
    /// Maximum tooltip bubble width before wrapping in logical pixels (default `260.0`).
    pub max_width: f32,
    /// Gap between the trigger anchor and tooltip bubble in logical pixels (default `6.0`).
    pub offset: f32,
    /// Minimum inset from viewport edges in logical pixels (default `8.0`).
    pub viewport_margin: f32,
}

impl TooltipStyle {
    /// Derives a [`TooltipStyle`] from `palette`.
    #[must_use]
    pub const fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface,
            border_color: palette.border_strong,
            border_width: 1.0,
            radius: 6.0,
            padding_x: 8.0,
            padding_y: 5.0,
            text_color: palette.text,
            text_size: 12.0,
            max_width: 260.0,
            offset: 6.0,
            viewport_margin: 8.0,
        }
    }
}

impl Default for TooltipStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::dark())
    }
}

#[derive(Debug, Default)]
struct TooltipShared {
    hovered: bool,
    /// Encodes `Option<Instant>` via `NextPoll::WaitUntil(t)` / `NextPoll::Wait`.
    hover_since: NextPoll,
    shown: bool,
}

#[derive(Debug, Clone)]
struct TooltipProps {
    text: Arc<str>,
    placement: AnchorPlacement,
    delay: Duration,
    disabled: bool,
    style: TooltipStyle,
    explicit_palette: bool,
}

/// Non-modal hover tooltip wrapping a trigger [`View`].
///
/// Displays `text` in a floating [`Overlay`] pill positioned relative to `trigger` via
/// [`Anchored`] once the pointer hovers over `trigger` for [`Self::delay`] (default 300ms).
/// The bubble uses [`HitPolicy::PASSTHROUGH`] so it never intercepts clicks.
pub struct Tooltip<T: View> {
    trigger: T,
    props: TooltipProps,
    shared: Arc<Mutex<TooltipShared>>,
    overlay: Overlay<Anchored<TooltipBubble<T>>>,
    key: Option<u64>,
    label: Option<String>,
}

impl<T: View> fmt::Debug for Tooltip<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tooltip")
            .field("text", &self.props.text)
            .field("placement", &self.props.placement)
            .field("delay", &self.props.delay)
            .field("disabled", &self.props.disabled)
            .field("style", &self.props.style)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl<T: View> Tooltip<T> {
    /// Creates a `Tooltip` wrapping `trigger` with default placement (`AnchorPlacement::Top`)
    /// and a 300ms hover delay.
    #[must_use]
    pub fn new(trigger: T, text: impl Into<String>) -> Self {
        let props = TooltipProps {
            text: Arc::from(text.into()),
            placement: AnchorPlacement::Top,
            delay: DEFAULT_DELAY,
            disabled: false,
            style: TooltipStyle::default(),
            explicit_palette: false,
        };
        let shared = Arc::new(Mutex::new(TooltipShared::default()));
        let overlay = build_tooltip_overlay(&props, Arc::clone(&shared));
        Self {
            trigger,
            props,
            shared,
            overlay,
            key: None,
            label: None,
        }
    }

    fn sync_overlay(&mut self) {
        self.overlay = build_tooltip_overlay(&self.props, Arc::clone(&self.shared));
    }

    /// Sets the preferred [`AnchorPlacement`] relative to the trigger (default `AnchorPlacement::Top`).
    #[must_use]
    pub fn placement(mut self, placement: AnchorPlacement) -> Self {
        self.props.placement = placement;
        self.sync_overlay();
        self
    }

    /// Sets the hover duration before showing the tooltip (`Duration::ZERO` shows immediately).
    #[must_use]
    pub fn delay(mut self, delay: Duration) -> Self {
        self.props.delay = delay;
        self.sync_overlay();
        self
    }

    /// Suppresses tooltip presentation while `disabled` is `true`.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        self.props.disabled = disabled;
        self.sync_overlay();
        self
    }

    /// Applies color tokens from `palette` while preserving custom sizing and spacing overrides.
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        self.props.style = apply_tooltip_palette(self.props.style, palette);
        self.props.explicit_palette = true;
        self.sync_overlay();
        self
    }

    /// Replaces the full [`TooltipStyle`].
    #[must_use]
    pub fn style(mut self, style: TooltipStyle) -> Self {
        self.props.style = style;
        self.props.explicit_palette = true;
        self.sync_overlay();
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

fn build_tooltip_overlay<T: View>(
    props: &TooltipProps,
    shared: Arc<Mutex<TooltipShared>>,
) -> Overlay<Anchored<TooltipBubble<T>>> {
    let bubble = TooltipBubble::<T> {
        text: Arc::clone(&props.text),
        style: props.style,
        explicit_palette: props.explicit_palette,
        delay: props.delay,
        disabled: props.disabled,
        shared,
        _marker: PhantomData,
    };
    Overlay::new(
        Anchored::new(bubble)
            .placement(props.placement)
            .offset(props.style.offset)
            .viewport_margin(props.style.viewport_margin),
    )
}

#[must_use]
const fn apply_tooltip_palette(base: TooltipStyle, palette: &ControlPalette) -> TooltipStyle {
    let themed = TooltipStyle::from_palette(palette);
    TooltipStyle {
        background: themed.background,
        border_color: themed.border_color,
        text_color: themed.text_color,
        ..base
    }
}

impl<T: View> View for Tooltip<T> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        TooltipWidget::<T> {
            disabled: self.props.disabled,
            hover_presence: Presence::None,
            shared: Arc::clone(&self.shared),
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.trigger);
        children.child(&self.overlay);
    }
}

struct TooltipWidget<T: View> {
    disabled: bool,
    hover_presence: Presence,
    shared: Arc<Mutex<TooltipShared>>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: View> TooltipWidget<T> {
    fn sync_hover_state(&self, ctx: &mut Context<'_>) -> bool {
        let hovered = !self.disabled && self.hover_presence.is_within();
        let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
        if hovered == shared.hovered {
            return false;
        }
        shared.hovered = hovered;
        if hovered {
            shared.hover_since = NextPoll::WaitUntil(ctx.frame_time());
        } else {
            shared.hover_since = NextPoll::Wait;
            shared.shown = false;
        }
        true
    }
}

impl<T: View> Widget for TooltipWidget<T> {
    type V = Tooltip<T>;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        // Keep `self.shared` from initial `build()` so hover/shown state survives rebuilds.
        if self.disabled != view.props.disabled {
            self.disabled = view.props.disabled;
            if self.sync_hover_state(ctx) {
                return Dirty::RENDER;
            }
        }
        Dirty::empty()
    }

    fn hit_policy(&self) -> HitPolicy {
        // Children are hit-tested first, while non-opaque triggers (e.g. `Text`) still receive hover.
        HitPolicy::OPAQUE
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context<'_>) -> Dirty {
        if let WidgetEvent::HoverChanged(presence) = event {
            self.hover_presence = presence;
            if self.sync_hover_state(ctx) {
                return Dirty::RENDER;
            }
        }
        Dirty::empty()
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

/// Private overlay bubble parameterized by `T` so `TooltipWidget<T>` and `TooltipBubbleWidget<T>`
/// are always built and replaced in lockstep.
struct TooltipBubble<T: View> {
    text: Arc<str>,
    style: TooltipStyle,
    explicit_palette: bool,
    delay: Duration,
    disabled: bool,
    shared: Arc<Mutex<TooltipShared>>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: View> View for TooltipBubble<T> {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        TooltipBubbleWidget::<T> {
            text: Arc::clone(&self.text),
            style: self.style,
            explicit_palette: self.explicit_palette,
            delay: self.delay,
            disabled: self.disabled,
            shown: false,
            font_version: None,
            shared: Arc::clone(&self.shared),
            _marker: PhantomData,
        }
    }
}

struct TooltipBubbleWidget<T: View> {
    text: Arc<str>,
    style: TooltipStyle,
    explicit_palette: bool,
    delay: Duration,
    disabled: bool,
    shown: bool,
    font_version: Option<(u64, u64)>,
    shared: Arc<Mutex<TooltipShared>>,
    _marker: PhantomData<fn() -> T>,
}

impl<T: View> TooltipBubbleWidget<T> {
    #[must_use]
    fn resolve_style(&self, ctx: &mut Context<'_>) -> TooltipStyle {
        if self.explicit_palette {
            return self.style;
        }
        let palette = ctx
            .inherited::<ControlPalette>()
            .map_or_else(ControlPalette::default, |p| *p);
        apply_tooltip_palette(self.style, &palette)
    }
}

impl<T: View> Widget for TooltipBubbleWidget<T> {
    type V = TooltipBubble<T>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        // Keep `self.shared` from initial `build()` so hover/shown state survives rebuilds.
        let text_changed = self.text.as_ref() != view.text.as_ref();
        let style_changed =
            self.style != view.style || self.explicit_palette != view.explicit_palette;
        let disabled_changed = self.disabled != view.disabled;

        self.text = Arc::clone(&view.text);
        self.style = view.style;
        self.explicit_palette = view.explicit_palette;
        self.delay = view.delay;
        self.disabled = view.disabled;

        let mut dirty = Dirty::empty();
        if (disabled_changed && self.disabled) || self.text.is_empty() {
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            shared.shown = false;
            if self.disabled {
                shared.hovered = false;
                shared.hover_since = NextPoll::Wait;
            }
            if self.shown {
                self.shown = false;
                dirty |= Dirty::LAYOUT | Dirty::RENDER;
            }
        } else if self.shown && (text_changed || style_changed) {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::None
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let mut dirty = Dirty::empty();
        let next_poll;

        {
            let mut shared = self.shared.lock().unwrap_or_else(PoisonError::into_inner);
            if self.disabled || !shared.hovered || self.text.is_empty() {
                shared.hover_since = NextPoll::Wait;
                shared.shown = false;
                next_poll = NextPoll::Wait;
            } else {
                let now = ctx.frame_time();
                let start = match shared.hover_since {
                    NextPoll::WaitUntil(t) => t,
                    NextPoll::Wait | NextPoll::Poll => {
                        shared.hover_since = NextPoll::WaitUntil(now);
                        now
                    }
                };
                let elapsed = now.saturating_duration_since(start);
                if elapsed >= self.delay {
                    shared.shown = true;
                    next_poll = NextPoll::Wait;
                } else {
                    shared.shown = false;
                    let remaining = self.delay.saturating_sub(elapsed);
                    let deadline = now.checked_add(remaining).unwrap_or(now);
                    next_poll = NextPoll::WaitUntil(deadline);
                }
            }

            if self.shown != shared.shown {
                self.shown = shared.shown;
                dirty |= Dirty::LAYOUT | Dirty::RENDER;
            }
        }

        if self.shown
            && let Some(prev_version) = self.font_version
        {
            let engine = ctx.get_or_init_resource(TextEngine::new);
            if engine.version() != prev_version {
                dirty |= Dirty::LAYOUT | Dirty::RENDER;
            }
        }

        merge_poll_effect(info, dirty, next_poll)
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        if !self.shown || self.text.is_empty() {
            return Measured::default();
        }
        let pad_x = sanitize_non_negative(self.style.padding_x);
        let pad_y = sanitize_non_negative(self.style.padding_y);
        let max_w = sanitize_limit(self.style.max_width);
        let avail_w = sanitize_limit(constraints.max_x()).min(max_w);
        let inner_max_w = if avail_w.is_finite() {
            Some((avail_w - 2.0 * pad_x).max(0.0))
        } else {
            None
        };

        let engine = ctx.get_or_init_resource(TextEngine::new);
        let text_style = tooltip_text_style(&self.style);
        let mut layout = engine.shape_plain(&self.text, &text_style);
        layout.break_lines(inner_max_w, TextAlign::Start, None);
        let [text_w, text_h] = layout.size();

        let size = Bounds::xy(text_w + 2.0 * pad_x, text_h + 2.0 * pad_y);
        sanitize_measured(size, size, size)
    }

    fn layout(
        &mut self,
        _bounds: Bounds,
        _children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        if self.shown && !self.text.is_empty() {
            let engine = ctx.get_or_init_resource(TextEngine::new);
            self.font_version = Some(engine.version());
        }
        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        if !self.shown || self.text.is_empty() || !has_positive_xy(bounds) {
            return draw;
        }

        let style = self.resolve_style(ctx);
        let mut shape = ShapeStyle::rounded(sanitize_non_negative(style.radius));
        if !style.background.is_transparent() {
            shape = shape.fill(style.background);
        }
        let bw = sanitize_non_negative(style.border_width);
        if bw > 0.0 && !style.border_color.is_transparent() {
            shape = shape.stroke(bw, style.border_color);
        }
        shape.paint(bounds, ctx, &mut PaintSink::new(&mut draw));

        let pad_x = sanitize_non_negative(style.padding_x);
        let pad_y = sanitize_non_negative(style.padding_y);
        let inner_w = (bounds.x - 2.0 * pad_x).max(0.0);
        let inner_h = (bounds.y - 2.0 * pad_y).max(0.0);
        if inner_w > 0.0 && inner_h > 0.0 {
            let visual = TextVisual::new(self.text.as_ref())
                .style(tooltip_text_style(&style))
                .wrap(TextWrap::Wrap);
            paint_visual_at(
                &visual,
                Bounds::xy(inner_w, inner_h),
                [pad_x, pad_y],
                ctx,
                &mut draw,
            );
        }

        draw
    }
}

#[must_use]
fn tooltip_text_style(style: &TooltipStyle) -> TextStyle {
    TextStyle::new()
        .font_family(FontFamily::SystemUi)
        .fallback_family(FontFamily::SansSerif)
        .font_size(sanitize_non_negative(style.text_size))
        .font_weight(FontWeight::MEDIUM)
        .color(style.text_color)
        .line_height(LineHeight::font_size_relative(1.3))
}

#[inline]
fn merge_poll_effect(info: PollInfo, dirty: Dirty, next_poll: NextPoll) -> PollEffect {
    match info.phase {
        WidgetPhase::PendingEnter => PollEffect::Enter { dirty, next_poll },
        WidgetPhase::Active => PollEffect::Keep { dirty, next_poll },
        WidgetPhase::Exiting => PollEffect::FinishExit,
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
    use matcha_better_tree::widget::DeviceEvent;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        DeviceEventData, DeviceEventState, ElementState, MouseInput,
    };

    use crate::control::Button;
    use crate::function::ScrollView;
    use crate::layout::{Align, Empty, SizedBox, Stack};
    use crate::model::{Clip, Color, ShapeStyle, Surface};

    fn move_event(state: &mut DeviceEventState, pos: [f32; 2]) -> DeviceEvent {
        state
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                event: Some(MouseInput::Moved { position: pos }),
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
            }))
            .expect("moved event")
    }

    fn press_release(
        tree: &mut Tree,
        state: &mut DeviceEventState,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let moved = move_event(state, pos);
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
            .expect("pressed event");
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
            .expect("released event");
        let _ = input::input(tree, &released, env, services);
    }

    #[test]
    fn tooltip_shows_immediately_with_zero_delay_and_hides_on_leave() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let trigger = SizedBox::fixed(80.0, 30.0, Empty::new());
        let tooltip = Tooltip::new(trigger, "Save changes")
            .delay(Duration::ZERO)
            .placement(AnchorPlacement::Bottom)
            .with_key(11)
            .with_label("save-tip");

        assert_eq!(View::key(&tooltip), Some(11));
        assert_eq!(View::label(&tooltip), Some("save-tip"));

        let root = Align::center(tooltip);
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();

        tree.update(&root, env, &mut services);
        let poll0 = poll::poll(&mut tree, env, &mut services);
        assert_eq!(poll0.next_poll, NextPoll::Wait);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_hidden = render::render(&mut tree, env, &mut services).expect("render hidden");
        assert!(scene_hidden.phases[0].objects.is_empty());

        // Trigger is centered at (160..240, 135..165). Hover over its center (200, 150).
        let moved_in = move_event(&mut event_state, [200.0, 150.0]);
        let _ = input::input(&mut tree, &moved_in, env, &mut services);
        let poll1 = poll::poll(&mut tree, env, &mut services);
        assert_eq!(poll1.next_poll, NextPoll::Wait, "shown tooltip must not spin");
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_shown = render::render(&mut tree, env, &mut services).expect("render shown");
        assert!(
            !scene_shown.phases[0].objects.is_empty(),
            "tooltip bubble should render when hovered with zero delay"
        );

        // Rebuilding the View preserves hover/shown state.
        tree.update(&root, env, &mut services);
        let poll_rebuild = poll::poll(&mut tree, env, &mut services);
        assert_eq!(poll_rebuild.next_poll, NextPoll::Wait);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_after_rebuild =
            render::render(&mut tree, env, &mut services).expect("render after rebuild");
        assert!(!scene_after_rebuild.phases[0].objects.is_empty());

        // Move pointer away -> hides tooltip and returns to NextPoll::Wait.
        let moved_out = move_event(&mut event_state, [10.0, 10.0]);
        let _ = input::input(&mut tree, &moved_out, env, &mut services);
        let poll2 = poll::poll(&mut tree, env, &mut services);
        assert_eq!(poll2.next_poll, NextPoll::Wait);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene_left = render::render(&mut tree, env, &mut services).expect("render left");
        assert!(
            scene_left.phases[0].objects.is_empty(),
            "tooltip bubble should hide on hover leave"
        );
    }

    #[test]
    fn tooltip_respects_delay_and_schedules_wait_until_without_idle_spinning() {
        let viewport = Bounds::xy(400.0, 300.0);
        let base_env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let t0 = base_env.frame_time;
        let delay = Duration::from_millis(300);

        let root = Align::center(
            Tooltip::new(SizedBox::fixed(80.0, 30.0, Empty::new()), "Delayed tip").delay(delay),
        );
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();

        tree.update(&root, base_env, &mut services);
        assert_eq!(
            poll::poll(&mut tree, base_env, &mut services).next_poll,
            NextPoll::Wait
        );
        layout::layout(&mut tree, viewport, base_env, &mut services);

        // Hover at t0 -> stays hidden, returns NextPoll::WaitUntil(t0 + 300ms).
        let moved_in = move_event(&mut event_state, [200.0, 150.0]);
        let _ = input::input(&mut tree, &moved_in, base_env, &mut services);
        let p_t0 = poll::poll(&mut tree, base_env, &mut services).next_poll;
        assert!(
            matches!(p_t0, NextPoll::WaitUntil(deadline) if deadline == t0 + delay),
            "expected WaitUntil(t0 + 300ms), got {p_t0:?}"
        );
        layout::layout(&mut tree, viewport, base_env, &mut services);
        assert!(
            render::render(&mut tree, base_env, &mut services)
                .expect("render t0")
                .phases[0]
                .objects
                .is_empty()
        );

        // At t0 + 150ms -> still hidden, still WaitUntil.
        let env_mid = base_env.with_frame_time(t0 + Duration::from_millis(150));
        let p_mid = poll::poll(&mut tree, env_mid, &mut services).next_poll;
        assert!(matches!(p_mid, NextPoll::WaitUntil(_)));
        layout::layout(&mut tree, viewport, env_mid, &mut services);
        assert!(
            render::render(&mut tree, env_mid, &mut services)
                .expect("render mid")
                .phases[0]
                .objects
                .is_empty()
        );

        // At t0 + 300ms -> shows and returns NextPoll::Wait (no idle spinning).
        let env_due = base_env.with_frame_time(t0 + delay);
        let p_due = poll::poll(&mut tree, env_due, &mut services).next_poll;
        assert_eq!(p_due, NextPoll::Wait);
        layout::layout(&mut tree, viewport, env_due, &mut services);
        assert!(
            !render::render(&mut tree, env_due, &mut services)
                .expect("render due")
                .phases[0]
                .objects
                .is_empty()
        );
    }

    #[test]
    fn disabled_tooltip_suppresses_display() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let root = Align::center(
            Tooltip::new(SizedBox::fixed(80.0, 30.0, Empty::new()), "Hidden")
                .delay(Duration::ZERO)
                .disabled(true),
        );
        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();

        tree.update(&root, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        let moved_in = move_event(&mut event_state, [200.0, 150.0]);
        let _ = input::input(&mut tree, &moved_in, env, &mut services);
        assert_eq!(
            poll::poll(&mut tree, env, &mut services).next_poll,
            NextPoll::Wait
        );
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render disabled");
        assert!(scene.phases[0].objects.is_empty());
    }

    #[test]
    fn tooltip_bubble_is_passthrough_and_never_blocks_pointer_clicks() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);
        let clicks = Arc::new(AtomicUsize::new(0));
        let clicks_c = Arc::clone(&clicks);

        // Place a button right below the 80x30 trigger where the BottomStart tooltip bubble overlaps it.
        let trigger = SizedBox::fixed(80.0, 30.0, Empty::new());
        let root = Stack::new()
            .positioned(
                Button::new("Underneath").on_click(move || {
                    clicks_c.fetch_add(1, Ordering::Relaxed);
                }),
                Some(0.0),
                Some(32.0),
                None,
                None,
            )
            .positioned(
                Tooltip::new(trigger, "Overlapping tooltip")
                    .placement(AnchorPlacement::BottomStart)
                    .delay(Duration::ZERO),
                Some(0.0),
                Some(0.0),
                None,
                None,
            );

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();

        tree.update(&root, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        // Hover trigger at (20, 15) so tooltip renders over y=36..62 overlapping the button.
        let moved = move_event(&mut event_state, [20.0, 15.0]);
        let _ = input::input(&mut tree, &moved, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render shown");
        assert!(
            scene
                .phases[0]
                .objects
                .iter()
                .any(|obj| (obj.transform[(1, 3)] - 36.0).abs() < 1.0),
            "tooltip bubble should be laid out at y=36 overlapping the button"
        );

        // Clicking at (30, 44) passes through the tooltip overlay (still laid out until next poll)
        // and activates the button underneath.
        press_release(&mut tree, &mut event_state, [30.0, 44.0], env, &mut services);
        assert_eq!(clicks.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn tooltip_escapes_clip_and_scroll_view_bounds() {
        let viewport = Bounds::xy(400.0, 300.0);
        let env = FrameEnv::default().with_viewport_size([viewport.x, viewport.y]);

        // Trigger inside a tight 40x24 Clip inside a ScrollView; tooltip is placed above it
        // (outside the clip rect) and must still render in the Overlay layer with no clip mask.
        let clipped = Align::center(SizedBox::fixed(
            40.0,
            24.0,
            ScrollView::new(Clip::rect(
                Tooltip::new(
                    SizedBox::fixed(
                        40.0,
                        24.0,
                        Surface::new(
                            Empty::new(),
                            ShapeStyle::rect().fill(Color::from_hex(0x33_44_55)),
                        ),
                    ),
                    "Escaped clip tooltip",
                )
                .placement(AnchorPlacement::Top)
                .delay(Duration::ZERO),
            )),
        ));

        let mut services = Services::new();
        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();

        tree.update(&clipped, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        let moved = move_event(&mut event_state, [200.0, 150.0]);
        let _ = input::input(&mut tree, &moved, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let scene = render::render(&mut tree, env, &mut services).expect("render clipped");

        // Trigger is at y in [138, 162]. Tooltip placed above should have y < 138 and no clip mask.
        let overlay_obj = scene.phases[0]
            .objects
            .iter()
            .find(|obj| obj.transform[(1, 3)] < 135.0 && obj.mask.is_none());
        assert!(
            overlay_obj.is_some(),
            "tooltip overlay object must escape Clip/ScrollView bounds without a clip mask"
        );
    }

    #[test]
    fn tooltip_style_from_palette_supports_dark_and_light() {
        let dark = TooltipStyle::from_palette(&ControlPalette::dark());
        let light = TooltipStyle::from_palette(&ControlPalette::light());
        assert_eq!(TooltipStyle::default(), dark);
        assert_ne!(dark.background, light.background);
        assert_ne!(dark.text_color, light.text_color);
        assert_eq!(dark.offset, 6.0);
        assert_eq!(dark.viewport_margin, 8.0);
    }

    fn scene_textures(scene: &render_interface::Scene) -> Vec<render_interface::TextureId> {
        scene
            .phases
            .iter()
            .flat_map(|p| p.objects.iter().map(|o| o.texture))
            .collect()
    }

    #[test]
    fn tooltip_inherits_provided_palette_across_overlay_live_switch_and_explicit_override() {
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

        let make = |palette: ControlPalette| {
            Provide::new(
                palette,
                Align::center(
                    Tooltip::new(SizedBox::fixed(80.0, 30.0, Empty::new()), "Live themed tip")
                        .placement(AnchorPlacement::Bottom)
                        .delay(Duration::ZERO),
                ),
            )
        };

        let mut tree = Tree::new();
        let mut event_state = DeviceEventState::default();
        tree.update(&make(dark), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);

        // Hover trigger -> tooltip overlay opens under Dark palette.
        let moved_in = move_event(&mut event_state, [200.0, 150.0]);
        let _ = input::input(&mut tree, &moved_in, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let dark_tex = scene_textures(&render::render(&mut tree, env, &mut services).expect("dark"));
        assert!(dark_tex.len() >= 3);

        // Switch Provide Dark -> Light while tooltip overlay is STILL open across Overlay boundary!
        tree.update(&make(light), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let light_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("light"));
        assert_eq!(light_tex.len(), dark_tex.len());
        assert_ne!(light_tex, dark_tex);

        // Transparent surface + border probe confirms bubble inherits provided palette colors.
        tree.update(&make(probe), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, viewport, env, &mut services);
        let probe_tex =
            scene_textures(&render::render(&mut tree, env, &mut services).expect("probe"));
        assert_eq!(probe_tex.len() + 2, dark_tex.len());

        // Explicit .palette(&dark) inside Provide(probe) keeps dark bubble & ignores outer switch.
        let make_explicit = |outer: ControlPalette| {
            Provide::new(
                outer,
                Align::center(
                    Tooltip::new(SizedBox::fixed(80.0, 30.0, Empty::new()), "Explicit tip")
                        .delay(Duration::ZERO)
                        .palette(&dark),
                ),
            )
        };
        let mut exp_services = Services::new();
        let mut exp_tree = Tree::new();
        let mut exp_state = DeviceEventState::default();
        exp_tree.update(&make_explicit(probe), env, &mut exp_services);
        let _ = poll::poll(&mut exp_tree, env, &mut exp_services);
        layout::layout(&mut exp_tree, viewport, env, &mut exp_services);
        let moved_exp = move_event(&mut exp_state, [200.0, 150.0]);
        let _ = input::input(&mut exp_tree, &moved_exp, env, &mut exp_services);
        let _ = poll::poll(&mut exp_tree, env, &mut exp_services);
        layout::layout(&mut exp_tree, viewport, env, &mut exp_services);
        let tex1 =
            scene_textures(&render::render(&mut exp_tree, env, &mut exp_services).expect("exp 1"));
        assert_eq!(tex1.len(), dark_tex.len());

        exp_tree.update(&make_explicit(light), env, &mut exp_services);
        let _ = poll::poll(&mut exp_tree, env, &mut exp_services);
        layout::layout(&mut exp_tree, viewport, env, &mut exp_services);
        let tex2 =
            scene_textures(&render::render(&mut exp_tree, env, &mut exp_services).expect("exp 2"));
        assert_eq!(tex1, tex2);
    }
}
