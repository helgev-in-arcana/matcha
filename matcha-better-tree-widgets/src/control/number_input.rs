//! Numeric input control with inline text editing, decrement/increment steppers, and
//! horizontal drag-scrubbing ([`NumberInput`] and [`NumberInputStyle`]).
//!
//! `NumberInput` composes an optional left scrub handle (`⋮`), an inner [`TextInput`] backed by
//! a retained [`TextState`] single source of truth, and right-aligned decrement (`−`) /
//! increment (`+`) stepper buttons inside a unified rounded control box. Intermediate text
//! (such as `"-"` or `"12."`) is allowed freely while focused, then parsed, clamped, and
//! committed on `Enter` or focus loss (rolling back to the current valid value if invalid).

use std::borrow::Cow;
use std::fmt;
use std::ops::RangeInclusive;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, PointerCapture, Propagation, View, Widget,
    WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::function::{FocusChange, SharedCallback, TextInput, TextSelection, TextState};
use crate::metrics::{
    EdgeInsets, sanitize_finite, sanitize_limit, sanitize_measured, sanitize_non_negative,
    sanitize_range,
};
use crate::model::resources::has_positive_xy;
use crate::model::{Color, CornerRadius, PaintSink, ShapeStyle, TextStyle, Visual};

use super::style::{ControlPalette, control_text_style, paint_visual_at};

const DEFAULT_STEP: f64 = 1.0;
const SCRUB_PIXELS_PER_STEP: f32 = 4.0;
const MIN_CONTROL_HEIGHT: f32 = 30.0;
const MIN_TEXT_AREA_WIDTH: f32 = 36.0;
const DEFAULT_PREFERRED_WIDTH: f32 = 180.0;
const INNER_INPUT_SLOT_KEY: u64 = 1;
const DIVIDER_THICKNESS: f32 = 1.0;
const MAX_FORMAT_PRECISION: usize = 15;

/// Visual, spacing, and typography styling descriptor for [`NumberInput`].
#[derive(Debug, Clone, PartialEq)]
pub struct NumberInputStyle {
    /// Input box fill color when enabled.
    pub background: Color,
    /// Input box fill color when disabled.
    pub disabled_background: Color,
    /// Resting outer border and internal divider color.
    pub border_color: Color,
    /// Outer border color while hovered (unfocused and valid).
    pub hover_border_color: Color,
    /// Outer border color while focused (and valid).
    pub focused_border_color: Color,
    /// Outer border color when [`NumberInput::invalid`] is `true`.
    pub error_border_color: Color,
    /// Resting and hovered border thickness in logical pixels.
    pub border_width: f32,
    /// Border thickness in logical pixels while focused.
    pub focused_border_width: f32,
    /// Corner radii of the outer input box.
    pub radius: CornerRadius,
    /// Inner padding surrounding the embedded [`TextInput`] region.
    pub padding: EdgeInsets,
    /// Width of each stepper button (`−` and `+`) in logical pixels (default `28.0`).
    pub stepper_width: f32,
    /// Background fill for a hovered stepper button or scrub handle.
    pub stepper_hover_bg: Color,
    /// Background fill for a pressed stepper button or active scrub handle.
    pub stepper_pressed_bg: Color,
    /// Width of the left drag-scrub handle in logical pixels when enabled (default `18.0`).
    pub scrub_width: f32,
    /// Base typography for the displayed numeric text.
    pub text_style: TextStyle,
    /// Foreground color applied to numeric text when disabled.
    pub disabled_text_color: Color,
    /// Background highlight color for selected text and active IME clauses.
    pub selection_color: Color,
    /// Foreground color of the text editing caret.
    pub caret_color: Color,
    /// Foreground color for the `−`, `+`, and `⋮` scrub icons when enabled.
    pub icon_color: Color,
    /// Foreground color for the `−`, `+`, and `⋮` scrub icons when disabled.
    pub disabled_icon_color: Color,
}

impl NumberInputStyle {
    /// Constructs a [`NumberInputStyle`] derived from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.well,
            disabled_background: palette.disabled_bg,
            border_color: palette.border,
            hover_border_color: palette.border_strong,
            focused_border_color: palette.accent,
            error_border_color: palette.danger,
            border_width: 1.0,
            focused_border_width: 2.0,
            radius: CornerRadius::all(6.0),
            padding: EdgeInsets::symmetric(8.0, 6.0),
            stepper_width: 28.0,
            stepper_hover_bg: palette.surface_hover,
            stepper_pressed_bg: palette.surface_pressed,
            scrub_width: 18.0,
            text_style: control_text_style(palette.text),
            disabled_text_color: palette.disabled_fg,
            selection_color: palette.accent.with_alpha(0.35),
            caret_color: palette.accent,
            icon_color: palette.text_muted,
            disabled_icon_color: palette.disabled_fg,
        }
    }
}

impl Default for NumberInputStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum NumberInputAppearance {
    Inherited,
    Explicit(Box<NumberInputStyle>),
}

impl NumberInputAppearance {
    #[must_use]
    fn layout_style(&self) -> Cow<'_, NumberInputStyle> {
        match self {
            Self::Inherited => Cow::Owned(NumberInputStyle::default()),
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }

    #[must_use]
    fn resolve(&self, ctx: &mut Context<'_>) -> Cow<'_, NumberInputStyle> {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                Cow::Owned(NumberInputStyle::from_palette(&palette))
            }
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }
}

/// Controlled numeric input [`View`] with inline text editing, `−` / `+` steppers, and
/// optional left-edge horizontal drag-scrubbing.
pub struct NumberInput {
    value: f64,
    min: f64,
    max: f64,
    step: f64,
    precision: Option<usize>,
    scrubbable: bool,
    invalid: bool,
    disabled: bool,
    read_only: bool,
    appearance: NumberInputAppearance,
    on_change: Option<SharedCallback<f64>>,
    on_commit: Option<SharedCallback<f64>>,
    key: Option<u64>,
    label: Option<String>,
    child_input: OnceLock<TextInput>,
}

impl Clone for NumberInput {
    fn clone(&self) -> Self {
        Self {
            value: self.value,
            min: self.min,
            max: self.max,
            step: self.step,
            precision: self.precision,
            scrubbable: self.scrubbable,
            invalid: self.invalid,
            disabled: self.disabled,
            read_only: self.read_only,
            appearance: self.appearance.clone(),
            on_change: self.on_change.clone(),
            on_commit: self.on_commit.clone(),
            key: self.key,
            label: self.label.clone(),
            child_input: OnceLock::new(),
        }
    }
}

impl fmt::Debug for NumberInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NumberInput")
            .field("value", &self.value)
            .field("min", &self.min)
            .field("max", &self.max)
            .field("step", &self.step)
            .field("precision", &self.precision)
            .field("scrubbable", &self.scrubbable)
            .field("invalid", &self.invalid)
            .field("disabled", &self.disabled)
            .field("read_only", &self.read_only)
            .field("appearance", &self.appearance)
            .field("has_on_change", &self.on_change.is_some())
            .field("has_on_commit", &self.on_commit.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl NumberInput {
    /// Creates a controlled `NumberInput` displaying `value`.
    ///
    /// Defaults to unbounded range (`f64::NEG_INFINITY..=f64::INFINITY`), `step = 1.0`,
    /// smart minimal decimal formatting, and `scrubbable = true`. Non-finite `value`
    /// sanitizes to `0.0`.
    #[must_use]
    pub fn new(value: f64) -> Self {
        let min = f64::NEG_INFINITY;
        let max = f64::INFINITY;
        let value = clamp_number(value, min, max);
        Self {
            value,
            min,
            max,
            step: DEFAULT_STEP,
            precision: None,
            scrubbable: true,
            invalid: false,
            disabled: false,
            read_only: false,
            appearance: NumberInputAppearance::Inherited,
            on_change: None,
            on_commit: None,
            key: None,
            label: None,
            child_input: OnceLock::new(),
        }
    }

    /// Clamps allowed values to `range` (default `f64::NEG_INFINITY..=f64::INFINITY`).
    ///
    /// Inverted ranges are normalized so `min <= max`, `NaN` endpoints default to unbounded,
    /// and the current value is clamped into the resulting range.
    #[must_use]
    pub fn range(mut self, range: RangeInclusive<f64>) -> Self {
        let _ = self.child_input.take();
        let (min, max) = sanitize_number_range(range);
        self.min = min;
        self.max = max;
        self.value = clamp_number(self.value, min, max);
        self
    }

    /// Sets the increment/decrement step for steppers, `ArrowUp`/`ArrowDown`, and drag-scrub
    /// (default `1.0`). Non-finite or non-positive values fall back to `1.0`.
    #[must_use]
    pub fn step(mut self, step: f64) -> Self {
        let _ = self.child_input.take();
        self.step = if step.is_finite() && step > 0.0 {
            step
        } else {
            DEFAULT_STEP
        };
        self
    }

    /// Sets fixed decimal places used when formatting the displayed value.
    #[must_use]
    pub fn precision(mut self, precision: usize) -> Self {
        let _ = self.child_input.take();
        self.precision = Some(precision.min(MAX_FORMAT_PRECISION));
        self
    }

    /// Enables or disables the left-edge horizontal drag-scrub handle (default `true`).
    #[must_use]
    pub fn scrubbable(mut self, scrubbable: bool) -> Self {
        let _ = self.child_input.take();
        self.scrubbable = scrubbable;
        self
    }

    /// Marks the control invalid, rendering [`NumberInputStyle::error_border_color`].
    #[must_use]
    pub fn invalid(mut self, invalid: bool) -> Self {
        let _ = self.child_input.take();
        self.invalid = invalid;
        self
    }

    /// Disables focus participation, text editing, steppers, and drag-scrubbing.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.child_input.take();
        self.disabled = disabled;
        self
    }

    /// Enables or disables read-only mode (default `false`).
    ///
    /// Read-only inputs keep text focusable and copyable while ignoring mutations from
    /// typing, `ArrowUp`/`ArrowDown`, stepper buttons, and drag-scrubbing.
    #[must_use]
    pub fn read_only(mut self, read_only: bool) -> Self {
        let _ = self.child_input.take();
        self.read_only = read_only;
        self
    }

    /// Replaces the [`NumberInputStyle`].
    #[must_use]
    pub fn style(mut self, style: NumberInputStyle) -> Self {
        let _ = self.child_input.take();
        self.appearance = NumberInputAppearance::Explicit(Box::new(style));
        self
    }

    /// Derives the [`NumberInputStyle`] from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(NumberInputStyle::from_palette(palette))
    }

    /// Registers a callback invoked whenever a valid value change occurs (typing commit,
    /// stepping, or continuous scrubbing).
    #[must_use]
    pub fn on_change(
        mut self,
        callback: impl Fn(f64) + utils::MaybeSendSync + 'static,
    ) -> Self {
        let _ = self.child_input.take();
        self.on_change = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked when a value change finalizes (`Enter`, focus loss,
    /// `ArrowUp`/`ArrowDown`, stepper click, or scrub release).
    #[must_use]
    pub fn on_commit(
        mut self,
        callback: impl Fn(f64) + utils::MaybeSendSync + 'static,
    ) -> Self {
        let _ = self.child_input.take();
        self.on_commit = Some(Arc::new(callback));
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

    #[must_use]
    fn configure_input_style(&self, input: TextInput) -> TextInput {
        match &self.appearance {
            NumberInputAppearance::Inherited => {
                let base = NumberInputStyle::default();
                let text_style = if self.disabled {
                    base.text_style.color(base.disabled_text_color)
                } else {
                    base.text_style
                };
                input
                    .style(text_style)
                    .selection_color(base.selection_color)
                    .caret_color(base.caret_color)
                    .color_resolver(if self.disabled {
                        |ctx, colors| {
                            let palette = ctx
                                .inherited::<ControlPalette>()
                                .map_or_else(ControlPalette::default, |p| *p);
                            let style = NumberInputStyle::from_palette(&palette);
                            colors.text = style.disabled_text_color;
                            colors.selection = style.selection_color;
                            colors.caret = style.caret_color;
                        }
                    } else {
                        |ctx, colors| {
                            let palette = ctx
                                .inherited::<ControlPalette>()
                                .map_or_else(ControlPalette::default, |p| *p);
                            let style = NumberInputStyle::from_palette(&palette);
                            colors.text = style.text_style.text_color();
                            colors.selection = style.selection_color;
                            colors.caret = style.caret_color;
                        }
                    })
            }
            NumberInputAppearance::Explicit(style) => {
                let text_style = if self.disabled {
                    style.text_style.clone().color(style.disabled_text_color)
                } else {
                    style.text_style.clone()
                };
                input
                    .style(text_style)
                    .selection_color(style.selection_color)
                    .caret_color(style.caret_color)
            }
        }
    }

    #[must_use]
    fn build_inner_input(
        &self,
        text_state: &TextState,
        bridge: &Arc<Mutex<NumberBridge>>,
    ) -> TextInput {
        let submit_bridge = Arc::clone(bridge);
        let focus_bridge = Arc::clone(bridge);

        let input = TextInput::with_state(text_state.clone())
            .multiline(false)
            .disabled(self.disabled)
            .read_only(self.read_only)
            .key(INNER_INPUT_SLOT_KEY)
            .on_submit(move |raw| {
                commit_raw_text(&submit_bridge, &raw);
            })
            .on_focus_change(move |change: FocusChange| {
                let mut guard = lock_bridge(&focus_bridge);
                let was_editing = guard.editing;
                let now_editing = change.is_direct();
                guard.editing = now_editing;
                if was_editing && !now_editing {
                    let raw = guard.text_state.text();
                    drop(guard);
                    commit_raw_text(&focus_bridge, &raw);
                }
            });
        self.configure_input_style(input)
    }

    #[must_use]
    fn build_fallback_input(&self) -> TextInput {
        let input = TextInput::new(format_number(self.value, self.precision))
            .multiline(false)
            .disabled(self.disabled)
            .read_only(self.read_only)
            .key(INNER_INPUT_SLOT_KEY);
        self.configure_input_style(input)
    }
}

impl View for NumberInput {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_text = format_number(self.value, self.precision);
        let text_state = TextState::with_text(initial_text);
        let bridge = Arc::new(Mutex::new(NumberBridge {
            text_state: text_state.clone(),
            value: self.value,
            min: self.min,
            max: self.max,
            step: self.step,
            precision: self.precision,
            disabled: self.disabled,
            read_only: self.read_only,
            editing: false,
            on_change: self.on_change.clone(),
            on_commit: self.on_commit.clone(),
        }));
        let _ = self
            .child_input
            .set(self.build_inner_input(&text_state, &bridge));

        NumberInputWidget {
            bridge,
            text_state,
            appearance: self.appearance.clone(),
            scrubbable: self.scrubbable,
            invalid: self.invalid,
            disabled: self.disabled,
            read_only: self.read_only,
            hovered: false,
            focused: false,
            hovered_region: None,
            interaction: PointerInteraction::Idle,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        let input = self
            .child_input
            .get_or_init(|| self.build_fallback_input());
        children.child(input);
    }
}

struct NumberBridge {
    text_state: TextState,
    value: f64,
    min: f64,
    max: f64,
    step: f64,
    precision: Option<usize>,
    disabled: bool,
    read_only: bool,
    editing: bool,
    on_change: Option<SharedCallback<f64>>,
    on_commit: Option<SharedCallback<f64>>,
}

fn lock_bridge(bridge: &Arc<Mutex<NumberBridge>>) -> std::sync::MutexGuard<'_, NumberBridge> {
    bridge.lock().unwrap_or_else(PoisonError::into_inner)
}

fn set_text_and_collapse_end(state: &TextState, text: String) {
    let end = text.len();
    state.set_text(text);
    state.set_selection(TextSelection::collapsed(end));
}

fn commit_raw_text(bridge: &Arc<Mutex<NumberBridge>>, raw: &str) {
    let (emit_change, emit_commit, emitted_value) = {
        let mut state = lock_bridge(bridge);
        if state.disabled || state.read_only {
            let formatted = format_number(state.value, state.precision);
            set_text_and_collapse_end(&state.text_state, formatted);
            return;
        }
        match parse_finite_f64(raw) {
            Some(parsed) => {
                let clamped = clamp_number(parsed, state.min, state.max);
                let formatted = format_number(clamped, state.precision);
                set_text_and_collapse_end(&state.text_state, formatted);
                let changed = clamped != state.value;
                state.value = clamped;
                if changed {
                    (
                        state.on_change.clone(),
                        state.on_commit.clone(),
                        Some(clamped),
                    )
                } else {
                    (None, None, None)
                }
            }
            None => {
                let formatted = format_number(state.value, state.precision);
                set_text_and_collapse_end(&state.text_state, formatted);
                (None, None, None)
            }
        }
    };

    if let Some(value) = emitted_value {
        if let Some(cb) = emit_change {
            cb(value);
        }
        if let Some(cb) = emit_commit {
            cb(value);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChromeRegion {
    Scrub,
    Decrement,
    Increment,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum PointerInteraction {
    Idle,
    Stepper {
        region: ChromeRegion,
        inside: bool,
    },
    Scrub {
        start_x: f32,
        start_value: f64,
        last_emitted: f64,
        changed: bool,
    },
}

impl PointerInteraction {
    #[must_use]
    const fn is_active(self) -> bool {
        !matches!(self, Self::Idle)
    }

    #[must_use]
    const fn is_scrubbing(self) -> bool {
        matches!(self, Self::Scrub { .. })
    }

    #[must_use]
    const fn capture(self) -> PointerCapture {
        if self.is_active() {
            PointerCapture::Exclusive
        } else {
            PointerCapture::None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct InputChrome {
    background: Color,
    disabled_background: Color,
    border_color: Color,
    hover_border_color: Color,
    focused_border_color: Color,
    error_border_color: Color,
    border_width: f32,
    focused_border_width: f32,
    radius: CornerRadius,
    disabled: bool,
    invalid: bool,
}

impl InputChrome {
    #[must_use]
    fn from_style(style: &NumberInputStyle, disabled: bool, invalid: bool) -> Self {
        Self {
            background: style.background,
            disabled_background: style.disabled_background,
            border_color: style.border_color,
            hover_border_color: style.hover_border_color,
            focused_border_color: style.focused_border_color,
            error_border_color: style.error_border_color,
            border_width: sanitize_non_negative(style.border_width),
            focused_border_width: sanitize_non_negative(style.focused_border_width),
            radius: style.radius,
            disabled,
            invalid,
        }
    }

    #[must_use]
    fn active_border_width(&self, focused: bool) -> f32 {
        if !self.disabled && focused {
            self.focused_border_width
        } else {
            self.border_width
        }
    }

    #[must_use]
    fn resolve_box_shape(&self, hovered: bool, focused: bool) -> ShapeStyle {
        let bg = if self.disabled {
            self.disabled_background
        } else {
            self.background
        };
        let border_color = if self.disabled {
            self.border_color
        } else if self.invalid {
            self.error_border_color
        } else if focused {
            self.focused_border_color
        } else if hovered {
            self.hover_border_color
        } else {
            self.border_color
        };
        let border_width = self.active_border_width(focused);
        let mut shape = ShapeStyle::rounded_corners(self.radius).fill(bg);
        if border_width > 0.0 {
            shape = shape.stroke(border_width, border_color);
        }
        shape
    }
}

#[derive(Debug, Clone, Copy)]
struct NumberGeometry {
    scrub_w: f32,
    dec_x: f32,
    dec_w: f32,
    inc_x: f32,
    inc_w: f32,
    text_x: f32,
    text_w: f32,
    height: f32,
}

impl NumberGeometry {
    #[must_use]
    fn compute(bounds: Bounds, style: &NumberInputStyle, scrubbable: bool) -> Option<Self> {
        if !has_positive_xy(bounds) {
            return None;
        }
        let w = sanitize_non_negative(bounds.x);
        let h = sanitize_non_negative(bounds.y);
        let raw_scrub = if scrubbable {
            sanitize_non_negative(style.scrub_width)
        } else {
            0.0
        };
        let raw_stepper = sanitize_non_negative(style.stepper_width);
        let raw_chrome = raw_scrub + 2.0 * raw_stepper;

        // Scale chrome widths down proportionally if the allocated width is narrower than chrome.
        let (scrub_w, stepper_w) = if raw_chrome > w && raw_chrome > 0.0 {
            let scale = w / raw_chrome;
            (raw_scrub * scale, raw_stepper * scale)
        } else {
            (raw_scrub, raw_stepper)
        };

        let inc_w = stepper_w;
        let dec_w = stepper_w;
        let inc_x = (w - inc_w).max(scrub_w);
        let dec_x = (inc_x - dec_w).max(scrub_w);

        let pad_l = style.padding.left();
        let pad_r = style.padding.right();
        let text_area_w = (dec_x - scrub_w).max(0.0);
        let text_x = scrub_w + pad_l.min(text_area_w);
        let text_w = (text_area_w - pad_l - pad_r).max(0.0);

        Some(Self {
            scrub_w,
            dec_x,
            dec_w,
            inc_x,
            inc_w,
            text_x,
            text_w,
            height: h,
        })
    }

    #[must_use]
    fn region_at(&self, pos: [f32; 2]) -> Option<ChromeRegion> {
        let [x, y] = pos;
        if !x.is_finite() || !y.is_finite() || !(0.0..=self.height).contains(&y) {
            return None;
        }
        if self.scrub_w > 0.0 && (0.0..self.scrub_w).contains(&x) {
            Some(ChromeRegion::Scrub)
        } else if self.dec_w > 0.0 && (self.dec_x..self.inc_x).contains(&x) {
            Some(ChromeRegion::Decrement)
        } else if self.inc_w > 0.0 && (self.inc_x..=(self.inc_x + self.inc_w)).contains(&x) {
            Some(ChromeRegion::Increment)
        } else {
            None
        }
    }
}

struct NumberInputWidget {
    bridge: Arc<Mutex<NumberBridge>>,
    text_state: TextState,
    appearance: NumberInputAppearance,
    scrubbable: bool,
    invalid: bool,
    disabled: bool,
    read_only: bool,
    hovered: bool,
    focused: bool,
    hovered_region: Option<ChromeRegion>,
    interaction: PointerInteraction,
}

impl NumberInputWidget {
    #[must_use]
    fn is_editable(&self) -> bool {
        !self.disabled && !self.read_only
    }

    /// Reads the current numeric baseline: if the text buffer currently parses as a valid
    /// finite number, uses that so stepping/scrubbing builds seamlessly on in-progress edits;
    /// otherwise uses the last authoritative numeric value.
    fn current_numeric_base(&self) -> f64 {
        let state = lock_bridge(&self.bridge);
        if let Some(parsed) = parse_finite_f64(&state.text_state.text()) {
            clamp_number(parsed, state.min, state.max)
        } else {
            state.value
        }
    }

    fn apply_step_and_commit(&self, direction: f64) {
        let (emit_change, emit_commit, emitted) = {
            let mut state = lock_bridge(&self.bridge);
            if state.disabled || state.read_only {
                return;
            }
            let base = if let Some(parsed) = parse_finite_f64(&state.text_state.text()) {
                clamp_number(parsed, state.min, state.max)
            } else {
                state.value
            };
            let next = clamp_number(base + direction * state.step, state.min, state.max);
            let formatted = format_number(next, state.precision);
            set_text_and_collapse_end(&state.text_state, formatted);
            let changed = next != state.value;
            state.value = next;
            if changed {
                (state.on_change.clone(), state.on_commit.clone(), Some(next))
            } else {
                (None, None, None)
            }
        };

        if let Some(value) = emitted {
            if let Some(cb) = emit_change {
                cb(value);
            }
            if let Some(cb) = emit_commit {
                cb(value);
            }
        }
    }

    fn apply_scrub_to(&self, start_value: f64, dx: f32) -> (f64, Option<SharedCallback<f64>>) {
        let steps = f64::from((sanitize_finite(dx, 0.0) / SCRUB_PIXELS_PER_STEP).trunc());
        let mut state = lock_bridge(&self.bridge);
        let next = clamp_number(start_value + steps * state.step, state.min, state.max);
        let formatted = format_number(next, state.precision);
        set_text_and_collapse_end(&state.text_state, formatted);
        state.value = next;
        (next, state.on_change.clone())
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        let style = self.appearance.layout_style();
        let Some(geom) = NumberGeometry::compute(bounds, &style, self.scrubbable) else {
            return InputEffect::default();
        };

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if !self.is_editable() {
                    return InputEffect::default();
                }
                let Some(pos) = event.mouse_position() else {
                    return InputEffect::default();
                };
                match geom.region_at(pos) {
                    Some(ChromeRegion::Scrub) => {
                        let base = self.current_numeric_base();
                        self.interaction = PointerInteraction::Scrub {
                            start_x: pos[0],
                            start_value: base,
                            last_emitted: base,
                            changed: false,
                        };
                        self.hovered_region = Some(ChromeRegion::Scrub);
                        InputEffect {
                            dirty: Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::Exclusive,
                        }
                    }
                    Some(region @ (ChromeRegion::Decrement | ChromeRegion::Increment)) => {
                        self.interaction = PointerInteraction::Stepper {
                            region,
                            inside: true,
                        };
                        self.hovered_region = Some(region);
                        InputEffect {
                            dirty: Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::Exclusive,
                        }
                    }
                    None => InputEffect::default(),
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                let prev = self.interaction;
                self.interaction = PointerInteraction::Idle;
                match prev {
                    PointerInteraction::Idle => InputEffect::default(),
                    PointerInteraction::Stepper { region, .. } => {
                        let released_inside = event
                            .mouse_position()
                            .is_some_and(|pos| geom.region_at(pos) == Some(region));
                        if released_inside && self.is_editable() {
                            let dir = match region {
                                ChromeRegion::Decrement => -1.0,
                                ChromeRegion::Increment => 1.0,
                                ChromeRegion::Scrub => 0.0,
                            };
                            if dir != 0.0 {
                                self.apply_step_and_commit(dir);
                            }
                        }
                        InputEffect {
                            dirty: Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        }
                    }
                    PointerInteraction::Scrub {
                        start_x,
                        start_value,
                        mut last_emitted,
                        mut changed,
                    } => {
                        if let Some([local_x, _]) = event.mouse_position() {
                            let (next, on_change) = self.apply_scrub_to(start_value, local_x - start_x);
                            if next != last_emitted {
                                last_emitted = next;
                                changed = true;
                                if let Some(cb) = on_change {
                                    cb(next);
                                }
                            }
                        }
                        if changed {
                            let on_commit = lock_bridge(&self.bridge).on_commit.clone();
                            if let Some(cb) = on_commit {
                                cb(last_emitted);
                            }
                        }
                        InputEffect {
                            dirty: Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture: PointerCapture::None,
                        }
                    }
                }
            }
            None | Some(MouseInput::Moved { .. }) => match self.interaction {
                PointerInteraction::Scrub {
                    start_x,
                    start_value,
                    last_emitted,
                    changed,
                } => {
                    if let Some([local_x, _]) = event.mouse_position() {
                        let (next, on_change) =
                            self.apply_scrub_to(start_value, local_x - start_x);
                        if next != last_emitted {
                            self.interaction = PointerInteraction::Scrub {
                                start_x,
                                start_value,
                                last_emitted: next,
                                changed: true,
                            };
                            if let Some(cb) = on_change {
                                cb(next);
                            }
                            return InputEffect {
                                dirty: Dirty::RENDER,
                                propagation: Propagation::Stop,
                                capture: PointerCapture::Exclusive,
                            };
                        }
                        self.interaction = PointerInteraction::Scrub {
                            start_x,
                            start_value,
                            last_emitted,
                            changed,
                        };
                    }
                    InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::Exclusive,
                    }
                }
                PointerInteraction::Stepper { region, inside } => {
                    let now_inside = event
                        .mouse_position()
                        .is_some_and(|pos| geom.region_at(pos) == Some(region));
                    self.interaction = PointerInteraction::Stepper {
                        region,
                        inside: now_inside,
                    };
                    InputEffect {
                        dirty: if now_inside != inside {
                            Dirty::RENDER
                        } else {
                            Dirty::empty()
                        },
                        propagation: Propagation::Stop,
                        capture: PointerCapture::Exclusive,
                    }
                }
                PointerInteraction::Idle => {
                    let next_region = if self.hovered && self.is_editable() {
                        event.mouse_position().and_then(|pos| geom.region_at(pos))
                    } else {
                        None
                    };
                    let dirty = if self.hovered_region != next_region {
                        self.hovered_region = next_region;
                        Dirty::RENDER
                    } else {
                        Dirty::empty()
                    };
                    InputEffect {
                        dirty,
                        propagation: Propagation::Continue,
                        capture: PointerCapture::None,
                    }
                }
            },
            _ if self.interaction.is_active() => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: self.interaction.capture(),
            },
            _ => InputEffect::default(),
        }
    }

    fn handle_preview_keyboard(&mut self, key: &KeyInput) -> InputEffect {
        if !self.focused || !self.is_editable() {
            return InputEffect::default();
        }
        if !matches!(key.state(), ElementState::Pressed(_)) {
            return InputEffect::default();
        }
        if key.ctrl_held() || key.alt_held() || key.super_held() {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture: self.interaction.capture(),
            };
        }

        let direction = match key.logical_key() {
            Key::Named(NamedKey::ArrowUp) => 1.0,
            Key::Named(NamedKey::ArrowDown) => -1.0,
            _ => {
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: self.interaction.capture(),
                };
            }
        };

        self.apply_step_and_commit(direction);
        InputEffect {
            dirty: Dirty::RENDER,
            propagation: Propagation::Stop,
            capture: self.interaction.capture(),
        }
    }

    fn region_highlight_color(
        &self,
        style: &NumberInputStyle,
        region: ChromeRegion,
    ) -> Option<Color> {
        if !self.is_editable() {
            return None;
        }
        let pressed = match self.interaction {
            PointerInteraction::Stepper {
                region: r,
                inside: true,
            } => r == region,
            PointerInteraction::Scrub { .. } => region == ChromeRegion::Scrub,
            _ => false,
        };
        if pressed {
            Some(style.stepper_pressed_bg)
        } else if self.hovered_region == Some(region) {
            Some(style.stepper_hover_bg)
        } else {
            None
        }
    }
}

impl Widget for NumberInputWidget {
    type V = NumberInput;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let prev_layout = self.appearance.layout_style();
        let next_layout = view.appearance.layout_style();
        let layout_changed = prev_layout.padding != next_layout.padding
            || prev_layout.stepper_width != next_layout.stepper_width
            || prev_layout.scrub_width != next_layout.scrub_width
            || self.scrubbable != view.scrubbable;

        let render_changed = self.appearance != view.appearance
            || self.disabled != view.disabled
            || self.read_only != view.read_only
            || self.invalid != view.invalid;

        {
            let mut state = lock_bridge(&self.bridge);
            state.min = view.min;
            state.max = view.max;
            state.step = view.step;
            state.precision = view.precision;
            state.disabled = view.disabled;
            state.read_only = view.read_only;
            state.on_change = view.on_change.clone();
            state.on_commit = view.on_commit.clone();
            state.value = view.value;
            if !state.editing {
                let formatted = format_number(view.value, view.precision);
                state.text_state.set_text(formatted);
            }
        }

        let _ = view
            .child_input
            .set(view.build_inner_input(&self.text_state, &self.bridge));

        if (!self.disabled && view.disabled) || (!self.read_only && view.read_only) {
            self.interaction = PointerInteraction::Idle;
            self.hovered_region = None;
        }

        self.appearance = view.appearance.clone();
        self.scrubbable = view.scrubbable;
        self.invalid = view.invalid;
        self.disabled = view.disabled;
        self.read_only = view.read_only;

        let mut dirty = Dirty::empty();
        if layout_changed {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if render_changed {
            dirty |= Dirty::RENDER;
        }
        dirty
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::None
    }

    fn cursor(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> Option<CursorIcon> {
        if self.disabled {
            return None;
        }
        if self.interaction.is_scrubbing() {
            return Some(CursorIcon::Grabbing);
        }
        let style = self.appearance.layout_style();
        if let Some(geom) = NumberGeometry::compute(bounds, &style, self.scrubbable)
            && let Some(pos) = ray.intersect_xy()
        {
            match geom.region_at(pos) {
                Some(ChromeRegion::Scrub) if self.is_editable() => {
                    return Some(CursorIcon::ResizeHorizontal);
                }
                Some(ChromeRegion::Decrement | ChromeRegion::Increment) if self.is_editable() => {
                    return Some(CursorIcon::Pointer);
                }
                Some(_) => return Some(CursorIcon::Default),
                None => {}
            }
        }
        Some(CursorIcon::Text)
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, ctx: &mut Context<'_>) -> bool {
        let radius = self.appearance.layout_style().radius;
        ShapeStyle::rounded_corners(radius).hit_test(bounds, ray, ctx)
    }

    fn preview_input(
        &mut self,
        _bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::Keyboard(key) => self.handle_preview_keyboard(key),
            _ => InputEffect::default(),
        }
    }

    fn input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        _ctx: &mut Context<'_>,
    ) -> InputEffect {
        match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(bounds, event, *mouse_event),
            _ => InputEffect::default(),
        }
    }

    fn notify(&mut self, event: WidgetEvent, _ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::HoverChanged(presence) => {
                let next = presence.is_within();
                let mut dirty = Dirty::empty();
                if self.hovered != next {
                    self.hovered = next;
                    if !self.disabled {
                        dirty |= Dirty::RENDER;
                    }
                }
                if !self.hovered && self.hovered_region.take().is_some() {
                    dirty |= Dirty::RENDER;
                }
                dirty
            }
            WidgetEvent::FocusChanged { presence, .. } => {
                let next = presence.is_within();
                if self.focused != next {
                    self.focused = next;
                    if !self.disabled {
                        return Dirty::RENDER;
                    }
                }
                Dirty::empty()
            }
            WidgetEvent::CaptureLost => {
                if self.interaction.is_active() {
                    self.interaction = PointerInteraction::Idle;
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                }
            }
            WidgetEvent::ActiveChanged(_) => Dirty::empty(),
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let style = self.appearance.layout_style();
        let scrub_w = if self.scrubbable {
            sanitize_non_negative(style.scrub_width)
        } else {
            0.0
        };
        let stepper_total_w = 2.0 * sanitize_non_negative(style.stepper_width);
        let pad_h = style.padding.horizontal();
        let pad_v = style.padding.vertical();
        let extra_w = scrub_w + stepper_total_w + pad_h;

        let [_, max_x] = sanitize_range(constraints.x);
        let inner_max_x = if sanitize_limit(max_x).is_finite() {
            (max_x - extra_w).max(0.0)
        } else {
            Constraints::UNBOUNDED
        };
        let child_constraints = Constraints::new(
            [0.0, inner_max_x],
            [0.0, Constraints::UNBOUNDED],
            constraints.z,
        );

        let mut child_m = Measured::default();
        let mut seen = false;
        children.for_each(|_, mut child| {
            let m = child.measure(child_constraints, ctx);
            if !seen {
                seen = true;
                child_m = m;
            }
        });

        let height = (sanitize_non_negative(child_m.preferred.y) + pad_v).max(MIN_CONTROL_HEIGHT);
        let min_w = extra_w + MIN_TEXT_AREA_WIDTH;
        let pref_w = (sanitize_non_negative(child_m.preferred.x) + extra_w)
            .max(DEFAULT_PREFERRED_WIDTH)
            .max(min_w);

        sanitize_measured(
            Bounds::new(min_w, height, child_m.min.z),
            Bounds::new(pref_w, height, child_m.preferred.z),
            Bounds::new(Constraints::UNBOUNDED, height, child_m.max.z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let z = sanitize_non_negative(bounds.z);
        let style = self.appearance.layout_style();
        let Some(geom) = NumberGeometry::compute(bounds, &style, self.scrubbable) else {
            children.for_each(|_, mut child| {
                child.layout(Position::default(), ctx);
            });
            return LayoutEffect::Unchanged;
        };

        let inner_constraints = Constraints::new(
            [geom.text_w, geom.text_w],
            [0.0, Constraints::UNBOUNDED],
            [0.0, z],
        );

        let pad_v = style.padding.vertical();
        children.for_each(|_, mut child| {
            let m = child.measure(inner_constraints, ctx);
            let avail_h = (geom.height - pad_v).max(0.0);
            let line_h = sanitize_non_negative(m.preferred.y);
            let text_h = if line_h > 0.0 {
                line_h.min(geom.height)
            } else {
                avail_h.min(geom.height)
            };
            let text_y = ((geom.height - text_h) * 0.5).max(0.0);
            child.layout(
                Position {
                    bounds: Bounds::new(geom.text_w, text_h, z),
                    affine: Matrix4::new_translation(&Vector3::new(geom.text_x, text_y, 0.0)),
                },
                ctx,
            );
        });

        LayoutEffect::Unchanged
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        let mut draw = Draw::default();
        let style = self.appearance.resolve(ctx);
        let chrome = InputChrome::from_style(&style, self.disabled, self.invalid);
        chrome
            .resolve_box_shape(self.hovered, self.focused)
            .paint(bounds, ctx, &mut PaintSink::new(&mut draw));

        let Some(geom) = NumberGeometry::compute(bounds, &style, self.scrubbable) else {
            return draw;
        };

        let inset = chrome.active_border_width(self.focused);
        let inner_h = (geom.height - 2.0 * inset).max(0.0);
        let clamped_r = chrome.radius.clamped(bounds.x, bounds.y);
        let icon_color = if self.disabled {
            style.disabled_icon_color
        } else {
            style.icon_color
        };

        // 1. Scrub handle background, grip dots (⋮), and right hairline divider.
        if geom.scrub_w > 0.0 {
            if let Some(bg) = self.region_highlight_color(&style, ChromeRegion::Scrub) {
                let w = (geom.scrub_w - inset).max(0.0);
                if w > 0.0 && inner_h > 0.0 {
                    let radii = CornerRadius::new(
                        (clamped_r.top_left() - inset).max(0.0),
                        0.0,
                        0.0,
                        (clamped_r.bottom_left() - inset).max(0.0),
                    );
                    let fill = ShapeStyle::rounded_corners(radii).fill(bg);
                    paint_visual_at(&fill, Bounds::xy(w, inner_h), [inset, inset], ctx, &mut draw);
                }
            }

            // Three stacked vertical dots centered in the scrub handle.
            let dot_d = 2.5_f32.min(geom.scrub_w * 0.35).min(geom.height * 0.16);
            if dot_d > 0.0 {
                let dot_shape = ShapeStyle::circle().fill(icon_color);
                let cx = geom.scrub_w * 0.5;
                let cy = geom.height * 0.5;
                let spacing = (dot_d * 2.0).min(geom.height * 0.24);
                for offset_y in [-spacing, 0.0, spacing] {
                    paint_visual_at(
                        &dot_shape,
                        Bounds::xy(dot_d, dot_d),
                        [cx - dot_d * 0.5, cy + offset_y - dot_d * 0.5],
                        ctx,
                        &mut draw,
                    );
                }
            }

            if inner_h > 0.0 {
                let sep = ShapeStyle::rect().fill(style.border_color);
                paint_visual_at(
                    &sep,
                    Bounds::xy(DIVIDER_THICKNESS, inner_h),
                    [geom.scrub_w, inset],
                    ctx,
                    &mut draw,
                );
            }
        }

        // 2. Decrement (−) button background, left hairline divider, and minus glyph.
        if geom.dec_w > 0.0 {
            if let Some(bg) = self.region_highlight_color(&style, ChromeRegion::Decrement)
                && inner_h > 0.0
            {
                let fill = ShapeStyle::rect().fill(bg);
                paint_visual_at(
                    &fill,
                    Bounds::xy(geom.dec_w, inner_h),
                    [geom.dec_x, inset],
                    ctx,
                    &mut draw,
                );
            }

            if inner_h > 0.0 {
                let sep = ShapeStyle::rect().fill(style.border_color);
                paint_visual_at(
                    &sep,
                    Bounds::xy(DIVIDER_THICKNESS, inner_h),
                    [geom.dec_x, inset],
                    ctx,
                    &mut draw,
                );
            }

            let bar_w = 10.0_f32.min(geom.dec_w * 0.5);
            let bar_h = 1.6_f32.min(geom.height * 0.2);
            if bar_w > 0.0 && bar_h > 0.0 {
                let minus = ShapeStyle::rounded(bar_h * 0.5).fill(icon_color);
                paint_visual_at(
                    &minus,
                    Bounds::xy(bar_w, bar_h),
                    [
                        geom.dec_x + (geom.dec_w - bar_w) * 0.5,
                        (geom.height - bar_h) * 0.5,
                    ],
                    ctx,
                    &mut draw,
                );
            }
        }

        // 3. Increment (+) button background, left hairline divider, and plus glyph.
        if geom.inc_w > 0.0 {
            if let Some(bg) = self.region_highlight_color(&style, ChromeRegion::Increment) {
                let w = (geom.inc_w - inset).max(0.0);
                if w > 0.0 && inner_h > 0.0 {
                    let radii = CornerRadius::new(
                        0.0,
                        (clamped_r.top_right() - inset).max(0.0),
                        (clamped_r.bottom_right() - inset).max(0.0),
                        0.0,
                    );
                    let fill = ShapeStyle::rounded_corners(radii).fill(bg);
                    paint_visual_at(
                        &fill,
                        Bounds::xy(w, inner_h),
                        [geom.inc_x, inset],
                        ctx,
                        &mut draw,
                    );
                }
            }

            if inner_h > 0.0 {
                let sep = ShapeStyle::rect().fill(style.border_color);
                paint_visual_at(
                    &sep,
                    Bounds::xy(DIVIDER_THICKNESS, inner_h),
                    [geom.inc_x, inset],
                    ctx,
                    &mut draw,
                );
            }

            let bar_len = 10.0_f32.min(geom.inc_w * 0.5).min(geom.height * 0.5);
            let bar_thick = 1.6_f32.min(geom.height * 0.2);
            if bar_len > 0.0 && bar_thick > 0.0 {
                let bar = ShapeStyle::rounded(bar_thick * 0.5).fill(icon_color);
                let cx = geom.inc_x + geom.inc_w * 0.5;
                let cy = geom.height * 0.5;
                paint_visual_at(
                    &bar,
                    Bounds::xy(bar_len, bar_thick),
                    [cx - bar_len * 0.5, cy - bar_thick * 0.5],
                    ctx,
                    &mut draw,
                );
                paint_visual_at(
                    &bar,
                    Bounds::xy(bar_thick, bar_len),
                    [cx - bar_thick * 0.5, cy - bar_len * 0.5],
                    ctx,
                    &mut draw,
                );
            }
        }

        draw
    }
}

fn sanitize_number_range(range: RangeInclusive<f64>) -> (f64, f64) {
    let start = *range.start();
    let end = *range.end();
    let start = if start.is_nan() {
        f64::NEG_INFINITY
    } else {
        start
    };
    let end = if end.is_nan() { f64::INFINITY } else { end };
    if start <= end {
        (start, end)
    } else {
        (end, start)
    }
}

fn clamp_number(value: f64, min: f64, max: f64) -> f64 {
    let fallback = if min.is_finite() {
        min
    } else if max.is_finite() {
        max
    } else {
        0.0
    };
    let finite = if value.is_finite() { value } else { fallback };
    let clamped = finite.clamp(min, max);
    let clamped = if clamped.is_finite() {
        clamped
    } else {
        fallback
    };
    if clamped == 0.0 { 0.0 } else { clamped }
}

fn parse_finite_f64(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let parsed = trimmed.parse::<f64>().ok()?;
    parsed.is_finite().then_some(parsed)
}

fn format_number(value: f64, precision: Option<usize>) -> String {
    let v = if !value.is_finite() || value == 0.0 {
        0.0
    } else {
        value
    };
    if let Some(p) = precision {
        let p = p.min(MAX_FORMAT_PRECISION);
        let formatted = format!("{v:.p$}");
        // Normalize negative zero strings like "-0" or "-0.00" produced by rounding small negatives.
        if let Some(rest) = formatted.strip_prefix('-')
            && rest.bytes().all(|b| b == b'0' || b == b'.')
        {
            return rest.to_owned();
        }
        return formatted;
    }

    if v.abs() >= 1e15 || (v != 0.0 && v.abs() < 1e-6) {
        return format!("{v}");
    }

    let mut s = format!("{v:.10}");
    if s.contains('.') {
        while s.ends_with('0') {
            s.pop();
        }
        if s.ends_with('.') {
            s.pop();
        }
    }
    if s == "-0" {
        String::from("0")
    } else {
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventState, KeyboardState, Location, Modifiers,
    };

    use crate::model::{GenericFamily, TextEngine};

    fn test_services() -> Services {
        let mut services = Services::new();
        let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        let engine = if let Ok(bytes) = std::fs::read(&font_path) {
            let engine = TextEngine::empty();
            let count = engine.register_font_bytes(bytes);
            assert!(count > 0);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            engine
        } else {
            TextEngine::new()
        };
        services.insert_resource(engine);
        services
    }

    fn setup_tree<V: View>(view: &V, bounds: Bounds) -> (Tree, Services, FrameEnv) {
        let env = FrameEnv::default();
        let mut services = test_services();
        let mut tree = Tree::new();
        tree.update(view, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, bounds, env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        (tree, services, env)
    }

    fn move_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = input::input(tree, &ev, env, services);
    }

    fn press_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press");
        let _ = input::input(tree, &ev, env, services);
    }

    fn release_mouse(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        env: FrameEnv,
        services: &mut Services,
    ) {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("release");
        let _ = input::input(tree, &ev, env, services);
    }

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        move_mouse(device, tree, pos, env, services);
        press_mouse(device, tree, env, services);
        release_mouse(device, tree, env, services);
    }

    fn press_key(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        code: Code,
        logical_key: Key,
        text: Option<&str>,
        env: FrameEnv,
        services: &mut Services,
    ) -> InputEffect {
        let ev = device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key,
                text: text.map(str::to_owned),
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("key");
        input::input(tree, &ev, env, services)
    }

    #[test]
    fn formatting_clamping_sanitization_and_palette() {
        assert_eq!(format_number(42.0, None), "42");
        assert_eq!(format_number(-0.0, None), "0");
        assert_eq!(format_number(0.1 + 0.2, None), "0.3");
        assert_eq!(format_number(12.3, Some(2)), "12.30");
        assert_eq!(format_number(-0.001, Some(2)), "0.00");

        let light = ControlPalette::light();
        let input_view = NumberInput::new(f64::NAN)
            .range(50.0..=10.0)
            .step(-2.0)
            .precision(1)
            .palette(&light)
            .key(3)
            .label("qty");
        assert_eq!(input_view.min, 10.0);
        assert_eq!(input_view.max, 50.0);
        assert_eq!(input_view.value, 10.0);
        assert_eq!(input_view.step, 1.0);
        assert_eq!(
            input_view.appearance,
            NumberInputAppearance::Explicit(Box::new(NumberInputStyle::from_palette(&light)))
        );
        assert_eq!(View::key(&input_view), Some(3));
        assert_eq!(View::label(&input_view), Some("qty"));
        assert!(format!("{input_view:?}").contains("NumberInput"));
    }

    #[test]
    fn stepper_buttons_and_scrub_handle_emit_clamped_values() {
        let changes = Arc::new(Mutex::new(Vec::<f64>::new()));
        let commits = Arc::new(Mutex::new(Vec::<f64>::new()));
        let changes_c = Arc::clone(&changes);
        let commits_c = Arc::clone(&commits);

        // Width = 200.0, scrub_width = 18.0 -> scrub in [0, 18), dec in [144, 172), inc in [172, 200].
        let view = NumberInput::new(10.0)
            .range(0.0..=20.0)
            .step(2.0)
            .on_change(move |v| changes_c.lock().expect("changes").push(v))
            .on_commit(move |v| commits_c.lock().expect("commits").push(v));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(200.0, 32.0));
        let mut device = DeviceEventState::default();

        // Hover over increment (+) sets Pointer cursor; clicking increments 10 -> 12.
        move_mouse(&mut device, &mut tree, [186.0, 16.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Pointer);
        click_at(&mut device, &mut tree, [186.0, 16.0], env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![12.0]);
        assert_eq!(*commits.lock().expect("commits"), vec![12.0]);

        // Click decrement (−) -> 12 -> 10.
        click_at(&mut device, &mut tree, [158.0, 16.0], env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![12.0, 10.0]);
        assert_eq!(*commits.lock().expect("commits"), vec![12.0, 10.0]);

        // Hover over scrub handle sets ResizeHorizontal cursor; dragging +12px = +3 steps (+6) -> 16.
        move_mouse(&mut device, &mut tree, [9.0, 16.0], env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::ResizeHorizontal);
        press_mouse(&mut device, &mut tree, env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Grabbing);
        move_mouse(&mut device, &mut tree, [21.0, 16.0], env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![12.0, 10.0, 16.0]);
        assert_eq!(*commits.lock().expect("commits"), vec![12.0, 10.0]);
        release_mouse(&mut device, &mut tree, env, &mut services);
        assert_eq!(*commits.lock().expect("commits"), vec![12.0, 10.0, 16.0]);
    }

    #[test]
    fn text_editing_allows_intermediate_commits_valid_rolls_back_invalid_and_arrow_steps() {
        let changes = Arc::new(Mutex::new(Vec::<f64>::new()));
        let commits = Arc::new(Mutex::new(Vec::<f64>::new()));
        let changes_c = Arc::clone(&changes);
        let commits_c = Arc::clone(&commits);

        let view = NumberInput::new(5.0)
            .range(-50.0..=50.0)
            .step(2.5)
            .on_change(move |v| changes_c.lock().expect("changes").push(v))
            .on_commit(move |v| commits_c.lock().expect("commits").push(v));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(200.0, 32.0));
        let mut device = DeviceEventState::default();

        // Tab focuses the embedded TextInput.
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            None,
            env,
            &mut services,
        );

        // ArrowUp increments 5.0 -> 7.5 and commits immediately.
        let up_eff = press_key(
            &mut device,
            &mut tree,
            Code::ArrowUp,
            Key::Named(NamedKey::ArrowUp),
            None,
            env,
            &mut services,
        );
        assert_eq!(up_eff.propagation, Propagation::Stop);
        let _ = poll::poll(&mut tree, env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![7.5]);
        assert_eq!(*commits.lock().expect("commits"), vec![7.5]);

        // Alt+ArrowUp must NOT step the value (modifier guard in preview_input), and
        // Alt+1 global shortcuts must propagate with Propagation::Continue.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::ALT,
        )));
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::ArrowUp,
            Key::Named(NamedKey::ArrowUp),
            None,
            env,
            &mut services,
        );
        assert_eq!(*changes.lock().expect("changes"), vec![7.5]);
        let alt_shortcut_eff = press_key(
            &mut device,
            &mut tree,
            Code::Digit1,
            Key::Character("1".into()),
            None,
            env,
            &mut services,
        );
        assert_eq!(alt_shortcut_eff.propagation, Propagation::Continue);
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::empty(),
        )));

        #[cfg(target_os = "macos")]
        let primary_mod = Modifiers::SUPER;
        #[cfg(not(target_os = "macos"))]
        let primary_mod = Modifiers::CONTROL;

        // Replace text with intermediate "-" then "12.5" and press Enter.
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            primary_mod,
        )));
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("a".into()),
            None,
            env,
            &mut services,
        );
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::empty(),
        )));
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Minus,
            Key::Character("-".into()),
            Some("-"),
            env,
            &mut services,
        );
        // Intermediate "-" should NOT emit on_change yet!
        assert_eq!(*changes.lock().expect("changes"), vec![7.5]);

        for (code, ch) in [
            (Code::Digit1, "1"),
            (Code::Digit2, "2"),
            (Code::Period, "."),
            (Code::Digit5, "5"),
        ] {
            let _ = press_key(
                &mut device,
                &mut tree,
                code,
                Key::Character(ch.into()),
                Some(ch),
                env,
                &mut services,
            );
        }
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            None,
            env,
            &mut services,
        );
        assert_eq!(*changes.lock().expect("changes"), vec![7.5, -12.5]);
        assert_eq!(*commits.lock().expect("commits"), vec![7.5, -12.5]);

        // Typing invalid "xyz" and pressing Enter rolls back without emitting!
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            primary_mod,
        )));
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("a".into()),
            None,
            env,
            &mut services,
        );
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::empty(),
        )));
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::KeyX,
            Key::Character("x".into()),
            Some("x"),
            env,
            &mut services,
        );
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Enter,
            Key::Named(NamedKey::Enter),
            None,
            env,
            &mut services,
        );
        assert_eq!(*changes.lock().expect("changes"), vec![7.5, -12.5]);
        assert_eq!(*commits.lock().expect("commits"), vec![7.5, -12.5]);
    }

    #[test]
    fn focus_loss_commits_valid_edit_and_rolls_back_invalid_edit() {
        let changes = Arc::new(Mutex::new(Vec::<f64>::new()));
        let commits = Arc::new(Mutex::new(Vec::<f64>::new()));
        let changes_c = Arc::clone(&changes);
        let commits_c = Arc::clone(&commits);

        let view = NumberInput::new(10.0)
            .range(0.0..=100.0)
            .on_change(move |v| changes_c.lock().expect("changes").push(v))
            .on_commit(move |v| commits_c.lock().expect("commits").push(v));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(200.0, 32.0));
        let mut device = DeviceEventState::default();

        // Focus via Tab, select all, type "250" (exceeds max=100), then click outside to blur.
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            None,
            env,
            &mut services,
        );

        #[cfg(target_os = "macos")]
        let primary_mod = Modifiers::SUPER;
        #[cfg(not(target_os = "macos"))]
        let primary_mod = Modifiers::CONTROL;

        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            primary_mod,
        )));
        let _ = press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("a".into()),
            None,
            env,
            &mut services,
        );
        let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::empty(),
        )));
        for (code, ch) in [(Code::Digit2, "2"), (Code::Digit5, "5"), (Code::Digit0, "0")] {
            let _ = press_key(
                &mut device,
                &mut tree,
                code,
                Key::Character(ch.into()),
                Some(ch),
                env,
                &mut services,
            );
        }

        // Click outside the control to trigger focus loss -> parses 250, clamps to 100, commits.
        click_at(&mut device, &mut tree, [500.0, 500.0], env, &mut services);
        assert_eq!(*changes.lock().expect("changes"), vec![100.0]);
        assert_eq!(*commits.lock().expect("commits"), vec![100.0]);
    }

    #[test]
    fn disabled_read_only_and_invalid_border_work_cleanly() {
        let valid = NumberInput::new(10.0);
        let invalid = NumberInput::new(10.0).invalid(true);

        let (mut tree, mut services, env) = setup_tree(&valid, Bounds::xy(200.0, 32.0));
        let valid_scene = render::render(&mut tree, env, &mut services).expect("render");
        let valid_border = valid_scene.phases[0].objects[1].texture;

        tree.update(&invalid, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        let invalid_scene = render::render(&mut tree, env, &mut services).expect("render");
        assert_ne!(
            invalid_scene.phases[0].objects[1].texture, valid_border,
            "invalid(true) should paint error_border_color"
        );

        // Read-only ignores stepper clicks.
        let changes = Arc::new(Mutex::new(Vec::<f64>::new()));
        let changes_c = Arc::clone(&changes);
        let ro = NumberInput::new(10.0)
            .read_only(true)
            .on_change(move |v| changes_c.lock().expect("changes").push(v));
        let (mut tree_ro, mut services_ro, env_ro) = setup_tree(&ro, Bounds::xy(200.0, 32.0));
        let mut device = DeviceEventState::default();
        click_at(
            &mut device,
            &mut tree_ro,
            [186.0, 16.0],
            env_ro,
            &mut services_ro,
        );
        assert!(changes.lock().expect("changes").is_empty());

        // Disabled suppresses cursor override and ignores clicks.
        let dis = NumberInput::new(10.0).disabled(true);
        let (mut tree_d, mut services_d, env_d) = setup_tree(&dis, Bounds::xy(200.0, 32.0));
        move_mouse(&mut device, &mut tree_d, [186.0, 16.0], env_d, &mut services_d);
        assert_eq!(services_d.cursor_icon(), CursorIcon::Default);
    }

    #[test]
    fn inherits_provided_control_palette_and_respects_explicit_override() {
        use matcha_better_tree::provide::Provide;

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || NumberInput::new(42.0).range(0.0..=100.0);
        let (mut tree, mut services, env) =
            setup_tree(&Provide::new(dark, make_inherited()), Bounds::xy(200.0, 32.0));
        let dark_scene = render::render(&mut tree, env, &mut services).expect("render dark");
        let dark_textures: Vec<_> = dark_scene.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert!(dark_textures.len() >= 4);

        // Toggle Dark -> Light: box fill, border, dividers/icons, and inner TextInput all update.
        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("render light");
        let light_textures: Vec<_> = light_scene.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_ne!(light_textures[0], dark_textures[0], "box fill must update");
        assert_ne!(light_textures[1], dark_textures[1], "box border must update");
        assert_ne!(
            light_textures.last(),
            dark_textures.last(),
            "inner TextInput numeric text must update"
        );

        // Explicit `.style(...)` overrides ancestor `Provide<ControlPalette>`.
        let explicit_style = NumberInputStyle::from_palette(&dark);
        let make_explicit = || NumberInput::new(42.0).style(explicit_style.clone());
        let (mut ov_tree, mut ov_services, ov_env) =
            setup_tree(&Provide::new(light, make_explicit()), Bounds::xy(200.0, 32.0));
        let ov_under_light: Vec<_> = render::render(&mut ov_tree, ov_env, &mut ov_services)
            .expect("ov1")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        ov_tree.update(&Provide::new(dark, make_explicit()), ov_env, &mut ov_services);
        let _ = poll::poll(&mut ov_tree, ov_env, &mut ov_services);
        let ov_under_dark: Vec<_> = render::render(&mut ov_tree, ov_env, &mut ov_services)
            .expect("ov2")
            .phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(
            ov_under_light, ov_under_dark,
            "explicit .style() must override ancestor Provide<ControlPalette>"
        );
    }
}
