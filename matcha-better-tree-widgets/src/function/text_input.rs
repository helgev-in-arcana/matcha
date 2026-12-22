//! Headless editable text input leaf view ([`TextInput`]) and shared text state ([`TextState`]).
//!
//! `TextInput` renders only its clipped text (or placeholder), selection highlight, IME clause
//! highlight, and blinking caret without prescribing box chrome; callers wrap it with padding and
//! [`Surface`](crate::model::Surface) to style borders and backgrounds.
//!
//! Three value synchronization modes are supported:
//! - **Initial** ([`TextInput::new`]): initializes the retained buffer on `build` and retains
//!   subsequent user edits across view updates.
//! - **Declarative** ([`TextInput::value`]): overrides the buffer whenever the declared string
//!   differs from the current text, preserving caret/selection when equal.
//! - **Shared SSoT** ([`TextInput::with_state`] / [`TextInput::state`]): binds to a shared
//!   [`TextState`] handle checked in O(1) via its revision counter during `update` and `poll`.

mod editor;
mod state;

use std::borrow::Cow;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured};
use matcha_better_tree::widget::{
    Children, CursorIcon, DeviceEvent, Dirty, Draw, FocusPolicy, HitPolicy, ImeConfig, InputEffect,
    LayoutEffect, MeasureChildren, MouseRay, NextPoll, Paint, PointerCapture, PollEffect, PollInfo,
    Presence, Propagation, View, Widget, WidgetEvent,
};
use matcha_window::event::device_event::mouse_input::ScrollDelta;
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, ImeEvent, Key, KeyInput, Modifiers, MouseInput,
    MouseLogicalButton, NamedKey,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{
    sanitize_bounds, sanitize_finite, sanitize_limit, sanitize_measured, sanitize_non_negative,
};
use crate::model::resources::{empty_clip_mask, has_positive_xy, solid_texture};
use crate::model::text::{TextContent, build_text_paint};
use crate::model::{
    Color, FontFamily, FontWeight, LineHeight, ShapeStyle, TextAffinity, TextAlign, TextCursor,
    TextEngine, TextLayout, TextRect, TextStyle, TextWrap, Visual,
};

use super::{FocusChange, SharedCallback};
use editor::TextEditBuffer;

pub use state::{TextSelection, TextState};

const DEFAULT_CARET_WIDTH: f32 = 1.5;
const CARET_BLINK_HALF_PERIOD_MS: u64 = 500;
const PIXELS_PER_LINE_FALLBACK: f32 = 40.0;
const SCROLL_EPSILON: f32 = 1e-4;

#[inline]
#[must_use]
fn default_placeholder_color() -> Color {
    Color::rgba(0.5, 0.5, 0.5, 1.0)
}

#[inline]
#[must_use]
fn default_selection_color() -> Color {
    Color::rgba(0.23, 0.51, 0.96, 0.35)
}

#[derive(Debug, Clone)]
enum TextSource {
    Init(String),
    Always(String),
    Shared(TextState),
}

/// Dynamic color overrides resolved per render pass for [`TextInput`].
///
/// Used internally by higher-level controls (such as styled text and numeric fields) to
/// inherit theme colors from [`Context::inherited`] without introducing a dependency from
/// `function` on `control`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct TextInputColors {
    pub text: Color,
    pub placeholder: Color,
    pub selection: Color,
    pub caret: Color,
}

pub(crate) type TextInputColorResolver = fn(&mut Context<'_>, &mut TextInputColors);

/// Headless single-line or multiline editable text leaf [`View`].
///
/// Emits clipped text, placeholder, selection highlight, IME composition underline/clause
/// highlight, and blinking caret without drawing a box border or background.
#[derive(Clone)]
pub struct TextInput {
    source: TextSource,
    multiline: bool,
    read_only: bool,
    disabled: bool,
    placeholder: String,
    placeholder_color: Color,
    style: TextStyle,
    align: TextAlign,
    caret_color: Option<Color>,
    caret_width: f32,
    selection_color: Color,
    color_resolver: Option<TextInputColorResolver>,
    auto_focus: bool,
    on_change: Option<SharedCallback<String>>,
    on_submit: Option<SharedCallback<String>>,
    on_focus_change: Option<SharedCallback<FocusChange>>,
    key: Option<u64>,
    label: Option<String>,
}

impl fmt::Debug for TextInput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TextInput")
            .field("source", &self.source)
            .field("multiline", &self.multiline)
            .field("read_only", &self.read_only)
            .field("disabled", &self.disabled)
            .field("placeholder", &self.placeholder)
            .field("placeholder_color", &self.placeholder_color)
            .field("style", &self.style)
            .field("align", &self.align)
            .field("caret_color", &self.caret_color)
            .field("caret_width", &self.caret_width)
            .field("selection_color", &self.selection_color)
            .field("has_color_resolver", &self.color_resolver.is_some())
            .field("auto_focus", &self.auto_focus)
            .field("has_on_change", &self.on_change.is_some())
            .field("has_on_submit", &self.on_submit.is_some())
            .field("has_on_focus_change", &self.on_focus_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl TextInput {
    /// Creates an uncontrolled `TextInput` initialized with `initial` on `build`.
    ///
    /// Subsequent view updates retain local edits unless switched to [`Self::value`] or
    /// [`Self::state`].
    #[must_use]
    pub fn new(initial: impl Into<String>) -> Self {
        Self::from_source(TextSource::Init(initial.into()))
    }

    /// Creates a `TextInput` bound to a shared [`TextState`] single source of truth.
    #[must_use]
    pub fn with_state(state: TextState) -> Self {
        Self::from_source(TextSource::Shared(state))
    }

    #[must_use]
    fn from_source(source: TextSource) -> Self {
        Self {
            source,
            multiline: false,
            read_only: false,
            disabled: false,
            placeholder: String::new(),
            placeholder_color: default_placeholder_color(),
            style: TextStyle::new(),
            align: TextAlign::Start,
            caret_color: None,
            caret_width: DEFAULT_CARET_WIDTH,
            selection_color: default_selection_color(),
            color_resolver: None,
            auto_focus: false,
            on_change: None,
            on_submit: None,
            on_focus_change: None,
            key: None,
            label: None,
        }
    }

    /// Configures declarative value synchronization: updates replace the buffer whenever
    /// `value` differs from the current text, preserving selection and caret when equal.
    #[must_use]
    pub fn value(mut self, value: impl Into<String>) -> Self {
        self.source = TextSource::Always(value.into());
        self
    }

    /// Switches this `TextInput` to a shared [`TextState`] single source of truth.
    #[must_use]
    pub fn state(mut self, state: TextState) -> Self {
        self.source = TextSource::Shared(state);
        self
    }

    /// Enables or disables multiline editing and soft wrapping (default `false`).
    #[must_use]
    pub const fn multiline(mut self, multiline: bool) -> Self {
        self.multiline = multiline;
        self
    }

    /// Enables or disables read-only mode (default `false`).
    ///
    /// Read-only inputs remain focusable and selectable (including copy) while ignoring
    /// text mutations and hiding the editing caret and OS IME.
    #[must_use]
    pub const fn read_only(mut self, read_only: bool) -> Self {
        self.read_only = read_only;
        self
    }

    /// Disables focus participation, cursor override, pointer/keyboard editing, and IME
    /// (default `false`).
    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Sets placeholder text rendered when both text and IME preedit are empty.
    #[must_use]
    pub fn placeholder(mut self, placeholder: impl Into<String>) -> Self {
        self.placeholder = placeholder.into();
        self
    }

    /// Sets the foreground [`Color`] of the placeholder text.
    #[must_use]
    pub const fn placeholder_color(mut self, color: Color) -> Self {
        self.placeholder_color = color;
        self
    }

    /// Replaces the base [`TextStyle`].
    #[must_use]
    pub fn style(mut self, style: TextStyle) -> Self {
        self.style = style;
        self
    }

    /// Sets the logical font size in pixels on the base style.
    #[must_use]
    pub fn font_size(mut self, size: f32) -> Self {
        self.style = self.style.font_size(size);
        self
    }

    /// Sets the primary [`FontFamily`] on the base style.
    #[must_use]
    pub fn font_family(mut self, family: FontFamily) -> Self {
        self.style = self.style.font_family(family);
        self
    }

    /// Sets the [`FontWeight`] on the base style.
    #[must_use]
    pub fn font_weight(mut self, weight: FontWeight) -> Self {
        self.style = self.style.font_weight(weight);
        self
    }

    /// Sets the foreground text [`Color`] on the base style.
    #[must_use]
    pub fn color(mut self, color: Color) -> Self {
        self.style = self.style.color(color);
        self
    }

    /// Sets the [`LineHeight`] on the base style.
    #[must_use]
    pub fn line_height(mut self, line_height: LineHeight) -> Self {
        self.style = self.style.line_height(line_height);
        self
    }

    /// Sets horizontal [`TextAlign`].
    #[must_use]
    pub const fn align(mut self, align: TextAlign) -> Self {
        self.align = align;
        self
    }

    /// Overrides the caret [`Color`] (defaults to `style.text_color()`).
    #[must_use]
    pub const fn caret_color(mut self, color: Color) -> Self {
        self.caret_color = Some(color);
        self
    }

    /// Sets the caret width in logical pixels (default `1.5`, sanitized non-negative).
    #[must_use]
    pub fn caret_width(mut self, width: f32) -> Self {
        self.caret_width = sanitize_non_negative(width);
        self
    }

    /// Sets the selection and active IME clause highlight [`Color`].
    #[must_use]
    pub const fn selection_color(mut self, color: Color) -> Self {
        self.selection_color = color;
        self
    }

    /// Attaches a dynamic color resolver invoked during `render` so higher-level controls
    /// can inherit colors from [`Context::inherited`] while registering selective read
    /// dependencies directly on this leaf widget.
    #[must_use]
    pub(crate) fn color_resolver(mut self, resolver: TextInputColorResolver) -> Self {
        self.color_resolver = Some(resolver);
        self
    }

    /// Requests keyboard focus when this widget is first built (ignored if disabled).
    #[must_use]
    pub const fn auto_focus(mut self, auto_focus: bool) -> Self {
        self.auto_focus = auto_focus;
        self
    }

    /// Registers a callback invoked with the updated string whenever user input changes text.
    #[must_use]
    pub fn on_change(
        mut self,
        callback: impl Fn(String) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_change = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked on non-composing `Enter` in single-line mode.
    #[must_use]
    pub fn on_submit(
        mut self,
        callback: impl Fn(String) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_submit = Some(Arc::new(callback));
        self
    }

    /// Registers a callback invoked whenever this widget's focus presence changes.
    #[must_use]
    pub fn on_focus_change(
        mut self,
        callback: impl Fn(FocusChange) + utils::MaybeSendSync + 'static,
    ) -> Self {
        self.on_focus_change = Some(Arc::new(callback));
        self
    }

    /// Assigns an explicit sibling reconciliation key.
    #[must_use]
    pub const fn key(mut self, key: u64) -> Self {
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

impl View for TextInput {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        if self.auto_focus && !self.disabled {
            ctx.context().request_focus();
        }
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());

        let (buffer, shared) = match &self.source {
            TextSource::Init(initial) | TextSource::Always(initial) => {
                (TextEditBuffer::new(initial.clone()), None)
            }
            TextSource::Shared(state) => {
                let (text, selection, seen_revision) = state.snapshot();
                (
                    TextEditBuffer::with_selection(text, selection),
                    Some(SharedTextBinding {
                        state: state.clone(),
                        seen_revision,
                    }),
                )
            }
        };

        TextInputWidget {
            multiline: self.multiline,
            read_only: self.read_only,
            disabled: self.disabled,
            placeholder: self.placeholder.clone(),
            placeholder_color: self.placeholder_color,
            style: self.style.clone(),
            align: self.align,
            caret_color: self.caret_color,
            caret_width: self.caret_width,
            selection_color: self.selection_color,
            color_resolver: self.color_resolver,
            on_change: self.on_change.clone(),
            on_submit: self.on_submit.clone(),
            on_focus_change: self.on_focus_change.clone(),
            buffer,
            shared,
            focus_presence: Presence::None,
            dragging_selection: false,
            last_modifiers: Modifiers::empty(),
            scroll_offset: [0.0, 0.0],
            needs_caret_scroll: false,
            last_bounds: Bounds::xy(0.0, 0.0),
            blink_anchor: NextPoll::Wait,
            caret_visible: false,
            cache: Mutex::new(TextInputCache::with_version(initial_version)),
        }
    }
}

struct SharedTextBinding {
    state: TextState,
    seen_revision: u64,
}

struct LayoutConfig<'a> {
    style: &'a TextStyle,
    multiline: bool,
    align: TextAlign,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LayoutKey {
    width_bits: u32,
    height_bits: u32,
}

impl LayoutKey {
    fn from_bounds(bounds: Bounds) -> Self {
        Self {
            width_bits: canonical_f32_bits(bounds.x),
            height_bits: canonical_f32_bits(bounds.y),
        }
    }
}

#[derive(Default)]
struct TextInputCache {
    notified_version: Option<(u64, u64)>,
    shaped_version: Option<(u64, u64)>,
    shaped_text: Option<TextLayout>,
    laid_out_text: Option<Arc<TextLayout>>,
    laid_out_version: Option<(u64, u64)>,
    last_text_key: Option<LayoutKey>,
    cached_text_color: Option<Color>,
    cached_text_paint: Option<Option<Paint>>,

    shaped_placeholder: Option<TextLayout>,
    laid_out_placeholder: Option<Arc<TextLayout>>,
    last_placeholder_key: Option<LayoutKey>,
    cached_placeholder_color: Option<Color>,
    cached_placeholder_paint: Option<Option<Paint>>,

    fallback_line_height: Option<f32>,
}

impl TextInputCache {
    fn with_version(initial_version: Option<(u64, u64)>) -> Self {
        Self {
            notified_version: initial_version,
            shaped_version: initial_version,
            ..Self::default()
        }
    }

    fn invalidate_text(&mut self) {
        self.shaped_text = None;
        self.laid_out_text = None;
        self.last_text_key = None;
        self.cached_text_paint = None;
    }

    fn invalidate_placeholder(&mut self) {
        self.shaped_placeholder = None;
        self.laid_out_placeholder = None;
        self.last_placeholder_key = None;
        self.cached_placeholder_paint = None;
    }

    fn invalidate_all(&mut self) {
        self.invalidate_text();
        self.invalidate_placeholder();
        self.fallback_line_height = None;
    }

    fn has_stale_version(&self, current: (u64, u64)) -> bool {
        let has_work = self.shaped_text.is_some()
            || self.laid_out_text.is_some()
            || self.laid_out_version.is_some()
            || self.shaped_placeholder.is_some()
            || self.laid_out_placeholder.is_some()
            || self.fallback_line_height.is_some();
        has_work && self.notified_version != Some(current)
    }

    fn sync_shaped_version(&mut self, current: (u64, u64)) {
        if self.shaped_version != Some(current) {
            self.shaped_version = Some(current);
            self.invalidate_all();
        }
        if self.notified_version.is_none() {
            self.notified_version = Some(current);
        }
    }

    fn ensure_fallback_line_height(&mut self, style: &TextStyle, engine: &TextEngine) -> f32 {
        let current = engine.version();
        self.sync_shaped_version(current);
        *self.fallback_line_height.get_or_insert_with(|| {
            let content = TextContent::Plain(String::from(" "));
            let mut layout = engine.shape_content(&content, style, TextWrap::NoWrap);
            layout.break_lines(None, TextAlign::Start, None);
            let h = sanitize_non_negative(layout.size()[1]);
            if h > 0.0 {
                h
            } else {
                sanitize_non_negative(style.size())
            }
        })
    }

    fn ensure_shaped_text(
        &mut self,
        buffer: &TextEditBuffer,
        style: &TextStyle,
        multiline: bool,
        engine: &TextEngine,
    ) -> &mut TextLayout {
        let current = engine.version();
        self.sync_shaped_version(current);
        let text_color = style.text_color();
        if self.cached_text_color != Some(text_color) {
            self.invalidate_text();
            self.cached_text_color = Some(text_color);
        }
        let wrap = if multiline {
            TextWrap::Wrap
        } else {
            TextWrap::NoWrap
        };
        self.shaped_text.get_or_insert_with(|| {
            if let Some(spans) = buffer.display_spans(style) {
                let content = TextContent::Rich(spans);
                engine.shape_content(&content, style, wrap)
            } else {
                let content = TextContent::Plain(buffer.text().to_owned());
                engine.shape_content(&content, style, wrap)
            }
        })
    }

    fn ensure_shaped_placeholder(
        &mut self,
        placeholder: &str,
        placeholder_color: Color,
        style: &TextStyle,
        multiline: bool,
        engine: &TextEngine,
    ) -> &mut TextLayout {
        let current = engine.version();
        self.sync_shaped_version(current);
        if self.cached_placeholder_color != Some(placeholder_color) {
            self.invalidate_placeholder();
            self.cached_placeholder_color = Some(placeholder_color);
        }
        let wrap = if multiline {
            TextWrap::Wrap
        } else {
            TextWrap::NoWrap
        };
        self.shaped_placeholder.get_or_insert_with(|| {
            let ph_style = style.clone().color(placeholder_color);
            let content = TextContent::Plain(placeholder.to_owned());
            engine.shape_content(&content, &ph_style, wrap)
        })
    }

    fn ensure_laid_out_text(
        &mut self,
        buffer: &TextEditBuffer,
        style: &TextStyle,
        multiline: bool,
        align: TextAlign,
        bounds: Bounds,
        engine: &TextEngine,
    ) -> (Option<Arc<TextLayout>>, bool) {
        let current = engine.version();
        self.sync_shaped_version(current);
        let text_color = style.text_color();
        if self.cached_text_color != Some(text_color) {
            self.invalidate_text();
            self.cached_text_color = Some(text_color);
        }
        let version_changed = self
            .laid_out_version
            .is_some_and(|prev| prev != current);
        let key = LayoutKey::from_bounds(bounds);

        if self.last_text_key == Some(key) && !version_changed {
            return (self.laid_out_text.clone(), false);
        }

        self.cached_text_paint = None;

        if buffer.text().is_empty() && !buffer.is_composing() {
            self.laid_out_text = None;
            self.laid_out_version = Some(current);
            self.last_text_key = Some(key);
            return (None, version_changed);
        }

        let mut layout = self
            .ensure_shaped_text(buffer, style, multiline, engine)
            .clone();
        break_input_lines(&mut layout, multiline, align, bounds);

        let shared = Arc::new(layout);
        self.laid_out_text = Some(Arc::clone(&shared));
        self.laid_out_version = Some(current);
        self.last_text_key = Some(key);
        (Some(shared), version_changed)
    }

    fn ensure_laid_out_placeholder(
        &mut self,
        placeholder: &str,
        placeholder_color: Color,
        cfg: LayoutConfig<'_>,
        bounds: Bounds,
        engine: &TextEngine,
    ) -> Option<Arc<TextLayout>> {
        let current = engine.version();
        self.sync_shaped_version(current);
        if self.cached_placeholder_color != Some(placeholder_color) {
            self.invalidate_placeholder();
            self.cached_placeholder_color = Some(placeholder_color);
        }
        let key = LayoutKey::from_bounds(bounds);

        if self.last_placeholder_key == Some(key) {
            return self.laid_out_placeholder.clone();
        }

        self.cached_placeholder_paint = None;

        if placeholder.is_empty() {
            self.laid_out_placeholder = None;
            self.last_placeholder_key = Some(key);
            return None;
        }

        let mut layout = self
            .ensure_shaped_placeholder(
                placeholder,
                placeholder_color,
                cfg.style,
                cfg.multiline,
                engine,
            )
            .clone();
        break_input_lines(&mut layout, cfg.multiline, cfg.align, bounds);

        let shared = Arc::new(layout);
        self.laid_out_placeholder = Some(Arc::clone(&shared));
        self.last_placeholder_key = Some(key);
        Some(shared)
    }
}

struct TextInputWidget {
    multiline: bool,
    read_only: bool,
    disabled: bool,
    placeholder: String,
    placeholder_color: Color,
    style: TextStyle,
    align: TextAlign,
    caret_color: Option<Color>,
    caret_width: f32,
    selection_color: Color,
    color_resolver: Option<TextInputColorResolver>,
    on_change: Option<SharedCallback<String>>,
    on_submit: Option<SharedCallback<String>>,
    on_focus_change: Option<SharedCallback<FocusChange>>,

    buffer: TextEditBuffer,
    shared: Option<SharedTextBinding>,
    focus_presence: Presence,
    dragging_selection: bool,
    last_modifiers: Modifiers,
    scroll_offset: [f32; 2],
    needs_caret_scroll: bool,
    last_bounds: Bounds,
    blink_anchor: NextPoll,
    caret_visible: bool,
    cache: Mutex<TextInputCache>,
}

impl TextInputWidget {
    fn display_is_empty(&self) -> bool {
        self.buffer.text().is_empty() && !self.buffer.is_composing()
    }

    fn current_capture(&self) -> PointerCapture {
        if self.dragging_selection {
            PointerCapture::Exclusive
        } else {
            PointerCapture::None
        }
    }

    fn invalidate_text_cache(&self) {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .invalidate_text();
    }

    fn invalidate_placeholder_cache(&self) {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .invalidate_placeholder();
    }

    fn invalidate_all_cache(&self) {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .invalidate_all();
    }

    fn check_font_generation(&self, ctx: &Context<'_>) -> bool {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return false;
        };
        let current = engine.version();
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if cache.has_stale_version(current) {
            cache.notified_version = Some(current);
            cache.sync_shaped_version(current);
            true
        } else {
            false
        }
    }

    fn resolve_colors(&self, ctx: &mut Context<'_>) -> TextInputColors {
        let mut colors = TextInputColors {
            text: self.style.text_color(),
            placeholder: self.placeholder_color,
            selection: self.selection_color,
            caret: self.caret_color.unwrap_or_else(|| self.style.text_color()),
        };
        if let Some(resolver) = &self.color_resolver {
            resolver(ctx, &mut colors);
        }
        colors
    }

    fn style_with_color(&self, color: Color) -> Cow<'_, TextStyle> {
        if color == self.style.text_color() {
            Cow::Borrowed(&self.style)
        } else {
            Cow::Owned(self.style.clone().color(color))
        }
    }

    fn layout_text_style(&self, cached_color: Option<Color>) -> Cow<'_, TextStyle> {
        let color = if self.color_resolver.is_some() {
            cached_color.unwrap_or_else(|| self.style.text_color())
        } else {
            self.style.text_color()
        };
        self.style_with_color(color)
    }

    fn layout_placeholder_color(&self, cached_color: Option<Color>) -> Color {
        if self.color_resolver.is_some() {
            cached_color.unwrap_or(self.placeholder_color)
        } else {
            self.placeholder_color
        }
    }

    fn ensure_text_layout(
        &self,
        bounds: Bounds,
        ctx: &mut Context<'_>,
    ) -> (Option<Arc<TextLayout>>, bool) {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let style = self.layout_text_style(cache.cached_text_color);
        cache.ensure_laid_out_text(
            &self.buffer,
            &style,
            self.multiline,
            self.align,
            bounds,
            &engine,
        )
    }

    fn resolve_fallback_line_height(&self, ctx: &mut Context<'_>) -> f32 {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.ensure_fallback_line_height(&self.style, &engine)
    }

    fn reset_blink(&mut self, ctx: &mut Context<'_>) -> bool {
        let prev = self.caret_visible;
        if self.focus_presence.is_direct() && !self.disabled && !self.read_only {
            self.blink_anchor = NextPoll::WaitUntil(ctx.frame_time());
            self.caret_visible =
                self.buffer.selection().is_collapsed() && !self.buffer.is_composing();
        } else {
            self.blink_anchor = NextPoll::Wait;
            self.caret_visible = false;
        }
        self.caret_visible != prev
    }

    /// Commits current buffer text & selection to the bound [`TextState`] with revision checking
    /// (releasing its lock immediately before returning) so callbacks never execute while holding
    /// the lock.
    ///
    /// Returns `true` if the commit succeeded (or no shared state is bound), or `false` if a
    /// concurrent external mutation raced ahead and refreshed `self.buffer` instead.
    fn commit_shared_text(&mut self) -> bool {
        let Some(binding) = &mut self.shared else {
            return true;
        };
        match binding.state.commit_from_widget(
            binding.seen_revision,
            self.buffer.text(),
            self.buffer.selection(),
        ) {
            Ok(rev) => {
                binding.seen_revision = rev;
                true
            }
            Err((latest_text, latest_sel, latest_rev)) => {
                self.apply_shared_conflict(latest_text, latest_sel, latest_rev);
                false
            }
        }
    }

    /// Commits only the current buffer selection to the bound [`TextState`] in O(1) with
    /// revision checking.
    ///
    /// Returns `Dirty::empty()` on success (or when unbound), or `Dirty::LAYOUT | Dirty::RENDER`
    /// if a concurrent external mutation conflicted and refreshed `self.buffer`.
    fn commit_shared_selection(&mut self) -> Dirty {
        let Some(binding) = &mut self.shared else {
            return Dirty::empty();
        };
        match binding
            .state
            .commit_selection_from_widget(binding.seen_revision, self.buffer.selection())
        {
            Ok(rev) => {
                binding.seen_revision = rev;
                Dirty::empty()
            }
            Err((latest_text, latest_sel, latest_rev)) => {
                self.apply_shared_conflict(latest_text, latest_sel, latest_rev);
                Dirty::LAYOUT | Dirty::RENDER
            }
        }
    }

    fn apply_shared_conflict(
        &mut self,
        latest_text: String,
        latest_sel: TextSelection,
        latest_rev: u64,
    ) {
        if let Some(binding) = &mut self.shared {
            binding.seen_revision = latest_rev;
        }
        let was_composing = self.buffer.is_composing();
        let text_differs = self.buffer.text() != latest_text;
        let _ = self.buffer.replace_external(latest_text, Some(latest_sel));
        if text_differs || was_composing {
            self.invalidate_text_cache();
        }
        self.needs_caret_scroll = true;
        self.blink_anchor = NextPoll::Wait;
    }

    /// Pulls external changes from the bound [`TextState`] when its revision advanced.
    ///
    /// Resets the blink anchor whenever text or selection changes. For selection-only changes,
    /// resolves caret visibility scroll immediately when positive bounds are known, or defers it
    /// until positive bounds arrive in `layout`, returning `Dirty::RENDER`.
    fn sync_from_shared(&mut self, ctx: &mut Context<'_>) -> Dirty {
        let Some(binding) = &mut self.shared else {
            return Dirty::empty();
        };
        let rev = binding.state.revision();
        if rev == binding.seen_revision {
            return Dirty::empty();
        }
        let (text, selection, snap_rev) = binding.state.snapshot();
        binding.seen_revision = snap_rev;
        let was_composing = self.buffer.is_composing();
        let text_differs = self.buffer.text() != text;
        let changed = self.buffer.replace_external(text, Some(selection));
        if changed {
            self.blink_anchor = NextPoll::Wait;
            let display_changed = text_differs || was_composing;
            if display_changed {
                self.invalidate_text_cache();
                self.needs_caret_scroll = true;
                Dirty::LAYOUT | Dirty::RENDER
            } else if has_positive_xy(self.last_bounds) {
                let (layout, _) = self.ensure_text_layout(self.last_bounds, ctx);
                let _ = self.ensure_caret_visible(self.last_bounds, layout.as_deref());
                Dirty::RENDER
            } else {
                self.needs_caret_scroll = true;
                Dirty::RENDER
            }
        } else {
            Dirty::empty()
        }
    }

    /// Finalizes a user-driven text mutation: invalidates text cache, schedules caret scroll,
    /// resets blink, commits to `TextState` (releasing its lock), fires `on_change`, and
    /// immediately pulls back any reentrant `TextState` mutation performed inside the callback.
    fn after_text_edit(&mut self, ctx: &mut Context<'_>) {
        self.invalidate_text_cache();
        self.needs_caret_scroll = true;
        self.reset_blink(ctx);
        // DEADLOCK RULE: release `TextState`'s lock inside `commit_shared_text` before user callbacks.
        let committed = self.commit_shared_text();
        if committed && let Some(cb) = &self.on_change {
            cb(self.buffer.text().to_owned());
        }
        if !self.sync_from_shared(ctx).is_empty() {
            self.reset_blink(ctx);
        }
    }

    fn apply_insert_text(
        &mut self,
        bounds: Bounds,
        raw: &str,
        multiline: bool,
        ctx: &mut Context<'_>,
    ) -> Option<Dirty> {
        let prev_sel = self.buffer.selection();
        let text_changed = self.buffer.insert_text(raw, multiline);
        if text_changed {
            self.after_text_edit(ctx);
            Some(Dirty::LAYOUT | Dirty::RENDER)
        } else if self.buffer.selection() != prev_sel {
            let (layout, _) = self.ensure_text_layout(bounds, ctx);
            self.ensure_caret_visible(bounds, layout.as_deref());
            self.reset_blink(ctx);
            let conflict_dirty = self.commit_shared_selection();
            Some(Dirty::RENDER | conflict_dirty)
        } else {
            None
        }
    }

    fn clamp_scroll_offset(&mut self, bounds: Bounds, layout: Option<&TextLayout>) -> bool {
        let prev = self.scroll_offset;
        let bw = sanitize_non_negative(bounds.x);
        let bh = sanitize_non_negative(bounds.y);
        let Some(layout) = layout else {
            self.scroll_offset = [0.0, 0.0];
            return scroll_moved(prev, self.scroll_offset);
        };
        let [cw, ch] = layout.size();
        let caret = layout.caret_rect(self.buffer.display_caret_cursor(), self.caret_width);
        let caret_right = sanitize_non_negative(caret.x + caret.width.max(self.caret_width));
        let max_x = (cw + self.caret_width - bw)
            .max(caret_right - bw)
            .max(0.0);
        self.scroll_offset[0] = sanitize_non_negative(self.scroll_offset[0]).min(max_x);
        if self.multiline {
            let max_y = (ch - bh).max(0.0);
            self.scroll_offset[1] = sanitize_non_negative(self.scroll_offset[1]).min(max_y);
        } else {
            self.scroll_offset[1] = 0.0;
        }
        scroll_moved(prev, self.scroll_offset)
    }

    fn ensure_caret_visible(&mut self, bounds: Bounds, layout: Option<&TextLayout>) -> bool {
        let prev = self.scroll_offset;
        let bw = sanitize_non_negative(bounds.x);
        let bh = sanitize_non_negative(bounds.y);
        let Some(layout) = layout else {
            self.scroll_offset = [0.0, 0.0];
            return scroll_moved(prev, self.scroll_offset);
        };
        let [cw, ch] = layout.size();
        let caret = layout.caret_rect(self.buffer.display_caret_cursor(), self.caret_width);

        let caret_left = sanitize_non_negative(caret.x);
        let caret_right = sanitize_non_negative(caret.x + caret.width.max(self.caret_width));
        let max_x = (cw + self.caret_width - bw)
            .max(caret_right - bw)
            .max(0.0);
        let mut sx = sanitize_non_negative(self.scroll_offset[0]).min(max_x);
        if caret_left < sx {
            sx = caret_left;
        } else if bw > 0.0 && caret_right > sx + bw {
            sx = (caret_right - bw).max(0.0);
        }
        self.scroll_offset[0] = sx.clamp(0.0, max_x);

        if self.multiline {
            let max_y = (ch - bh).max(0.0);
            let mut sy = sanitize_non_negative(self.scroll_offset[1]).min(max_y);
            let caret_top = sanitize_non_negative(caret.y);
            let caret_bottom = sanitize_non_negative(caret.y + caret.height);
            if caret_top < sy {
                sy = caret_top;
            } else if bh > 0.0 && caret_bottom > sy + bh {
                sy = (caret_bottom - bh).max(0.0);
            }
            self.scroll_offset[1] = sy.clamp(0.0, max_y);
        } else {
            self.scroll_offset[1] = 0.0;
        }

        scroll_moved(prev, self.scroll_offset)
    }

    fn empty_caret_x(&self, bounds: Bounds) -> f32 {
        let bw = sanitize_non_negative(bounds.x);
        let cw = self.caret_width;
        match self.align {
            TextAlign::Start | TextAlign::Justify => 0.0,
            TextAlign::Center => ((bw - cw) * 0.5).max(0.0),
            TextAlign::End => (bw - cw).max(0.0),
        }
    }

    fn handle_mouse(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        mouse_event: Option<MouseInput>,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }

        match mouse_event {
            Some(MouseInput::Click {
                click_state: ElementState::Pressed(count),
                button: MouseLogicalButton::Primary,
            }) => {
                let Some(pos) = event.mouse_position() else {
                    return InputEffect::default();
                };
                let preedit_cleared = self.buffer.clear_preedit();
                if preedit_cleared {
                    self.invalidate_text_cache();
                }

                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let cursor = if let Some(layout) = layout.as_deref() {
                    let pt = [
                        sanitize_finite(pos[0], 0.0) + self.scroll_offset[0],
                        sanitize_finite(pos[1], 0.0) + self.scroll_offset[1],
                    ];
                    layout.cursor_from_point(pt)
                } else {
                    TextCursor::default()
                };

                match count {
                    0 | 1 => {
                        let extend = self.last_modifiers.shift();
                        self.buffer.set_cursor(cursor, extend);
                    }
                    2 => {
                        self.buffer.select_word_at_cursor(cursor);
                    }
                    _ => {
                        self.buffer.select_line_at(cursor.index());
                    }
                }

                self.dragging_selection = true;
                self.reset_blink(ctx);
                self.ensure_caret_visible(bounds, layout.as_deref());
                let conflict_dirty = self.commit_shared_selection();

                let dirty = conflict_dirty
                    | if preedit_cleared {
                        Dirty::LAYOUT | Dirty::RENDER
                    } else {
                        Dirty::RENDER
                    };
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Exclusive,
                }
            }
            Some(MouseInput::Click {
                click_state: ElementState::Released(_),
                button: MouseLogicalButton::Primary,
            }) => {
                if self.dragging_selection {
                    self.dragging_selection = false;
                    InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Stop,
                        capture: PointerCapture::None,
                    }
                } else {
                    InputEffect::default()
                }
            }
            Some(MouseInput::Scroll { .. } | MouseInput::ScrollRaw { .. }) => {
                if !self.multiline {
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Continue,
                        capture: self.current_capture(),
                    };
                }
                let Some([_, raw_dy]) = extract_scroll_delta(event) else {
                    return InputEffect::default();
                };
                let dy = sanitize_finite(raw_dy, 0.0);
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let content_h = layout.as_deref().map_or(0.0, |l| l.size()[1]);
                let bh = sanitize_non_negative(bounds.y);
                let max_y = (content_h - bh).max(0.0);
                if max_y <= 0.0 {
                    return InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Continue,
                        capture: self.current_capture(),
                    };
                }
                let current = sanitize_non_negative(self.scroll_offset[1]).min(max_y);
                let next = sanitize_non_negative(current - dy).min(max_y);
                if (next - current).abs() > SCROLL_EPSILON {
                    self.scroll_offset[1] = next;
                    InputEffect {
                        dirty: Dirty::RENDER,
                        propagation: Propagation::Stop,
                        capture: self.current_capture(),
                    }
                } else {
                    InputEffect {
                        dirty: Dirty::empty(),
                        propagation: Propagation::Continue,
                        capture: self.current_capture(),
                    }
                }
            }
            None | Some(MouseInput::Moved { .. }) if self.dragging_selection => {
                let mut conflict_dirty = Dirty::empty();
                if let Some(pos) = event.mouse_position() {
                    let (layout, _) = self.ensure_text_layout(bounds, ctx);
                    if let Some(layout) = layout.as_deref() {
                        let pt = [
                            sanitize_finite(pos[0], 0.0) + self.scroll_offset[0],
                            sanitize_finite(pos[1], 0.0) + self.scroll_offset[1],
                        ];
                        let cursor = layout.cursor_from_point(pt);
                        self.buffer.set_cursor(cursor, true);
                        self.ensure_caret_visible(bounds, Some(layout));
                        self.reset_blink(ctx);
                        conflict_dirty |= self.commit_shared_selection();
                    }
                }
                InputEffect {
                    dirty: Dirty::RENDER | conflict_dirty,
                    propagation: Propagation::Stop,
                    capture: PointerCapture::Exclusive,
                }
            }
            _ if self.dragging_selection => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture: PointerCapture::Exclusive,
            },
            _ => InputEffect::default(),
        }
    }

    fn handle_keyboard(
        &mut self,
        bounds: Bounds,
        key: &KeyInput,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        self.last_modifiers = key.modifiers();
        if !self.focus_presence.is_direct() || self.disabled {
            return InputEffect::default();
        }
        if !matches!(key.state(), ElementState::Pressed(_)) {
            return InputEffect::default();
        }

        let primary_mod = is_primary_shortcut_mod(key);
        let secondary_cmd_mod = is_secondary_cmd_mod(key);
        let shift = key.shift_held();
        let alt = key.alt_held();
        let capture = self.current_capture();

        // Tab is delegated to framework Tab traversal.
        if *key.logical_key() == Key::Named(NamedKey::Tab) {
            return InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Continue,
                capture,
            };
        }

        // Primary shortcuts: Select All / Copy / Cut / Paste.
        if primary_mod
            && !alt
            && !secondary_cmd_mod
            && !shift
            && let Key::Character(ch) = key.logical_key()
        {
            if ch.eq_ignore_ascii_case("a") {
                let changed = self.buffer.select_all();
                let blink_changed = self.reset_blink(ctx);
                let conflict_dirty = if changed {
                    self.commit_shared_selection()
                } else {
                    Dirty::empty()
                };
                let dirty = conflict_dirty
                    | if changed || blink_changed {
                        Dirty::RENDER
                    } else {
                        Dirty::empty()
                    };
                return InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture,
                };
            }
            if ch.eq_ignore_ascii_case("c") {
                let selected = self.buffer.selected_text();
                if !selected.is_empty() {
                    ctx.clipboard().set_text(selected);
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                };
            }
            if ch.eq_ignore_ascii_case("x") {
                if !self.read_only && !self.buffer.selection().is_collapsed() {
                    let selected = self.buffer.selected_text().to_owned();
                    if ctx.clipboard().set_text(selected) && self.buffer.cut().is_some() {
                        self.after_text_edit(ctx);
                        return InputEffect {
                            dirty: Dirty::LAYOUT | Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture,
                        };
                    }
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                };
            }
            if ch.eq_ignore_ascii_case("v") {
                if !self.read_only
                    && let Some(pasted) = ctx.clipboard().get_text()
                    && let Some(dirty) = self.apply_insert_text(bounds, &pasted, self.multiline, ctx)
                {
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture,
                    };
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                };
            }
        }

        match key.logical_key() {
            Key::Named(NamedKey::ArrowLeft) => {
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let moved = if primary_mod {
                    self.buffer.move_word_left(shift)
                } else {
                    self.buffer.move_left(layout.as_deref(), shift)
                };
                return self.finish_navigation(bounds, layout.as_deref(), moved, ctx);
            }
            Key::Named(NamedKey::ArrowRight) => {
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let moved = if primary_mod {
                    self.buffer.move_word_right(shift)
                } else {
                    self.buffer.move_right(layout.as_deref(), shift)
                };
                return self.finish_navigation(bounds, layout.as_deref(), moved, ctx);
            }
            Key::Named(NamedKey::ArrowUp) => {
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let moved = layout
                    .as_deref()
                    .is_some_and(|l| self.buffer.move_up(l, shift));
                return self.finish_navigation(bounds, layout.as_deref(), moved, ctx);
            }
            Key::Named(NamedKey::ArrowDown) => {
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let moved = layout
                    .as_deref()
                    .is_some_and(|l| self.buffer.move_down(l, shift));
                return self.finish_navigation(bounds, layout.as_deref(), moved, ctx);
            }
            Key::Named(NamedKey::Home) => {
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let moved = if primary_mod {
                    self.buffer.move_doc_start(shift)
                } else if let Some(l) = layout.as_deref() {
                    self.buffer.move_line_start(l, shift)
                } else {
                    self.buffer.move_doc_start(shift)
                };
                return self.finish_navigation(bounds, layout.as_deref(), moved, ctx);
            }
            Key::Named(NamedKey::End) => {
                let (layout, _) = self.ensure_text_layout(bounds, ctx);
                let moved = if primary_mod {
                    self.buffer.move_doc_end(shift)
                } else if let Some(l) = layout.as_deref() {
                    self.buffer.move_line_end(l, shift)
                } else {
                    self.buffer.move_doc_end(shift)
                };
                return self.finish_navigation(bounds, layout.as_deref(), moved, ctx);
            }
            Key::Named(NamedKey::Backspace) => {
                if !self.read_only {
                    let changed = if primary_mod {
                        self.buffer.delete_word_backward()
                    } else {
                        self.buffer.backspace()
                    };
                    if changed {
                        self.after_text_edit(ctx);
                        return InputEffect {
                            dirty: Dirty::LAYOUT | Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture,
                        };
                    }
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                };
            }
            Key::Named(NamedKey::Delete) => {
                if !self.read_only {
                    let changed = if primary_mod {
                        self.buffer.delete_word_forward()
                    } else {
                        self.buffer.delete_forward()
                    };
                    if changed {
                        self.after_text_edit(ctx);
                        return InputEffect {
                            dirty: Dirty::LAYOUT | Dirty::RENDER,
                            propagation: Propagation::Stop,
                            capture,
                        };
                    }
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                };
            }
            Key::Named(NamedKey::Enter) => {
                if !self.multiline {
                    let mut dirty = Dirty::empty();
                    if !self.buffer.is_composing()
                        && let Some(cb) = &self.on_submit
                    {
                        cb(self.buffer.text().to_owned());
                        let sync_dirty = self.sync_from_shared(ctx);
                        if !sync_dirty.is_empty() {
                            dirty |= sync_dirty;
                            self.reset_blink(ctx);
                        }
                    }
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture,
                    };
                }
                if !self.read_only
                    && let Some(dirty) = self.apply_insert_text(bounds, "\n", true, ctx)
                {
                    return InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture,
                    };
                }
                return InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Stop,
                    capture,
                };
            }
            _ => {}
        }

        // Printable text insertion. Allow Alt (macOS Option+key) and Ctrl+Alt (Windows AltGr)
        // when `key.text()` produces printable characters; only block pure command chords.
        let is_command_chord = (key.ctrl_held() && !alt) || key.super_held();
        if !is_command_chord && !self.read_only {
            let text_input = if alt {
                key.text()
            } else {
                key.text().or_else(|| match key.logical_key() {
                    Key::Character(s) => Some(s.as_str()),
                    _ => None,
                })
            };
            if let Some(raw) = text_input
                && let Some(dirty) = self.apply_insert_text(bounds, raw, self.multiline, ctx)
            {
                return InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture,
                };
            }
        }

        InputEffect {
            dirty: Dirty::empty(),
            propagation: Propagation::Continue,
            capture,
        }
    }

    fn finish_navigation(
        &mut self,
        bounds: Bounds,
        layout: Option<&TextLayout>,
        moved: bool,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        let scroll_changed = self.ensure_caret_visible(bounds, layout);
        let blink_changed = self.reset_blink(ctx);
        let conflict_dirty = if moved {
            self.commit_shared_selection()
        } else {
            Dirty::empty()
        };
        let dirty = conflict_dirty
            | if moved || scroll_changed || blink_changed {
                Dirty::RENDER
            } else {
                Dirty::empty()
            };
        InputEffect {
            dirty,
            propagation: Propagation::Stop,
            capture: self.current_capture(),
        }
    }

    fn handle_ime(
        &mut self,
        bounds: Bounds,
        ime_event: &ImeEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        if !self.focus_presence.is_direct() || self.disabled || self.read_only {
            return InputEffect::default();
        }
        let capture = self.current_capture();
        match ime_event {
            ImeEvent::Enabled => InputEffect {
                dirty: Dirty::empty(),
                propagation: Propagation::Stop,
                capture,
            },
            ImeEvent::Preedit { text, cursor } => {
                let changed = self.buffer.set_preedit(text.clone(), *cursor);
                let blink_changed = self.reset_blink(ctx);
                let dirty = if changed {
                    self.invalidate_text_cache();
                    self.needs_caret_scroll = true;
                    Dirty::LAYOUT | Dirty::RENDER
                } else if blink_changed {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture,
                }
            }
            ImeEvent::Commit { text } => {
                let was_composing = self.buffer.is_composing();
                let prev_sel = self.buffer.selection();
                let text_changed = self.buffer.commit_ime(text, self.multiline);
                if text_changed {
                    self.after_text_edit(ctx);
                    InputEffect {
                        dirty: Dirty::LAYOUT | Dirty::RENDER,
                        propagation: Propagation::Stop,
                        capture,
                    }
                } else {
                    let sel_changed = self.buffer.selection() != prev_sel;
                    let blink_changed = self.reset_blink(ctx);
                    let mut dirty = Dirty::empty();
                    if was_composing {
                        self.invalidate_text_cache();
                        self.needs_caret_scroll = true;
                        dirty |= Dirty::LAYOUT | Dirty::RENDER;
                    }
                    if sel_changed {
                        self.needs_caret_scroll = true;
                        if has_positive_xy(bounds) {
                            let (layout, _) = self.ensure_text_layout(bounds, ctx);
                            let _ = self.ensure_caret_visible(bounds, layout.as_deref());
                        }
                        dirty |= Dirty::RENDER | self.commit_shared_selection();
                    } else if blink_changed {
                        dirty |= Dirty::RENDER;
                    }
                    InputEffect {
                        dirty,
                        propagation: Propagation::Stop,
                        capture,
                    }
                }
            }
            ImeEvent::Disabled => {
                let cleared = self.buffer.clear_preedit();
                let blink_changed = self.reset_blink(ctx);
                let dirty = if cleared {
                    self.invalidate_text_cache();
                    self.needs_caret_scroll = true;
                    Dirty::LAYOUT | Dirty::RENDER
                } else if blink_changed {
                    Dirty::RENDER
                } else {
                    Dirty::empty()
                };
                InputEffect {
                    dirty,
                    propagation: Propagation::Stop,
                    capture,
                }
            }
        }
    }
}

impl Widget for TextInputWidget {
    type V = TextInput;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        self.on_change = view.on_change.clone();
        self.on_submit = view.on_submit.clone();
        self.on_focus_change = view.on_focus_change.clone();

        let mut dirty = Dirty::empty();
        if self.check_font_generation(ctx) {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        }

        if self.disabled != view.disabled {
            self.disabled = view.disabled;
            if self.disabled {
                self.dragging_selection = false;
                self.blink_anchor = NextPoll::Wait;
                self.caret_visible = false;
                if self.buffer.clear_preedit() {
                    self.invalidate_text_cache();
                    dirty |= Dirty::LAYOUT;
                }
            }
            dirty |= Dirty::RENDER;
        }

        if self.read_only != view.read_only {
            self.read_only = view.read_only;
            if self.read_only {
                self.blink_anchor = NextPoll::Wait;
                self.caret_visible = false;
                if self.buffer.clear_preedit() {
                    self.invalidate_text_cache();
                    dirty |= Dirty::LAYOUT;
                }
            } else if self.focus_presence.is_direct() && !self.disabled {
                self.reset_blink(ctx);
            }
            dirty |= Dirty::RENDER;
        }

        if self.multiline != view.multiline || self.align != view.align {
            self.multiline = view.multiline;
            self.align = view.align;
            self.invalidate_all_cache();
            self.needs_caret_scroll = true;
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        }

        if self.style != view.style {
            let same_layout = styles_same_layout(&self.style, &view.style);
            self.style = view.style.clone();
            self.invalidate_all_cache();
            dirty |= if same_layout {
                Dirty::RENDER
            } else {
                Dirty::LAYOUT | Dirty::RENDER
            };
        }

        if self.placeholder != view.placeholder {
            self.placeholder.clone_from(&view.placeholder);
            self.placeholder_color = view.placeholder_color;
            self.invalidate_placeholder_cache();
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        } else if self.placeholder_color != view.placeholder_color {
            self.placeholder_color = view.placeholder_color;
            self.invalidate_placeholder_cache();
            dirty |= Dirty::RENDER;
        }

        if self.caret_color != view.caret_color
            || self.caret_width != view.caret_width
            || self.selection_color != view.selection_color
        {
            self.caret_color = view.caret_color;
            self.caret_width = view.caret_width;
            self.selection_color = view.selection_color;
            dirty |= Dirty::RENDER;
        }

        let resolver_changed = match (self.color_resolver, view.color_resolver) {
            (None, None) => false,
            (Some(a), Some(b)) => !std::ptr::fn_addr_eq(a, b),
            _ => true,
        };
        if resolver_changed {
            self.color_resolver = view.color_resolver;
            dirty |= Dirty::RENDER;
        }

        match &view.source {
            TextSource::Init(_) => {
                // Detach any prior shared state and retain the current buffer (`initial` applies
                // only during `build`).
                self.shared = None;
            }
            TextSource::Always(value) => {
                self.shared = None;
                if value.as_str() != self.buffer.text()
                    && self.buffer.replace_external(value.clone(), None)
                {
                    self.invalidate_text_cache();
                    self.needs_caret_scroll = true;
                    self.blink_anchor = NextPoll::Wait;
                    dirty |= Dirty::LAYOUT | Dirty::RENDER;
                }
            }
            TextSource::Shared(new_state) => {
                let same_state = self
                    .shared
                    .as_ref()
                    .is_some_and(|b| b.state.ptr_eq(new_state));
                if same_state {
                    dirty |= self.sync_from_shared(ctx);
                } else {
                    let (text, selection, rev) = new_state.snapshot();
                    let was_composing = self.buffer.is_composing();
                    let text_differs = self.buffer.text() != text;
                    let changed = self.buffer.replace_external(text, Some(selection));
                    self.shared = Some(SharedTextBinding {
                        state: new_state.clone(),
                        seen_revision: rev,
                    });
                    if changed {
                        self.blink_anchor = NextPoll::Wait;
                        if text_differs || was_composing {
                            self.invalidate_text_cache();
                            self.needs_caret_scroll = true;
                            dirty |= Dirty::LAYOUT | Dirty::RENDER;
                        } else if has_positive_xy(self.last_bounds) {
                            let (layout, _) = self.ensure_text_layout(self.last_bounds, ctx);
                            let _ = self.ensure_caret_visible(self.last_bounds, layout.as_deref());
                            dirty |= Dirty::RENDER;
                        } else {
                            self.needs_caret_scroll = true;
                            dirty |= Dirty::RENDER;
                        }
                    }
                }
            }
        }

        dirty
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let mut dirty = Dirty::empty();
        if self.check_font_generation(ctx) {
            dirty |= Dirty::LAYOUT | Dirty::RENDER;
        }

        dirty |= self.sync_from_shared(ctx);

        let should_blink = self.focus_presence.is_direct()
            && !self.disabled
            && !self.read_only
            && has_positive_xy(self.last_bounds)
            && self.buffer.selection().is_collapsed()
            && !self.buffer.is_composing();

        let next_poll = if should_blink {
            let now = ctx.frame_time();
            let anchor = match self.blink_anchor {
                NextPoll::WaitUntil(t) => t,
                NextPoll::Wait | NextPoll::Poll => {
                    self.blink_anchor = NextPoll::WaitUntil(now);
                    now
                }
            };
            let elapsed_ms = now.saturating_duration_since(anchor).as_millis();
            let step = u64::try_from(elapsed_ms / u128::from(CARET_BLINK_HALF_PERIOD_MS))
                .unwrap_or(u64::MAX);
            let visible = step.is_multiple_of(2);
            if visible != self.caret_visible {
                self.caret_visible = visible;
                dirty |= Dirty::RENDER;
            }
            let next_ms = step
                .saturating_add(1)
                .saturating_mul(CARET_BLINK_HALF_PERIOD_MS);
            anchor
                .checked_add(Duration::from_millis(next_ms))
                .map_or(NextPoll::Wait, NextPoll::WaitUntil)
        } else {
            self.blink_anchor = NextPoll::Wait;
            if self.caret_visible {
                self.caret_visible = false;
                dirty |= Dirty::RENDER;
            }
            NextPoll::Wait
        };

        match info.phase.default_effect() {
            PollEffect::Keep {
                dirty: base_dirty,
                next_poll: base_next,
            } => PollEffect::Keep {
                dirty: base_dirty | dirty,
                next_poll: base_next.merge(next_poll),
            },
            PollEffect::Enter {
                dirty: base_dirty,
                next_poll: base_next,
            } => PollEffect::Enter {
                dirty: base_dirty | dirty,
                next_poll: base_next.merge(next_poll),
            },
            PollEffect::FinishExit => PollEffect::FinishExit,
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::CLIP_OPAQUE
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        has_positive_xy(bounds)
            && bounds.z >= 0.0
            && ray.intersect_xy().is_some_and(|[x, y]| {
                (0.0..=bounds.x).contains(&x) && (0.0..=bounds.y).contains(&y)
            })
    }

    fn focus_policy(&self) -> FocusPolicy {
        if self.disabled {
            FocusPolicy::None
        } else {
            FocusPolicy::TabStop
        }
    }

    fn cursor(
        &self,
        _bounds: Bounds,
        _ray: MouseRay,
        _ctx: &mut Context<'_>,
    ) -> Option<CursorIcon> {
        if self.disabled {
            None
        } else {
            Some(CursorIcon::Text)
        }
    }

    fn ime(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Option<ImeConfig> {
        if !self.focus_presence.is_direct()
            || self.disabled
            || self.read_only
            || !has_positive_xy(bounds)
        {
            return None;
        }
        let bw = sanitize_non_negative(bounds.x);
        let bh = sanitize_non_negative(bounds.y);
        let (layout, _) = self.ensure_text_layout(bounds, ctx);
        let rect = if let Some(layout) = layout.as_deref() {
            layout.caret_rect(self.buffer.display_caret_cursor(), self.caret_width)
        } else {
            TextRect {
                x: self.empty_caret_x(bounds),
                y: 0.0,
                width: self.caret_width,
                height: sanitize_non_negative(self.style.size()),
            }
        };

        let raw_w = sanitize_non_negative(rect.width);
        let raw_h = if rect.height > 0.0 {
            sanitize_non_negative(rect.height)
        } else {
            sanitize_non_negative(self.style.size())
        };
        let w = if bw > 0.0 { raw_w.min(bw) } else { raw_w };
        let h = if bh > 0.0 { raw_h.min(bh) } else { raw_h };
        let x = sanitize_finite(rect.x - self.scroll_offset[0], 0.0).clamp(0.0, (bw - w).max(0.0));
        let y = sanitize_finite(rect.y - self.scroll_offset[1], 0.0).clamp(0.0, (bh - h).max(0.0));
        Some(ImeConfig {
            position: [x, y],
            size: [w, h],
        })
    }

    fn input(
        &mut self,
        bounds: Bounds,
        event: &DeviceEvent,
        ctx: &mut Context<'_>,
    ) -> InputEffect {
        let pre_sync_dirty = self.sync_from_shared(ctx);
        let effective_bounds = if has_positive_xy(bounds) {
            bounds
        } else {
            self.last_bounds
        };
        let mut effect = match event.event() {
            DeviceEventData::MouseInput {
                event: mouse_event, ..
            } => self.handle_mouse(effective_bounds, event, *mouse_event, ctx),
            DeviceEventData::Keyboard(key) => self.handle_keyboard(effective_bounds, key, ctx),
            DeviceEventData::ModifiersChanged(mods) => {
                self.last_modifiers = *mods;
                InputEffect {
                    dirty: Dirty::empty(),
                    propagation: Propagation::Continue,
                    capture: self.current_capture(),
                }
            }
            DeviceEventData::Ime(ime_event) => self.handle_ime(effective_bounds, ime_event, ctx),
            _ => InputEffect::default(),
        };
        effect.dirty |= pre_sync_dirty;
        effect
    }

    fn notify(&mut self, event: WidgetEvent, ctx: &mut Context<'_>) -> Dirty {
        match event {
            WidgetEvent::FocusChanged { presence, reason } => {
                self.focus_presence = presence;
                let mut dirty = Dirty::RENDER;
                if !presence.is_direct() {
                    self.dragging_selection = false;
                    self.blink_anchor = NextPoll::Wait;
                    self.caret_visible = false;
                    if self.buffer.clear_preedit() {
                        self.invalidate_text_cache();
                        self.needs_caret_scroll = true;
                        dirty |= Dirty::LAYOUT;
                    }
                } else {
                    self.reset_blink(ctx);
                    if has_positive_xy(self.last_bounds) {
                        let (layout, _) = self.ensure_text_layout(self.last_bounds, ctx);
                        let _ = self.ensure_caret_visible(self.last_bounds, layout.as_deref());
                        self.needs_caret_scroll = false;
                    } else {
                        self.needs_caret_scroll = true;
                    }
                }
                if let Some(cb) = &self.on_focus_change {
                    cb(FocusChange::new(presence, reason));
                    let sync_dirty = self.sync_from_shared(ctx);
                    if !sync_dirty.is_empty() {
                        dirty |= sync_dirty;
                        self.reset_blink(ctx);
                    }
                }
                dirty
            }
            WidgetEvent::CaptureLost => {
                self.dragging_selection = false;
                Dirty::empty()
            }
            WidgetEvent::HoverChanged(_) | WidgetEvent::ActiveChanged(_) => Dirty::empty(),
        }
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let fallback_h = cache.ensure_fallback_line_height(&self.style, &engine);
        let text_style = self.layout_text_style(cache.cached_text_color);
        let ph_color = self.layout_placeholder_color(cache.cached_placeholder_color);

        if !self.multiline {
            let [content_w, content_h] = if !self.display_is_empty() {
                let shaped = cache.ensure_shaped_text(&self.buffer, &text_style, false, &engine);
                shaped.break_lines(None, self.align, None);
                shaped.size()
            } else {
                [0.0, 0.0]
            };

            let [ph_w, ph_h] = if !self.placeholder.is_empty() {
                let shaped = cache.ensure_shaped_placeholder(
                    &self.placeholder,
                    ph_color,
                    &text_style,
                    false,
                    &engine,
                );
                shaped.break_lines(None, self.align, None);
                shaped.size()
            } else {
                [0.0, 0.0]
            };

            let pref_w = sanitize_non_negative(content_w.max(ph_w));
            let line_h = if content_h > 0.0 {
                sanitize_non_negative(content_h)
            } else if ph_h > 0.0 {
                sanitize_non_negative(ph_h)
            } else {
                fallback_h
            };

            sanitize_measured(
                Bounds::xy(0.0, line_h),
                Bounds::xy(pref_w, line_h),
                Bounds::xy(Constraints::UNBOUNDED, line_h),
            )
        } else {
            let max_x = sanitize_limit(constraints.max_x());
            let hint_w = max_x.is_finite().then_some(max_x);

            let [raw_w, raw_h] = if !self.display_is_empty() {
                let shaped = cache.ensure_shaped_text(&self.buffer, &text_style, true, &engine);
                shaped.break_lines(hint_w, self.align, None);
                shaped.size()
            } else if !self.placeholder.is_empty() {
                let shaped = cache.ensure_shaped_placeholder(
                    &self.placeholder,
                    ph_color,
                    &text_style,
                    true,
                    &engine,
                );
                shaped.break_lines(hint_w, self.align, None);
                shaped.size()
            } else {
                [0.0, 0.0]
            };

            let pref_w = sanitize_non_negative(raw_w);
            let pref_h = sanitize_non_negative(raw_h).max(fallback_h);

            sanitize_measured(
                Bounds::xy(0.0, 0.0),
                Bounds::xy(pref_w, pref_h),
                Bounds::xy(Constraints::UNBOUNDED, Constraints::UNBOUNDED),
            )
        }
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        _children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let sanitized = sanitize_bounds(bounds);
        self.last_bounds = sanitized;

        let engine = ctx.get_or_init_resource(TextEngine::new);
        let (text_layout, font_gen_changed) = {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let text_style = self.layout_text_style(cache.cached_text_color);
            let ph_color = self.layout_placeholder_color(cache.cached_placeholder_color);
            let result = cache.ensure_laid_out_text(
                &self.buffer,
                &text_style,
                self.multiline,
                self.align,
                sanitized,
                &engine,
            );
            if self.display_is_empty() && !self.placeholder.is_empty() {
                let _ = cache.ensure_laid_out_placeholder(
                    &self.placeholder,
                    ph_color,
                    LayoutConfig {
                        style: &text_style,
                        multiline: self.multiline,
                        align: self.align,
                    },
                    sanitized,
                    &engine,
                );
            }
            result
        };

        let scroll_changed = if !has_positive_xy(sanitized) {
            self.clamp_scroll_offset(sanitized, text_layout.as_deref())
        } else if self.needs_caret_scroll {
            self.needs_caret_scroll = false;
            self.ensure_caret_visible(sanitized, text_layout.as_deref())
        } else {
            self.clamp_scroll_offset(sanitized, text_layout.as_deref())
        };

        if font_gen_changed || scroll_changed {
            LayoutEffect::RenderChanged
        } else {
            LayoutEffect::Unchanged
        }
    }

    fn render(&self, bounds: Bounds, ctx: &mut Context<'_>) -> Draw {
        if !has_positive_xy(bounds) {
            return Draw::default();
        }
        let mut draw = Draw {
            color: Default::default(),
            mask: Some(
                ShapeStyle::rect()
                    .clip_mask(bounds, ctx)
                    .unwrap_or_else(empty_clip_mask),
            ),
        };

        let colors = self.resolve_colors(ctx);
        let text_style = self.style_with_color(colors.text);

        let scroll_tx = Matrix4::new_translation(&Vector3::new(
            -self.scroll_offset[0],
            -self.scroll_offset[1],
            0.0,
        ));
        let engine = ctx.get_or_init_resource(TextEngine::new);
        let key = LayoutKey::from_bounds(bounds);

        let (text_layout, cached_text_paint, placeholder_layout, cached_ph_paint) = {
            let mut cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if !self.display_is_empty() {
                let (layout, _) = cache.ensure_laid_out_text(
                    &self.buffer,
                    &text_style,
                    self.multiline,
                    self.align,
                    bounds,
                    &engine,
                );
                (layout, cache.cached_text_paint.clone(), None, None)
            } else if !self.placeholder.is_empty() {
                let ph = cache.ensure_laid_out_placeholder(
                    &self.placeholder,
                    colors.placeholder,
                    LayoutConfig {
                        style: &text_style,
                        multiline: self.multiline,
                        align: self.align,
                    },
                    bounds,
                    &engine,
                );
                (None, None, ph, cache.cached_placeholder_paint.clone())
            } else {
                (None, None, None, None)
            }
        };

        // 1. Selection highlight rectangles (when directly focused, non-collapsed, not composing).
        if self.focus_presence.is_direct()
            && !self.buffer.is_composing()
            && !self.buffer.selection().is_collapsed()
            && let Some(layout) = text_layout.as_deref()
        {
            let sel = self.buffer.selection();
            let anchor = TextCursor::new(sel.anchor, TextAffinity::Downstream);
            let focus = self.buffer.cursor();
            for rect in layout.selection_rects(anchor, focus) {
                push_solid_rect(&mut draw, rect, colors.selection, &scroll_tx, ctx);
            }
        }

        // 2. Active IME clause highlight (when composing with a non-empty subcursor range).
        if self.buffer.is_composing()
            && let Some((_, Some(clause_range))) = self.buffer.preedit_display_ranges()
            && clause_range.start < clause_range.end
            && let Some(layout) = text_layout.as_deref()
        {
            let anchor = TextCursor::new(clause_range.start, TextAffinity::Downstream);
            let focus = TextCursor::new(clause_range.end, TextAffinity::Downstream);
            for rect in layout.selection_rects(anchor, focus) {
                push_solid_rect(&mut draw, rect, colors.selection, &scroll_tx, ctx);
            }
        }

        // 3. Text paint or placeholder paint.
        if let Some(layout) = text_layout.as_deref() {
            let paint = if let Some(cached) = cached_text_paint {
                cached
            } else {
                let built = build_text_paint(layout, 1.0, ctx);
                let mut cache = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if cache.last_text_key == Some(key) {
                    cache.cached_text_paint = Some(built.clone());
                }
                built
            };
            if let Some(mut paint) = paint {
                paint.transform = scroll_tx * paint.transform;
                draw.color.push(paint);
            }
        } else if let Some(ph_layout) = placeholder_layout.as_deref() {
            let paint = if let Some(cached) = cached_ph_paint {
                cached
            } else {
                let built = build_text_paint(ph_layout, 1.0, ctx);
                let mut cache = self
                    .cache
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if cache.last_placeholder_key == Some(key) {
                    cache.cached_placeholder_paint = Some(built.clone());
                }
                built
            };
            if let Some(mut paint) = paint {
                paint.transform = scroll_tx * paint.transform;
                draw.color.push(paint);
            }
        }

        // 4. Caret rectangle: steady composition caret when IME preedit has a collapsed cursor
        // `Some((a, b))` with `a == b`, or blinking caret when collapsed and not composing.
        let show_normal_caret = !self.buffer.is_composing()
            && self.caret_visible
            && self.buffer.selection().is_collapsed();
        let show_ime_caret = self
            .buffer
            .preedit()
            .is_some_and(|p| matches!(p.cursor, Some((a, b)) if a == b));

        if self.focus_presence.is_direct()
            && !self.disabled
            && !self.read_only
            && (show_normal_caret || show_ime_caret)
        {
            let caret_color = colors.caret;
            let caret_rect = if let Some(layout) = text_layout.as_deref() {
                let mut rect =
                    layout.caret_rect(self.buffer.display_caret_cursor(), self.caret_width);
                if rect.height <= 0.0 {
                    rect.height = self.resolve_fallback_line_height(ctx);
                }
                rect
            } else {
                TextRect {
                    x: self.empty_caret_x(bounds),
                    y: 0.0,
                    width: self.caret_width,
                    height: self.resolve_fallback_line_height(ctx),
                }
            };
            push_solid_rect(&mut draw, caret_rect, caret_color, &scroll_tx, ctx);
        }

        draw
    }
}

#[inline]
fn is_primary_shortcut_mod(key: &KeyInput) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        key.ctrl_held() || key.super_held()
    }
    #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
    {
        key.super_held()
    }
    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "macos")))]
    {
        key.ctrl_held()
    }
}

#[inline]
fn is_secondary_cmd_mod(key: &KeyInput) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        key.ctrl_held() && key.super_held()
    }
    #[cfg(all(not(target_arch = "wasm32"), target_os = "macos"))]
    {
        key.ctrl_held()
    }
    #[cfg(all(not(target_arch = "wasm32"), not(target_os = "macos")))]
    {
        key.super_held()
    }
}

fn break_input_lines(layout: &mut TextLayout, multiline: bool, align: TextAlign, bounds: Bounds) {
    let bw = sanitize_non_negative(bounds.x);
    if multiline {
        let max_w = (bw > 0.0).then_some(bw);
        layout.break_lines(max_w, align, None);
    } else {
        // Single-line never wraps; align inside `bounds.x` only when content fits so overflowing
        // lines always start at `x = 0` for horizontal caret scrolling.
        layout.break_lines(None, align, None);
        if align != TextAlign::Start && bw > 0.0 && layout.size()[0] < bw {
            layout.break_lines(Some(bw), align, None);
        }
    }
}

fn push_solid_rect(
    draw: &mut Draw,
    rect: TextRect,
    color: Color,
    scroll_tx: &Matrix4<f32>,
    ctx: &mut Context<'_>,
) {
    let w = sanitize_non_negative(rect.width);
    let h = sanitize_non_negative(rect.height);
    if w <= 0.0 || h <= 0.0 || color.is_transparent() {
        return;
    }
    let x = sanitize_finite(rect.x, 0.0);
    let y = sanitize_finite(rect.y, 0.0);
    let rect_tx = Matrix4::new_translation(&Vector3::new(x, y, 0.0))
        * Matrix4::new_nonuniform_scaling(&Vector3::new(w, h, 1.0));
    draw.color.push(Paint {
        mesh: render_interface::unit_quad(),
        texture: solid_texture(color, ctx),
        transform: *scroll_tx * rect_tx,
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    });
}

#[inline]
fn canonical_f32_bits(value: f32) -> u32 {
    if value == 0.0 {
        0.0_f32.to_bits()
    } else if value.is_nan() {
        f32::NAN.to_bits()
    } else {
        value.to_bits()
    }
}

#[inline]
fn scroll_moved(a: [f32; 2], b: [f32; 2]) -> bool {
    (b[0] - a[0]).abs() > SCROLL_EPSILON || (b[1] - a[1]).abs() > SCROLL_EPSILON
}

fn styles_same_layout(a: &TextStyle, b: &TextStyle) -> bool {
    a.family() == b.family()
        && a.fallback_families() == b.fallback_families()
        && a.size() == b.size()
        && a.weight() == b.weight()
        && a.style() == b.style()
        && a.height() == b.height()
        && a.spacing() == b.spacing()
        && a.has_underline() == b.has_underline()
        && a.has_strikethrough() == b.has_strikethrough()
}

fn extract_scroll_delta(event: &DeviceEvent) -> Option<[f32; 2]> {
    match event.event() {
        DeviceEventData::MouseInput {
            event: Some(MouseInput::Scroll { delta }),
            ..
        } => Some(*delta),
        DeviceEventData::MouseInput {
            event: Some(MouseInput::ScrollRaw { delta }),
            ..
        } => Some(match *delta {
            ScrollDelta::PixelDelta(d) => d,
            ScrollDelta::LineDelta(lx, ly) => [
                lx * PIXELS_PER_LINE_FALLBACK,
                ly * PIXELS_PER_LINE_FALLBACK,
            ],
        }),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::marker::PhantomData;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Position;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::tree::reconcile::DeclContext;
    use matcha_better_tree::widget::FocusReason;
    use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;
    use matcha_window::event::device_event::{
        Code, DeviceEventState, KeyboardState, Location,
    };

    use crate::model::GenericFamily;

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

    fn key_press(
        code: Code,
        logical_key: Key,
        text: Option<&str>,
        mods: Modifiers,
    ) -> DeviceEvent {
        let mut device = DeviceEventState::default();
        if !mods.is_empty() {
            let _ = device.process(DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
                mods,
            )));
        }
        device
            .process(DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                physical_key: code,
                logical_key,
                text: text.map(str::to_owned),
                location: Location::Standard,
                state: ElementState::Pressed(0),
                repeat: false,
                snapshot: KeyboardState::default(),
            })))
            .expect("keyboard press event")
    }

    fn primary_mod() -> Modifiers {
        if cfg!(target_os = "macos") {
            Modifiers::META
        } else {
            Modifiers::CONTROL
        }
    }

    struct MeasureProbe<V: View> {
        observed: Arc<Mutex<Option<Measured>>>,
        layout_count: Arc<AtomicUsize>,
        child: V,
    }

    impl<V: View> MeasureProbe<V> {
        fn new(child: V) -> (Self, Arc<Mutex<Option<Measured>>>, Arc<AtomicUsize>) {
            let observed = Arc::new(Mutex::new(None));
            let layout_count = Arc::new(AtomicUsize::new(0));
            (
                Self {
                    observed: Arc::clone(&observed),
                    layout_count: Arc::clone(&layout_count),
                    child,
                },
                observed,
                layout_count,
            )
        }
    }

    impl<V: View> View for MeasureProbe<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            MeasureProbeWidget::<V> {
                observed: Arc::clone(&self.observed),
                layout_count: Arc::clone(&self.layout_count),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct MeasureProbeWidget<V: View> {
        observed: Arc<Mutex<Option<Measured>>>,
        layout_count: Arc<AtomicUsize>,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for MeasureProbeWidget<V> {
        type V = MeasureProbe<V>;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(constraints, ctx);
            });
            *self.observed.lock().expect("probe lock") = Some(out);
            out
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            self.layout_count.fetch_add(1, Ordering::Relaxed);
            children.for_each(|_, mut child| {
                let m = child.measure(Constraints::from_max_bounds(bounds), ctx);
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

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    struct Pair<A: View, B: View> {
        first: A,
        second: B,
    }

    impl<A: View, B: View> View for Pair<A, B> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            PairWidget::<A, B>(PhantomData)
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.first);
            children.child(&self.second);
        }
    }

    struct PairWidget<A: View, B: View>(PhantomData<fn() -> (A, B)>);

    impl<A: View, B: View> Widget for PairWidget<A, B> {
        type V = Pair<A, B>;

        fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            Dirty::empty()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            children.for_each(|_, mut child| {
                let _ = child.measure(constraints, ctx);
            });
            Measured::exact(Bounds::xy(200.0, 40.0))
        }

        fn layout(
            &mut self,
            bounds: Bounds,
            mut children: Children<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> LayoutEffect {
            let mut idx = 0usize;
            children.for_each(|_, mut child| {
                let x = (idx as f32) * 100.0;
                child.layout(
                    Position {
                        bounds: Bounds::xy(100.0, bounds.y),
                        affine: Matrix4::new_translation(&Vector3::new(x, 0.0, 0.0)),
                    },
                    ctx,
                );
                idx += 1;
            });
            LayoutEffect::Unchanged
        }

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    fn setup_tree<V: View>(
        view: &V,
        bounds: Bounds,
        env: FrameEnv,
        services: &mut Services,
    ) -> Tree {
        let mut tree = Tree::new();
        tree.update(view, env, services);
        let _ = poll::poll(&mut tree, env, services);
        layout::layout(&mut tree, bounds, env, services);
        let _ = input::sync_input_state(&mut tree, env, services);
        tree
    }

    #[test]
    fn builder_defaults_sanitization_and_view_metadata() {
        let input_view = TextInput::new("hello")
            .placeholder("enter text")
            .placeholder_color(Color::rgba(0.4, 0.4, 0.4, 1.0))
            .font_size(18.0)
            .font_family(FontFamily::Monospace)
            .font_weight(FontWeight::BOLD)
            .color(Color::WHITE)
            .line_height(LineHeight::font_size_relative(1.4))
            .align(TextAlign::Center)
            .caret_color(Color::rgb(1.0, 0.0, 0.0))
            .caret_width(-5.0)
            .selection_color(Color::rgba(0.1, 0.2, 0.3, 0.5))
            .multiline(true)
            .read_only(false)
            .disabled(false)
            .auto_focus(true)
            .key(42)
            .label("editor");

        assert_eq!(View::key(&input_view), Some(42));
        assert_eq!(View::label(&input_view), Some("editor"));
        assert_eq!(input_view.caret_width, 0.0);
        assert!(format!("{input_view:?}").contains("TextInput"));

        let nan_width = TextInput::new("").caret_width(f32::NAN);
        assert_eq!(nan_width.caret_width, 0.0);
    }

    #[test]
    fn single_line_and_multiline_measurement_semantics() {
        let mut services = test_services();
        let env = FrameEnv::default();

        // Empty single-line still has positive 1-line height and unbounded max width.
        let (probe, observed, _) = MeasureProbe::new(TextInput::new("").font_size(16.0));
        let _tree = setup_tree(&probe, Bounds::xy(200.0, 40.0), env, &mut services);
        let m = observed.lock().expect("lock").expect("measured");
        assert_eq!(m.min.x, 0.0);
        assert_eq!(m.max.x, Constraints::UNBOUNDED);
        assert!(m.preferred.y >= 14.0, "empty input must have 1-line height");
        assert_eq!(m.min.y, m.preferred.y);
        assert_eq!(m.max.y, m.preferred.y);

        // Placeholder widens preferred width when text is empty.
        let (probe_ph, obs_ph, _) =
            MeasureProbe::new(TextInput::new("").placeholder("Search files...").font_size(16.0));
        let _tree = setup_tree(&probe_ph, Bounds::xy(200.0, 40.0), env, &mut services);
        let m_ph = obs_ph.lock().expect("lock").expect("measured");
        assert!(m_ph.preferred.x > 0.0);

        // Multiline wraps within max_x and grows preferred height.
        let long = "alpha beta gamma delta epsilon zeta eta theta iota kappa";
        let (probe_ml, obs_ml, _) = MeasureProbe::new(
            TextInput::new(long).multiline(true).font_size(16.0),
        );
        let _tree = setup_tree(&probe_ml, Bounds::xy(80.0, 200.0), env, &mut services);
        let m_ml = obs_ml.lock().expect("lock").expect("measured");
        assert_eq!(m_ml.min.x, 0.0);
        assert_eq!(m_ml.max.x, Constraints::UNBOUNDED);
        assert_eq!(m_ml.max.y, Constraints::UNBOUNDED);
        assert!(
            m_ml.preferred.y > m.preferred.y * 1.5,
            "wrapped multiline should exceed single-line height: {} vs {}",
            m_ml.preferred.y,
            m.preferred.y
        );
    }

    #[test]
    fn shared_state_commits_before_on_change_and_observes_external_updates() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("hi");
        let observed_in_cb = Arc::new(Mutex::new(Vec::<(String, String)>::new()));

        let s_cb = state.clone();
        let obs_cb = Arc::clone(&observed_in_cb);
        let view = TextInput::with_state(state.clone())
            .auto_focus(true)
            .on_change(move |next| {
                // Reading `TextState` inside `on_change` must never deadlock and must observe
                // the committed text immediately.
                let committed = s_cb.text();
                obs_cb.lock().expect("lock").push((next, committed));
            });

        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        let ev = key_press(Code::KeyX, Key::Character("!".into()), Some("!"), Modifiers::empty());
        let eff = input::input(&mut tree, &ev, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(state.text(), "hi!");
        assert_eq!(
            *observed_in_cb.lock().expect("lock"),
            vec![("hi!".to_owned(), "hi!".to_owned())]
        );

        // External mutation on `TextState` is detected by `poll` via revision bump and
        // preserves/clamps the existing caret at byte 3 ("ext|ernal").
        state.set_text("external");
        let poll_res = poll::poll(&mut tree, env, &mut services);
        assert!(poll_res.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
        assert_eq!(state.selection(), TextSelection::collapsed(3));

        // Follow-up backspace deletes byte 2 ('t') -> "exernal".
        let bs = key_press(
            Code::Backspace,
            Key::Named(NamedKey::Backspace),
            None,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &bs, env, &mut services);
        assert_eq!(state.text(), "exernal");
    }

    #[test]
    fn init_vs_always_sync_and_callback_only_update_is_clean() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let changes = Arc::new(Mutex::new(Vec::<String>::new()));

        // Init mode retains local edits across updates, and callback-only update avoids relayout.
        let c1 = Arc::clone(&changes);
        let (probe, _, layout_count) = MeasureProbe::new(
            TextInput::new("a")
                .auto_focus(true)
                .on_change(move |s| c1.lock().expect("lock").push(s)),
        );
        let mut tree = setup_tree(&probe, Bounds::xy(200.0, 32.0), env, &mut services);
        assert_eq!(layout_count.load(Ordering::Relaxed), 1);

        let ev = key_press(Code::KeyB, Key::Character("b".into()), Some("b"), Modifiers::empty());
        let _ = input::input(&mut tree, &ev, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        let count_after_type = layout_count.load(Ordering::Relaxed);

        // Update with Init("different") + new callback: keeps "ab" and triggers NO relayout!
        let c2 = Arc::clone(&changes);
        let probe2 = MeasureProbe {
            observed: Arc::clone(&probe.observed),
            layout_count: Arc::clone(&layout_count),
            child: TextInput::new("different")
                .auto_focus(true)
                .on_change(move |s| c2.lock().expect("lock").push(s)),
        };
        tree.update(&probe2, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        assert_eq!(layout_count.load(Ordering::Relaxed), count_after_type);

        // Typing 'c' appends to retained "ab" -> "abc".
        let ev_c = key_press(Code::KeyC, Key::Character("c".into()), Some("c"), Modifiers::empty());
        let _ = input::input(&mut tree, &ev_c, env, &mut services);
        assert_eq!(changes.lock().expect("lock").last().map(String::as_str), Some("abc"));

        // Switching to Always("abc") matches current text -> preserves caret/selection and no relayout.
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        let before_same_always = layout_count.load(Ordering::Relaxed);
        let probe3 = MeasureProbe {
            observed: Arc::clone(&probe.observed),
            layout_count: Arc::clone(&layout_count),
            child: TextInput::new("")
                .value("abc")
                .on_change({
                    let c = Arc::clone(&changes);
                    move |s| c.lock().expect("lock").push(s)
                }),
        };
        tree.update(&probe3, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        assert_eq!(layout_count.load(Ordering::Relaxed), before_same_always);

        // Always("override") replaces text when different and clamps caret (byte 3: "ove|rride").
        let probe4 = MeasureProbe {
            observed: Arc::clone(&probe.observed),
            layout_count: Arc::clone(&layout_count),
            child: TextInput::new("")
                .value("override")
                .on_change({
                    let c = Arc::clone(&changes);
                    move |s| c.lock().expect("lock").push(s)
                }),
        };
        tree.update(&probe4, env, &mut services);
        let ev_d = key_press(Code::KeyD, Key::Character("d".into()), Some("d"), Modifiers::empty());
        let _ = input::input(&mut tree, &ev_d, env, &mut services);
        assert_eq!(
            changes.lock().expect("lock").last().map(String::as_str),
            Some("ovedrride")
        );
    }

    #[test]
    fn single_line_submit_multiline_enter_and_tab_traversal() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let submitted = Arc::new(Mutex::new(Vec::<String>::new()));
        let focus_second = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let state_second = TextState::with_text("line1");

        let sub = Arc::clone(&submitted);
        let f2 = Arc::clone(&focus_second);
        let pair = Pair {
            first: TextInput::new("query")
                .auto_focus(true)
                .on_submit(move |s| sub.lock().expect("lock").push(s)),
            second: TextInput::with_state(state_second.clone())
                .multiline(true)
                .on_focus_change(move |fc| f2.lock().expect("lock").push(fc)),
        };

        let mut tree = setup_tree(&pair, Bounds::xy(200.0, 40.0), env, &mut services);

        // Single-line Enter fires on_submit.
        let enter = key_press(
            Code::Enter,
            Key::Named(NamedKey::Enter),
            Some("\n"),
            Modifiers::empty(),
        );
        let eff = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(*submitted.lock().expect("lock"), vec!["query".to_owned()]);

        // Tab continues propagation so framework moves focus to `second`.
        let tab = key_press(
            Code::Tab,
            Key::Named(NamedKey::Tab),
            None,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &tab, env, &mut services);
        assert_eq!(
            *focus_second.lock().expect("lock"),
            vec![FocusChange::new(Presence::Direct, FocusReason::Keyboard)]
        );

        // Multiline Enter inserts '\n'.
        let _ = input::input(&mut tree, &enter, env, &mut services);
        assert_eq!(state_second.text(), "line1\n");
    }

    #[test]
    fn ime_lifecycle_cursor_and_read_only_disabled_guards() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("ab");

        let view = TextInput::with_state(state.clone()).auto_focus(true);
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        // Focused editable TextInput enables IME and reports caret area within bounds.
        assert!(services.is_ime_allowed());
        let area = services.ime_cursor_area().expect("ime cursor area");
        assert!(area.position[0] >= 0.0 && area.position[0] <= 200.0);
        assert!(area.position[1] >= 0.0 && area.position[1] <= 32.0);
        assert!(area.size[1] > 0.0);

        // Preedit shows inline without changing committed TextState yet; Commit inserts it.
        let preedit_ev = DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "日本".to_owned(),
            cursor: Some((0, 3)),
        }));
        let pre_eff = input::input(&mut tree, &preedit_ev, env, &mut services);
        assert_eq!(pre_eff.propagation, Propagation::Stop);
        assert!(pre_eff.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
        assert_eq!(state.text(), "ab");

        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        let scene_preedit = render::render(&mut tree, env, &mut services).expect("render preedit");
        // Clause highlight + text paint (caret hidden during composition).
        assert!(scene_preedit.phases[0].objects.len() >= 2);
        assert!(!scene_preedit.pixel_masks.is_empty());

        let commit_ev = DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Commit {
            text: "日本".to_owned(),
        }));
        let com_eff = input::input(&mut tree, &commit_ev, env, &mut services);
        assert_eq!(com_eff.propagation, Propagation::Stop);
        assert_eq!(state.text(), "ab日本");

        // Read-only disables IME and blocks edits while allowing Ctrl+A selection.
        let ro_view = TextInput::with_state(state.clone()).read_only(true);
        tree.update(&ro_view, env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        assert!(!services.is_ime_allowed());

        let type_x = key_press(Code::KeyX, Key::Character("x".into()), Some("x"), Modifiers::empty());
        let _ = input::input(&mut tree, &type_x, env, &mut services);
        assert_eq!(state.text(), "ab日本");

        let select_all = key_press(Code::KeyA, Key::Character("a".into()), None, primary_mod());
        let _ = input::input(&mut tree, &select_all, env, &mut services);
        assert_eq!(state.selection(), TextSelection::new(0, "ab日本".len()));

        // Disabled drops focus and cursor override.
        let dis_view = TextInput::with_state(state.clone()).disabled(true);
        tree.update(&dis_view, env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);
        assert!(!services.is_ime_allowed());
        assert_eq!(services.cursor_icon(), CursorIcon::Default);
    }

    #[test]
    fn caret_blinking_toggles_on_500ms_boundaries_and_stops_when_selected() {
        let mut services = test_services();
        let t0 = FrameEnv::default().frame_time;
        let env0 = FrameEnv::default().with_frame_time(t0);
        let state = TextState::with_text("abc");
        let view = TextInput::with_state(state.clone()).auto_focus(true);

        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env0, &mut services);
        let poll0 = poll::poll(&mut tree, env0, &mut services);
        assert!(matches!(poll0.next_poll, NextPoll::WaitUntil(_)));

        let scene_on = render::render(&mut tree, env0, &mut services).expect("render on");
        let count_with_caret = scene_on.phases[0].objects.len();

        // At +500ms caret flips off.
        let env1 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(500));
        let poll1 = poll::poll(&mut tree, env1, &mut services);
        assert!(poll1.dirty.contains(Dirty::RENDER));
        let scene_off = render::render(&mut tree, env1, &mut services).expect("render off");
        assert_eq!(scene_off.phases[0].objects.len() + 1, count_with_caret);

        // At +1000ms caret flips back on.
        let env2 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(1000));
        let poll2 = poll::poll(&mut tree, env2, &mut services);
        assert!(poll2.dirty.contains(Dirty::RENDER));
        let scene_on2 = render::render(&mut tree, env2, &mut services).expect("render on2");
        assert_eq!(scene_on2.phases[0].objects.len(), count_with_caret);

        // Non-collapsed selection stops blinking (`NextPoll::Wait`) and renders selection rect.
        state.set_selection(TextSelection::new(0, 3));
        let poll_sel = poll::poll(&mut tree, env2, &mut services);
        assert_eq!(poll_sel.next_poll, NextPoll::Wait);
    }

    #[test]
    fn pointer_click_drag_double_triple_click_and_cursor_icon() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("hello world");
        let view = TextInput::with_state(state.clone());
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        let mut device = DeviceEventState::default();
        let move_in = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [10.0, 10.0],
                }),
            }))
            .expect("move");
        let _ = input::input(&mut tree, &move_in, env, &mut services);
        assert_eq!(services.cursor_icon(), CursorIcon::Text);

        // Single click near left edge sets collapsed cursor near start.
        let press1 = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("press1");
        let eff1 = input::input(&mut tree, &press1, env, &mut services);
        assert_eq!(eff1.propagation, Propagation::Stop);
        assert!(state.selection().is_collapsed());

        // Drag to far right extends selection.
        let drag_right = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [190.0, 10.0],
                }),
            }))
            .expect("drag");
        let _ = input::input(&mut tree, &drag_right, env, &mut services);
        assert!(!state.selection().is_collapsed());
        assert_eq!(state.selection().end(), "hello world".len());

        let rel1 = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("rel1");
        let _ = input::input(&mut tree, &rel1, env, &mut services);

        // Direct double-click selects word ("hello"); triple-click selects line ("hello world").
        let dbl = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Click {
                click_state: ElementState::Pressed(2),
                button: MouseLogicalButton::Primary,
            }),
        })
        .transform(Matrix4::new_translation(&Vector3::new(-8.0, -10.0, 0.0)));
        let _ = input::input(&mut tree, &dbl, env, &mut services);
        assert_eq!(state.selection(), TextSelection::new(0, 5));

        let triple = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Click {
                click_state: ElementState::Pressed(3),
                button: MouseLogicalButton::Primary,
            }),
        })
        .transform(Matrix4::new_translation(&Vector3::new(-8.0, -10.0, 0.0)));
        let _ = input::input(&mut tree, &triple, env, &mut services);
        assert_eq!(state.selection(), TextSelection::new(0, "hello world".len()));
    }

    #[test]
    fn multiline_scroll_wheel_consumes_when_scrollable_and_continues_at_edge() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let text = (0..20)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let view = TextInput::new(text).multiline(true).font_size(16.0);
        let mut tree = setup_tree(&view, Bounds::xy(120.0, 50.0), env, &mut services);

        let mut device = DeviceEventState::default();
        let move_in = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [20.0, 20.0],
                }),
            }))
            .expect("move");
        let _ = input::input(&mut tree, &move_in, env, &mut services);

        let wheel_down = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta([0.0, -40.0]),
                }),
            }))
            .expect("wheel down");
        let eff_down = input::input(&mut tree, &wheel_down, env, &mut services);
        assert_eq!(eff_down.propagation, Propagation::Stop);
        assert!(eff_down.dirty.contains(Dirty::RENDER));

        // Scrolling upward past top returns Continue.
        let wheel_up = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta([0.0, 500.0]),
                }),
            }))
            .expect("wheel up");
        let eff_back = input::input(&mut tree, &wheel_up, env, &mut services);
        assert_eq!(eff_back.propagation, Propagation::Stop);
        let eff_edge = input::input(&mut tree, &wheel_up, env, &mut services);
        assert_eq!(eff_edge.propagation, Propagation::Continue);
    }

    #[test]
    fn keyboard_navigation_word_deletion_and_shift_click_selection() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("alpha beta gamma");
        let view = TextInput::with_state(state.clone()).auto_focus(true);
        let mut tree = setup_tree(&view, Bounds::xy(300.0, 32.0), env, &mut services);

        // Ctrl/Cmd+Left jumps before "gamma"; Shift+End selects "gamma"; Delete removes it.
        let word_left = key_press(
            Code::ArrowLeft,
            Key::Named(NamedKey::ArrowLeft),
            None,
            primary_mod(),
        );
        let _ = input::input(&mut tree, &word_left, env, &mut services);
        assert_eq!(state.selection(), TextSelection::collapsed(11));

        let shift_end = key_press(
            Code::End,
            Key::Named(NamedKey::End),
            None,
            Modifiers::SHIFT,
        );
        let _ = input::input(&mut tree, &shift_end, env, &mut services);
        assert_eq!(state.selection(), TextSelection::new(11, 16));

        let del = key_press(
            Code::Delete,
            Key::Named(NamedKey::Delete),
            None,
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &del, env, &mut services);
        assert_eq!(state.text(), "alpha beta ");

        // Ctrl/Cmd+Backspace deletes "beta ".
        let word_bs = key_press(
            Code::Backspace,
            Key::Named(NamedKey::Backspace),
            None,
            primary_mod(),
        );
        let _ = input::input(&mut tree, &word_bs, env, &mut services);
        assert_eq!(state.text(), "alpha ");

        // Home moves to byte 0; Shift+click at far right extends selection to end.
        let home = key_press(Code::Home, Key::Named(NamedKey::Home), None, Modifiers::empty());
        let _ = input::input(&mut tree, &home, env, &mut services);
        assert_eq!(state.selection(), TextSelection::collapsed(0));

        let shift_mods = DeviceEvent::stateless(DeviceEventData::ModifiersChanged(
            Modifiers::SHIFT,
        ));
        let _ = input::input(&mut tree, &shift_mods, env, &mut services);
        let shift_click = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Click {
                click_state: ElementState::Pressed(1),
                button: MouseLogicalButton::Primary,
            }),
        })
        .transform(Matrix4::new_translation(&Vector3::new(-250.0, -10.0, 0.0)));
        let _ = input::input(&mut tree, &shift_click, env, &mut services);
        assert_eq!(state.selection(), TextSelection::new(0, "alpha ".len()));
    }

    #[test]
    fn late_font_registration_invalidates_text_input_via_poll() {
        let font_path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../matcha-web/src/assets/NotoSansJP-VF.ttf");
        let Ok(font_bytes) = std::fs::read(&font_path) else {
            return;
        };

        let mut services = Services::new();
        let engine = services.insert_resource(TextEngine::empty());
        let env = FrameEnv::default();
        let view = TextInput::new("hello").font_size(16.0);
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);
        let _ = render::render(&mut tree, env, &mut services).expect("render empty font");

        // Before font registration, poll reports no invalidation.
        let before = poll::poll(&mut tree, env, &mut services);
        assert!(before.dirty.is_empty());

        // Registering a font bumps engine generation -> poll requests LAYOUT | RENDER.
        assert!(engine.register_font_bytes(font_bytes) > 0);
        assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
        let after = poll::poll(&mut tree, env, &mut services);
        assert!(after.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
    }

    #[test]
    fn reentrant_callbacks_blink_restart_and_zero_area_render() {
        let mut services = test_services();
        let t0 = FrameEnv::default().frame_time;
        let env0 = FrameEnv::default().with_frame_time(t0);
        let state = TextState::new();
        let submitted = Arc::new(Mutex::new(Vec::<String>::new()));

        let s_change = state.clone();
        let s_submit = state.clone();
        let sub_log = Arc::clone(&submitted);
        let view = TextInput::with_state(state.clone())
            .auto_focus(true)
            .on_change(move |text| {
                // Reentrant uppercase sanitizer inside `on_change`.
                s_change.set_text(text.to_uppercase());
            })
            .on_submit(move |text| {
                sub_log.lock().expect("lock").push(text);
                // Reentrant clear inside `on_submit`.
                s_submit.clear();
            });

        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env0, &mut services);

        // Type 'a' then immediately press Enter in the same frame (no intermediate poll/update).
        let key_a = key_press(Code::KeyA, Key::Character("a".into()), Some("a"), Modifiers::empty());
        let _ = input::input(&mut tree, &key_a, env0, &mut services);
        assert_eq!(state.text(), "A");

        let enter = key_press(
            Code::Enter,
            Key::Named(NamedKey::Enter),
            Some("\n"),
            Modifiers::empty(),
        );
        let enter_eff = input::input(&mut tree, &enter, env0, &mut services);
        assert!(enter_eff.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
        assert_eq!(*submitted.lock().expect("lock"), vec!["A".to_owned()]);
        assert_eq!(state.text(), "");

        // Blink restart: select non-collapsed, poll to reset anchor, then collapse externally
        // on an odd 500ms step -> caret must appear immediately on that poll.
        state.set_text("xy");
        state.set_selection(TextSelection::new(0, 2));
        let _ = poll::poll(&mut tree, env0, &mut services);

        state.set_selection(TextSelection::collapsed(2));
        let env_odd = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(500));
        let poll_odd = poll::poll(&mut tree, env_odd, &mut services);
        assert!(poll_odd.dirty.contains(Dirty::RENDER));
        assert!(matches!(poll_odd.next_poll, NextPoll::WaitUntil(_)));
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env_odd, &mut services);
        let scene_caret = render::render(&mut tree, env_odd, &mut services).expect("render caret");
        assert!(
            scene_caret.phases[0].objects.len() >= 2,
            "caret should be visible immediately after blink restarts"
        );

        // Zero-area leaf render emits neither paint objects nor clip masks.
        layout::layout(&mut tree, Bounds::xy(0.0, 0.0), env_odd, &mut services);
        let zero_scene = render::render(&mut tree, env_odd, &mut services).expect("render zero");
        assert!(zero_scene.phases[0].objects.is_empty());
        assert!(zero_scene.pixel_masks.is_empty());
    }

    struct PreviewMutator<V: View> {
        state: TextState,
        prefix: String,
        child: V,
    }

    impl<V: View> View for PreviewMutator<V> {
        type ChildData = ();

        fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
            PreviewMutatorWidget::<V> {
                state: self.state.clone(),
                prefix: self.prefix.clone(),
                _marker: PhantomData,
            }
        }

        fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
            children.child(&self.child);
        }
    }

    struct PreviewMutatorWidget<V: View> {
        state: TextState,
        prefix: String,
        _marker: PhantomData<fn() -> V>,
    }

    impl<V: View> Widget for PreviewMutatorWidget<V> {
        type V = PreviewMutator<V>;

        fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
            self.state = view.state.clone();
            self.prefix.clone_from(&view.prefix);
            Dirty::empty()
        }

        fn preview_input(
            &mut self,
            _bounds: Bounds,
            event: &DeviceEvent,
            _ctx: &mut Context<'_>,
        ) -> InputEffect {
            if matches!(event.event(), DeviceEventData::Keyboard(_)) {
                self.state.set_text(self.prefix.clone());
                self.state
                    .set_selection(TextSelection::collapsed(self.prefix.len()));
            }
            InputEffect::default()
        }

        fn measure(
            &self,
            constraints: Constraints,
            mut children: MeasureChildren<'_, ()>,
            ctx: &mut Context<'_>,
        ) -> Measured {
            let mut out = Measured::default();
            children.for_each(|_, mut child| {
                out = child.measure(constraints, ctx);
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

        fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
            Draw::default()
        }
    }

    #[test]
    fn preview_input_mutation_is_observed_before_text_input_handles_key() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("old");
        let view = PreviewMutator {
            state: state.clone(),
            prefix: "preview:".to_owned(),
            child: TextInput::with_state(state.clone()).auto_focus(true),
        };
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        let key_x = key_press(Code::KeyX, Key::Character("x".into()), Some("x"), Modifiers::empty());
        let eff = input::input(&mut tree, &key_x, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert!(eff.dirty.contains(Dirty::LAYOUT | Dirty::RENDER));
        assert_eq!(state.text(), "preview:x");
    }

    #[test]
    fn switching_shared_to_init_detaches_and_retains_buffer() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("shared");
        let changes = Arc::new(Mutex::new(Vec::<String>::new()));

        let view1 = TextInput::with_state(state.clone()).auto_focus(true);
        let mut tree = setup_tree(&view1, Bounds::xy(200.0, 32.0), env, &mut services);

        // Switch from Shared to Init("ignored"): retains "shared" instead of resetting to "ignored".
        let c = Arc::clone(&changes);
        let view2 = TextInput::new("ignored")
            .auto_focus(true)
            .on_change(move |s| c.lock().expect("lock").push(s));
        tree.update(&view2, env, &mut services);

        let key_excl = key_press(
            Code::Digit1,
            Key::Character("!".into()),
            Some("!"),
            Modifiers::empty(),
        );
        let _ = input::input(&mut tree, &key_excl, env, &mut services);
        assert_eq!(
            changes.lock().expect("lock").last().map(String::as_str),
            Some("shared!")
        );
        // Detached TextState is untouched.
        assert_eq!(state.text(), "shared");
    }

    #[test]
    fn alt_and_altgr_printable_text_insert_while_command_chords_do_not() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::new();
        let view = TextInput::with_state(state.clone()).auto_focus(true);
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        // macOS Option+8 -> '{' (Alt + printable key.text()).
        let opt_brace = key_press(Code::Digit8, Key::Character("{".into()), Some("{"), Modifiers::ALT);
        let eff = input::input(&mut tree, &opt_brace, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert_eq!(state.text(), "{");

        // Windows AltGr (Ctrl+Alt) -> '@' with printable key.text().
        let altgr_at = key_press(
            Code::KeyQ,
            Key::Character("@".into()),
            Some("@"),
            Modifiers::CONTROL | Modifiers::ALT,
        );
        let eff2 = input::input(&mut tree, &altgr_at, env, &mut services);
        assert_eq!(eff2.propagation, Propagation::Stop);
        assert_eq!(state.text(), "{@");

        // Alt+F menu shortcut with text: None must NOT insert 'f'.
        let alt_menu = key_press(Code::KeyF, Key::Character("f".into()), None, Modifiers::ALT);
        let eff_menu = input::input(&mut tree, &alt_menu, env, &mut services);
        assert_eq!(eff_menu.propagation, Propagation::Continue);
        assert_eq!(state.text(), "{@");

        // Pure Ctrl chord and Super chord must NOT insert text.
        let ctrl_z = key_press(
            Code::KeyZ,
            Key::Character("z".into()),
            Some("z"),
            Modifiers::CONTROL,
        );
        assert_eq!(
            input::input(&mut tree, &ctrl_z, env, &mut services).propagation,
            Propagation::Continue
        );
        let super_z = key_press(
            Code::KeyZ,
            Key::Character("z".into()),
            Some("z"),
            Modifiers::META,
        );
        assert_eq!(
            input::input(&mut tree, &super_z, env, &mut services).propagation,
            Propagation::Continue
        );
        assert_eq!(state.text(), "{@");
    }

    #[test]
    fn identical_replacement_collapses_selection_without_firing_on_change() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("a");
        state.set_selection(TextSelection::new(0, 1));
        let changes = Arc::new(AtomicUsize::new(0));
        let c = Arc::clone(&changes);
        let view = TextInput::with_state(state.clone())
            .auto_focus(true)
            .on_change(move |_| {
                c.fetch_add(1, Ordering::Relaxed);
            });
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        let key_a = key_press(Code::KeyA, Key::Character("a".into()), Some("a"), Modifiers::empty());
        let eff = input::input(&mut tree, &key_a, env, &mut services);
        assert_eq!(eff.propagation, Propagation::Stop);
        assert!(eff.dirty.contains(Dirty::RENDER));
        assert_eq!(state.text(), "a");
        assert_eq!(state.selection(), TextSelection::collapsed(1));
        assert_eq!(changes.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn autofocus_and_external_selection_reveal_caret_and_reset_blink() {
        let mut services = test_services();
        let t0 = FrameEnv::default().frame_time;
        let env0 = FrameEnv::default().with_frame_time(t0);
        let long_text = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        let state = TextState::with_text(long_text);
        let view = TextInput::with_state(state.clone())
            .auto_focus(true)
            .font_size(16.0);

        let mut tree = setup_tree(&view, Bounds::xy(60.0, 32.0), env0, &mut services);
        let _ = poll::poll(&mut tree, env0, &mut services);
        layout::layout(&mut tree, Bounds::xy(60.0, 32.0), env0, &mut services);
        let scene_end = render::render(&mut tree, env0, &mut services).expect("render scrolled end");
        // Text paint should be scrolled horizontally left (negative X translation) to reveal caret at end.
        let scrolled_x_end = scene_end.phases[0]
            .objects
            .iter()
            .map(|o| o.transform[(0, 3)])
            .fold(0.0_f32, f32::min);
        assert!(
            scrolled_x_end < -10.0,
            "expected autofocus on narrow field to scroll caret into view, min tx={scrolled_x_end}"
        );

        // Advance to +500ms so caret blinks OFF.
        let env_off = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(500));
        let _ = poll::poll(&mut tree, env_off, &mut services);

        // External set_selection to byte 0 must reset blink anchor (immediately visible on next
        // poll even at odd 500ms step) and scroll back to x = 0!
        state.set_selection(TextSelection::collapsed(0));
        let poll_sel = poll::poll(&mut tree, env_off, &mut services);
        assert!(poll_sel.dirty.contains(Dirty::RENDER));
        let scene_start = render::render(&mut tree, env_off, &mut services).expect("render start");
        assert!(
            scene_start.phases[0].objects.len() >= 2,
            "caret should be visible immediately after external set_selection resets blink anchor"
        );
        let scrolled_x_start = scene_start.phases[0]
            .objects
            .iter()
            .map(|o| o.transform[(0, 3)])
            .fold(0.0_f32, f32::min);
        assert!(
            scrolled_x_start >= -2.0,
            "expected external set_selection(0) to scroll back to start (modulo 1px glyph pad), min tx={scrolled_x_start}"
        );
    }

    #[test]
    fn multiline_horizontal_scroll_reveals_long_unbroken_word_and_clamps_back() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let long_url = "https://example.com/very_long_unbroken_segment_exceeding_narrow_viewport";
        let state = TextState::with_text(long_url);
        let view = TextInput::with_state(state.clone())
            .multiline(true)
            .auto_focus(true)
            .font_size(16.0);

        let mut tree = setup_tree(&view, Bounds::xy(70.0, 80.0), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(70.0, 80.0), env, &mut services);
        let scene_long = render::render(&mut tree, env, &mut services).expect("render long url");
        let min_tx = scene_long.phases[0]
            .objects
            .iter()
            .map(|o| o.transform[(0, 3)])
            .fold(0.0_f32, f32::min);
        assert!(
            min_tx < -10.0,
            "expected multiline horizontal scroll for long unbroken word, got min tx={min_tx}"
        );

        // Replacing with short text clamps horizontal scroll back to 0.
        state.set_text("short");
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(70.0, 80.0), env, &mut services);
        let scene_short = render::render(&mut tree, env, &mut services).expect("render short");
        let min_tx_short = scene_short.phases[0]
            .objects
            .iter()
            .map(|o| o.transform[(0, 3)])
            .fold(0.0_f32, f32::min);
        assert!(
            min_tx_short >= -2.0,
            "expected horizontal scroll to clamp back to 0 (modulo 1px glyph pad) when content fits, got {min_tx_short}"
        );
    }

    #[test]
    fn zero_area_blocks_hit_test_ime_and_blinking_then_resumes() {
        let mut services = test_services();
        let t0 = FrameEnv::default().frame_time;
        let env0 = FrameEnv::default().with_frame_time(t0);
        let state = TextState::with_text("hello");
        let view = TextInput::with_state(state).auto_focus(true);

        let mut tree = setup_tree(&view, Bounds::xy(0.0, 0.0), env0, &mut services);

        // Zero-area suppresses IME and blinking while focused.
        assert!(!services.is_ime_allowed());
        let p_zero = poll::poll(&mut tree, env0, &mut services);
        assert_eq!(p_zero.next_poll, NextPoll::Wait);

        // Expanding to positive bounds resumes IME and blinking cleanly while still focused.
        let env1 = FrameEnv::default().with_frame_time(t0 + Duration::from_millis(100));
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env1, &mut services);
        let _ = input::sync_input_state(&mut tree, env1, &mut services);
        assert!(services.is_ime_allowed());
        let p_pos = poll::poll(&mut tree, env1, &mut services);
        assert!(matches!(p_pos.next_poll, NextPoll::WaitUntil(_)));

        // Collapsing back to 0x0 causes hit_test to reject clicks at (0, 0).
        layout::layout(&mut tree, Bounds::xy(0.0, 0.0), env1, &mut services);
        let click_origin = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Click {
                click_state: ElementState::Pressed(1),
                button: MouseLogicalButton::Primary,
            }),
        });
        let eff = input::input(&mut tree, &click_origin, env1, &mut services);
        assert_eq!(eff.propagation, Propagation::Continue);
    }

    #[test]
    fn ime_preedit_collapsed_cursor_paints_steady_caret_and_none_hides_caret() {
        let mut services = test_services();
        let env = FrameEnv::default();
        let state = TextState::with_text("ab");
        let view = TextInput::with_state(state).auto_focus(true);
        let mut tree = setup_tree(&view, Bounds::xy(200.0, 32.0), env, &mut services);

        // Preedit with cursor: None -> only text paint (no caret, no clause highlight).
        let pre_none = DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "にほん".to_owned(),
            cursor: None,
        }));
        let _ = input::input(&mut tree, &pre_none, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        let scene_none = render::render(&mut tree, env, &mut services).expect("render none");
        let count_none = scene_none.phases[0].objects.len();

        // Preedit with collapsed cursor Some((3, 3)) -> paints steady composition caret (+1 object).
        let pre_collapsed = DeviceEvent::stateless(DeviceEventData::Ime(ImeEvent::Preedit {
            text: "にほん".to_owned(),
            cursor: Some((3, 3)),
        }));
        let _ = input::input(&mut tree, &pre_collapsed, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);
        let scene_caret = render::render(&mut tree, env, &mut services).expect("render ime caret");
        assert_eq!(
            scene_caret.phases[0].objects.len(),
            count_none + 1,
            "collapsed IME preedit cursor must paint a steady composition caret"
        );
    }

    #[test]
    fn color_resolver_inherits_provided_theme_and_repaints_on_toggle() {
        use matcha_better_tree::provide::Provide;

        #[derive(Debug, Clone, Copy, PartialEq)]
        struct InputTheme {
            text: Color,
            placeholder: Color,
            selection: Color,
            caret: Color,
        }

        let dark = InputTheme {
            text: Color::from_hex(0xF1_F5_F9),
            placeholder: Color::from_hex(0x8B_98_B2),
            selection: Color::from_hex(0x25_63_EB).with_alpha(0.35),
            caret: Color::from_hex(0x25_63_EB),
        };
        let light = InputTheme {
            text: Color::from_hex(0x0F_17_2A),
            placeholder: Color::from_hex(0x47_55_69),
            selection: Color::from_hex(0x10_B9_81).with_alpha(0.35),
            caret: Color::from_hex(0xDC_26_26),
        };

        let make_input = || {
            TextInput::new("Hello")
                .placeholder("Hint")
                .color_resolver(|ctx, colors| {
                    if let Some(theme) = ctx.inherited::<InputTheme>() {
                        colors.text = theme.text;
                        colors.placeholder = theme.placeholder;
                        colors.selection = theme.selection;
                        colors.caret = theme.caret;
                    }
                })
        };

        let mut services = test_services();
        let env = FrameEnv::default();
        let mut tree = Tree::new();
        tree.update(&Provide::new(dark, make_input()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(200.0, 32.0), env, &mut services);

        let dark_scene = render::render(&mut tree, env, &mut services).expect("render dark");
        assert!(!dark_scene.phases[0].objects.is_empty());
        let dark_text_tex = dark_scene.phases[0].objects[0].texture;

        // Toggle Provide<InputTheme> dark -> light: render-only Push invalidation repaints text.
        tree.update(&Provide::new(light, make_input()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("render light");
        assert_ne!(
            light_scene.phases[0].objects[0].texture, dark_text_tex,
            "color_resolver must invalidate text shaping/paint when Provide<T> toggles"
        );
    }
}
