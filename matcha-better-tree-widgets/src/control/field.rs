//! Generic form-field wrapper ([`Field`] and [`FieldStyle`]).
//!
//! `Field<V>` composes an optional top label (with an optional required `*` indicator),
//! any inner control `V`, and an optional bottom helper or error caption. Each slot carries
//! an explicit sibling reconciliation key so toggling labels, helper captions, or validation
//! errors never remounts the wrapped control or drops its focus or internal state. Clicking the
//! label delegates keyboard focus directly to the wrapped control via [`FocusPolicy::Delegate`].

use std::borrow::Cow;
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Mutex, OnceLock};

use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Dirty, Draw, FocusPolicy, HitPolicy, LayoutEffect, MeasureChildren, MouseRay,
    PollEffect, PollInfo, View, Widget,
};
use nalgebra::{Matrix4, Vector3};

use crate::metrics::{sanitize_limit, sanitize_measured, sanitize_non_negative, sanitize_range};
use crate::model::text::TextContent;
use crate::model::{
    Color, PaintSink, TextAlign, TextEngine, TextSpan, TextStyle, TextVisual, TextWrap, Visual,
};

use super::style::{ControlPalette, caption_text_style, label_text_style};

const FIELD_LABEL_KEY: u64 = 1;
const FIELD_CONTROL_KEY: u64 = 2;
const FIELD_CAPTION_KEY: u64 = 3;

/// Visual, spacing, and typography styling descriptor for [`Field`].
#[derive(Debug, Clone, PartialEq)]
pub struct FieldStyle {
    /// Vertical spacing in logical pixels between label, control, and caption (default `4.0`).
    pub gap: f32,
    /// Typography for the optional [`Field::field_label`] above the control.
    pub label_style: TextStyle,
    /// Foreground color applied to the required `" *"` marker appended to the label.
    pub required_color: Color,
    /// Typography for the optional [`Field::helper_text`] caption below the control.
    pub helper_style: TextStyle,
    /// Typography for the optional [`Field::error_text`] caption below the control.
    pub error_style: TextStyle,
}

impl FieldStyle {
    /// Derives a [`FieldStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            gap: 4.0,
            label_style: label_text_style(palette.text),
            required_color: palette.danger,
            helper_style: caption_text_style(palette.text_muted),
            error_style: caption_text_style(palette.danger),
        }
    }
}

impl Default for FieldStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

#[derive(Debug, Clone, PartialEq)]
enum FieldAppearance {
    Inherited,
    Explicit(Box<FieldStyle>),
}

impl FieldAppearance {
    #[must_use]
    fn layout_style(&self) -> Cow<'_, FieldStyle> {
        match self {
            Self::Inherited => Cow::Owned(FieldStyle::default()),
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }

    #[must_use]
    fn resolve(&self, ctx: &mut Context<'_>) -> Cow<'_, FieldStyle> {
        match self {
            Self::Inherited => {
                let palette = ctx
                    .inherited::<ControlPalette>()
                    .map_or_else(ControlPalette::default, |p| *p);
                Cow::Owned(FieldStyle::from_palette(&palette))
            }
            Self::Explicit(style) => Cow::Borrowed(style.as_ref()),
        }
    }
}

struct FieldTextSlots {
    label: Option<FieldTextSlot>,
    caption: Option<FieldTextSlot>,
}

/// Generic form-field wrapper pairing an optional label, a keyed control `V`, and an
/// optional helper or validation error caption.
pub struct Field<V: View> {
    control: FieldControlSlot<V>,
    field_label: Option<String>,
    required: bool,
    helper_text: Option<String>,
    error_text: Option<String>,
    appearance: FieldAppearance,
    key: Option<u64>,
    label: Option<String>,
    slots: OnceLock<FieldTextSlots>,
}

impl<V: View + Clone> Clone for Field<V> {
    fn clone(&self) -> Self {
        Self {
            control: self.control.clone(),
            field_label: self.field_label.clone(),
            required: self.required,
            helper_text: self.helper_text.clone(),
            error_text: self.error_text.clone(),
            appearance: self.appearance.clone(),
            key: self.key,
            label: self.label.clone(),
            slots: OnceLock::new(),
        }
    }
}

impl<V: View + fmt::Debug> fmt::Debug for Field<V> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Field")
            .field("control", &self.control.0)
            .field("field_label", &self.field_label)
            .field("required", &self.required)
            .field("helper_text", &self.helper_text)
            .field("error_text", &self.error_text)
            .field("appearance", &self.appearance)
            .field("key", &self.key)
            .field("label", &self.label)
            .finish()
    }
}

impl<V: View> Field<V> {
    /// Wraps `control` in an unlabeled [`Field`] with default styling.
    #[must_use]
    pub fn new(control: V) -> Self {
        Self {
            control: FieldControlSlot(control),
            field_label: None,
            required: false,
            helper_text: None,
            error_text: None,
            appearance: FieldAppearance::Inherited,
            key: None,
            label: None,
            slots: OnceLock::new(),
        }
    }

    /// Wraps `control` in a [`Field`] with `field_label` displayed above it.
    #[must_use]
    pub fn labeled(field_label: impl Into<String>, control: V) -> Self {
        Self::new(control).field_label(field_label)
    }

    /// Sets the label text displayed above the control.
    #[must_use]
    pub fn field_label(mut self, label: impl Into<String>) -> Self {
        let _ = self.slots.take();
        self.field_label = Some(label.into());
        self
    }

    /// Marks the field as required, appending `" *"` in [`FieldStyle::required_color`]
    /// whenever [`Self::field_label`] is present.
    #[must_use]
    pub fn required(mut self, required: bool) -> Self {
        let _ = self.slots.take();
        self.required = required;
        self
    }

    /// Sets helper caption text displayed below the control when no error text is set.
    #[must_use]
    pub fn helper_text(mut self, text: impl Into<String>) -> Self {
        let _ = self.slots.take();
        self.helper_text = Some(text.into());
        self
    }

    /// Sets validation error text displayed below the control (takes priority over
    /// [`Self::helper_text`]).
    #[must_use]
    pub fn error_text(mut self, text: impl Into<String>) -> Self {
        let _ = self.slots.take();
        self.error_text = Some(text.into());
        self
    }

    /// Replaces the [`FieldStyle`].
    #[must_use]
    pub fn style(mut self, style: FieldStyle) -> Self {
        let _ = self.slots.take();
        self.appearance = FieldAppearance::Explicit(Box::new(style));
        self
    }

    /// Applies a [`FieldStyle`] derived from `palette`.
    #[must_use]
    pub fn palette(self, palette: &ControlPalette) -> Self {
        self.style(FieldStyle::from_palette(palette))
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
    fn has_caption(&self) -> bool {
        self.error_text.is_some() || self.helper_text.is_some()
    }

    #[must_use]
    fn build_text_slots(&self) -> FieldTextSlots {
        let label = self.field_label.as_ref().map(|text| FieldTextSlot {
            kind: FieldTextKind::Label {
                text: text.clone(),
                required: self.required,
            },
            appearance: self.appearance.clone(),
            key: FIELD_LABEL_KEY,
        });

        let caption = if let Some(err) = &self.error_text {
            Some(FieldTextSlot {
                kind: FieldTextKind::Error(err.clone()),
                appearance: self.appearance.clone(),
                key: FIELD_CAPTION_KEY,
            })
        } else {
            self.helper_text.as_ref().map(|helper| FieldTextSlot {
                kind: FieldTextKind::Helper(helper.clone()),
                appearance: self.appearance.clone(),
                key: FIELD_CAPTION_KEY,
            })
        };

        FieldTextSlots { label, caption }
    }
}

impl<V: View> View for Field<V> {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        FieldWidget::<V> {
            has_label: self.field_label.is_some(),
            has_caption: self.has_caption(),
            gap: sanitize_non_negative(self.appearance.layout_style().gap),
            label_rect: None,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        let slots = self.slots.get_or_init(|| self.build_text_slots());
        if let Some(label) = &slots.label {
            children.child(label);
        }
        children.child(&self.control);
        if let Some(caption) = &slots.caption {
            children.child(caption);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct LabelRect {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
}

impl LabelRect {
    #[must_use]
    fn contains(self, [px, py]: [f32; 2]) -> bool {
        self.width > 0.0
            && self.height > 0.0
            && (self.x..=self.x + self.width).contains(&px)
            && (self.y..=self.y + self.height).contains(&py)
    }
}

struct FieldWidget<V: View> {
    has_label: bool,
    has_caption: bool,
    gap: f32,
    label_rect: Option<LabelRect>,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> FieldWidget<V> {
    #[must_use]
    fn slot_indices(&self) -> (Option<usize>, usize, Option<usize>) {
        let label_idx = self.has_label.then_some(0);
        let control_idx = usize::from(self.has_label);
        let caption_idx = self.has_caption.then_some(control_idx + 1);
        (label_idx, control_idx, caption_idx)
    }
}

impl<V: View> Widget for FieldWidget<V> {
    type V = Field<V>;

    fn update(&mut self, view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
        let has_label = view.field_label.is_some();
        let has_caption = view.has_caption();
        let gap = sanitize_non_negative(view.appearance.layout_style().gap);
        if !has_label {
            self.label_rect = None;
        }
        if self.has_label != has_label || self.has_caption != has_caption || self.gap != gap {
            self.has_label = has_label;
            self.has_caption = has_caption;
            self.gap = gap;
            Dirty::LAYOUT
        } else {
            Dirty::empty()
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn focus_policy(&self) -> FocusPolicy {
        FocusPolicy::Delegate
    }

    fn hit_test(&self, bounds: Bounds, ray: MouseRay, _ctx: &mut Context<'_>) -> bool {
        bounds.z >= 0.0
            && self
                .label_rect
                .is_some_and(|rect| ray.intersect_xy().is_some_and(|pos| rect.contains(pos)))
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let (label_idx, control_idx, caption_idx) = self.slot_indices();
        let [_, max_x] = sanitize_range(constraints.x);
        let [_, max_y] = sanitize_range(constraints.y);
        let loose_x = [0.0, sanitize_limit(max_x)];
        let text_constraints =
            Constraints::new(loose_x, [0.0, Constraints::UNBOUNDED], constraints.z);

        let mut label_m = Measured::default();
        let mut caption_m = Measured::default();
        let mut ctrl_m = Measured::default();

        // Pass 1: measure label and caption to compute remaining vertical budget for control.
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if Some(idx) == label_idx {
                label_m = child.measure(text_constraints, ctx);
            } else if Some(idx) == caption_idx {
                caption_m = child.measure(text_constraints, ctx);
            }
            idx += 1;
        });

        let extra_y = (if self.has_label {
            sanitize_non_negative(label_m.preferred.y) + self.gap
        } else {
            0.0
        }) + (if self.has_caption {
            sanitize_non_negative(caption_m.preferred.y) + self.gap
        } else {
            0.0
        });

        // Pass loose vertical minimum so controls report natural height and never inflate
        // to incoming finite vertical ceilings.
        let control_constraints = Constraints::new(
            constraints.x,
            [0.0, sub_limit(max_y, extra_y)],
            constraints.z,
        );

        // Pass 2: measure the wrapped control.
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if idx == control_idx {
                ctrl_m = child.measure(control_constraints, ctx);
            }
            idx += 1;
        });

        let gaps = (usize::from(self.has_label) + usize::from(self.has_caption)) as f32 * self.gap;

        let out_min_x = ctrl_m.min.x.max(label_m.min.x).max(caption_m.min.x);
        let out_pref_x = ctrl_m
            .preferred
            .x
            .max(label_m.preferred.x)
            .max(caption_m.preferred.x);
        let out_max_x = ctrl_m.max.x.max(label_m.max.x).max(caption_m.max.x);

        let out_min_y = label_m.min.y + ctrl_m.min.y + caption_m.min.y + gaps;
        let out_pref_y = label_m.preferred.y + ctrl_m.preferred.y + caption_m.preferred.y + gaps;
        let out_max_y = add_limits(
            add_limits(label_m.max.y, ctrl_m.max.y),
            add_limits(caption_m.max.y, gaps),
        );

        let out_min_z = label_m.min.z.max(ctrl_m.min.z).max(caption_m.min.z);
        let out_pref_z = label_m
            .preferred
            .z
            .max(ctrl_m.preferred.z)
            .max(caption_m.preferred.z);
        let out_max_z = label_m.max.z.max(ctrl_m.max.z).max(caption_m.max.z);

        sanitize_measured(
            Bounds::new(out_min_x, out_min_y, out_min_z),
            Bounds::new(out_pref_x, out_pref_y, out_pref_z),
            Bounds::new(out_max_x, out_max_y, out_max_z),
        )
    }

    fn layout(
        &mut self,
        bounds: Bounds,
        mut children: Children<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> LayoutEffect {
        let w = sanitize_non_negative(bounds.x);
        let h = sanitize_non_negative(bounds.y);
        let z = sanitize_non_negative(bounds.z);
        let (label_idx, control_idx, caption_idx) = self.slot_indices();

        let text_constraints = Constraints::new([w, w], [0.0, Constraints::UNBOUNDED], [0.0, z]);
        let mut label_h = 0.0_f32;
        let mut caption_h = 0.0_f32;

        // Pass 1: measure label and caption at the committed width.
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if Some(idx) == label_idx {
                label_h = sanitize_non_negative(child.measure(text_constraints, ctx).preferred.y);
            } else if Some(idx) == caption_idx {
                caption_h = sanitize_non_negative(child.measure(text_constraints, ctx).preferred.y);
            }
            idx += 1;
        });

        let label_block = if self.has_label {
            label_h + self.gap
        } else {
            0.0
        };
        let caption_block = if self.has_caption {
            caption_h + self.gap
        } else {
            0.0
        };
        let avail_ctrl_h = (h - label_block - caption_block).max(0.0);
        let control_constraints = Constraints::new([w, w], [0.0, avail_ctrl_h], [0.0, z]);

        // Pass 2: place children top-to-bottom, stretching control width to `w` while keeping
        // its natural height.
        self.label_rect = None;
        let mut y = 0.0_f32;
        let mut idx = 0usize;
        children.for_each(|_, mut child| {
            if Some(idx) == label_idx {
                self.label_rect = Some(LabelRect {
                    x: 0.0,
                    y,
                    width: w,
                    height: label_h,
                });
                child.layout(
                    Position {
                        bounds: Bounds::new(w, label_h, z),
                        affine: Matrix4::new_translation(&Vector3::new(0.0, y, 0.0)),
                    },
                    ctx,
                );
                y += label_h + self.gap;
            } else if idx == control_idx {
                let ctrl_m = child.measure(control_constraints, ctx);
                let natural_h = sanitize_non_negative(ctrl_m.preferred.y)
                    .max(sanitize_non_negative(ctrl_m.min.y));
                let ctrl_h = natural_h.min(avail_ctrl_h);
                child.layout(
                    Position {
                        bounds: Bounds::new(w, ctrl_h, z),
                        affine: Matrix4::new_translation(&Vector3::new(0.0, y, 0.0)),
                    },
                    ctx,
                );
                y += ctrl_h + self.gap;
            } else if Some(idx) == caption_idx {
                child.layout(
                    Position {
                        bounds: Bounds::new(w, caption_h, z),
                        affine: Matrix4::new_translation(&Vector3::new(0.0, y, 0.0)),
                    },
                    ctx,
                );
            }
            idx += 1;
        });

        LayoutEffect::Unchanged
    }

    fn render(&self, _bounds: Bounds, _ctx: &mut Context<'_>) -> Draw {
        Draw::default()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum FieldTextKind {
    Label { text: String, required: bool },
    Helper(String),
    Error(String),
}

impl FieldTextKind {
    #[must_use]
    fn build_visual(&self, style: &FieldStyle) -> TextVisual {
        match self {
            Self::Label {
                text,
                required: true,
            } => TextVisual::rich(vec![
                TextSpan::new(text.clone()),
                TextSpan::new(" *").color(style.required_color),
            ])
            .style(style.label_style.clone()),
            Self::Label {
                text,
                required: false,
            } => TextVisual::new(text.clone()).style(style.label_style.clone()),
            Self::Helper(text) => TextVisual::new(text.clone()).style(style.helper_style.clone()),
            Self::Error(text) => TextVisual::new(text.clone()).style(style.error_style.clone()),
        }
    }

    #[must_use]
    fn layout_content_and_style<'a>(&self, style: &'a FieldStyle) -> (TextContent, &'a TextStyle) {
        match self {
            Self::Label {
                text,
                required: true,
            } => (
                TextContent::Rich(vec![
                    TextSpan::new(text.clone()),
                    TextSpan::new(" *").color(style.required_color),
                ]),
                &style.label_style,
            ),
            Self::Label {
                text,
                required: false,
            } => (TextContent::Plain(text.clone()), &style.label_style),
            Self::Helper(text) => (TextContent::Plain(text.clone()), &style.helper_style),
            Self::Error(text) => (TextContent::Plain(text.clone()), &style.error_style),
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
struct FieldTextSlot {
    kind: FieldTextKind,
    appearance: FieldAppearance,
    key: u64,
}

impl View for FieldTextSlot {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        let initial_version = ctx
            .context()
            .resource::<TextEngine>()
            .map(|engine| engine.version());
        FieldTextSlotWidget {
            kind: self.kind.clone(),
            appearance: self.appearance.clone(),
            font_version: Mutex::new(initial_version),
        }
    }
}

struct FieldTextSlotWidget {
    kind: FieldTextKind,
    appearance: FieldAppearance,
    font_version: Mutex<Option<(u64, u64)>>,
}

impl FieldTextSlotWidget {
    fn check_font_generation(&self, ctx: &Context<'_>) -> bool {
        let Some(engine) = ctx.resource::<TextEngine>() else {
            return false;
        };
        let current = engine.version();
        let mut version = self
            .font_version
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if *version != Some(current) {
            let had_prev = version.is_some();
            *version = Some(current);
            had_prev
        } else {
            false
        }
    }
}

impl Widget for FieldTextSlotWidget {
    type V = FieldTextSlot;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        let font_changed = self.check_font_generation(ctx);
        let kind_changed = self.kind != view.kind;
        let appearance_changed = self.appearance != view.appearance;
        let layout_style_changed =
            self.appearance.layout_style() != view.appearance.layout_style();
        self.kind = view.kind.clone();
        self.appearance = view.appearance.clone();

        if font_changed || kind_changed || layout_style_changed {
            Dirty::LAYOUT | Dirty::RENDER
        } else if appearance_changed {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    fn poll(&mut self, info: PollInfo, ctx: &mut Context<'_>) -> PollEffect {
        let font_changed = self.check_font_generation(ctx);
        match info.phase.default_effect() {
            PollEffect::Keep { dirty, next_poll } => PollEffect::Keep {
                dirty: if font_changed {
                    dirty | Dirty::LAYOUT | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::Enter { dirty, next_poll } => PollEffect::Enter {
                dirty: if font_changed {
                    dirty | Dirty::LAYOUT | Dirty::RENDER
                } else {
                    dirty
                },
                next_poll,
            },
            PollEffect::FinishExit => PollEffect::FinishExit,
        }
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::PASSTHROUGH
    }

    fn measure(
        &self,
        constraints: Constraints,
        _children: MeasureChildren<'_, ()>,
        ctx: &mut Context<'_>,
    ) -> Measured {
        let style = self.appearance.layout_style();
        let (content, text_style) = self.kind.layout_content_and_style(&style);
        if content.is_empty() {
            return Measured::exact(Bounds::xy(0.0, 0.0));
        }
        let engine = ctx.get_or_init_resource(TextEngine::new);
        {
            let mut version = self
                .font_version
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if version.is_none() {
                *version = Some(engine.version());
            }
        }
        let mut shaped = engine.shape_content(&content, text_style, TextWrap::Wrap);
        let max_x = sanitize_limit(constraints.max_x());
        let hint_w = max_x.is_finite().then_some(max_x);
        shaped.break_lines(hint_w, TextAlign::Start, None);
        let [raw_w, raw_h] = shaped.size();
        let pref_w = sanitize_non_negative(raw_w);
        let pref_h = sanitize_non_negative(raw_h);
        let cw = shaped.content_widths();
        let min_x = sanitize_non_negative(cw.min).min(pref_w);
        let max_w = sanitize_non_negative(cw.max).max(pref_w);
        sanitize_measured(
            Bounds::xy(min_x, pref_h),
            Bounds::xy(pref_w, pref_h),
            Bounds::xy(max_w, pref_h),
        )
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
        let style = self.appearance.resolve(ctx);
        let visual = self.kind.build_visual(&style);
        let mut draw = Draw::default();
        visual.paint(bounds, ctx, &mut PaintSink::new(&mut draw));
        draw
    }
}

/// Transparent single-child wrapper assigning [`FIELD_CONTROL_KEY`] so any wrapped `V`
/// (even an unkeyed `Text` or a control with a colliding key) reconciles stably across
/// label/caption toggles.
#[derive(Debug, Clone)]
struct FieldControlSlot<V: View>(V);

impl<V: View> View for FieldControlSlot<V> {
    type ChildData = ();

    fn key(&self) -> Option<u64> {
        Some(FIELD_CONTROL_KEY)
    }

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        FieldControlSlotWidget::<V>(PhantomData)
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.0);
    }
}

struct FieldControlSlotWidget<V: View>(PhantomData<fn() -> V>);

impl<V: View> Widget for FieldControlSlotWidget<V> {
    type V = FieldControlSlot<V>;

    fn update(&mut self, _view: &Self::V, _ctx: &mut Context<'_>) -> Dirty {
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
        measured.unwrap_or_default()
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

fn sub_limit(limit: f32, sub: f32) -> f32 {
    let limit = sanitize_limit(limit);
    if limit.is_finite() {
        (limit - sub).max(0.0)
    } else {
        Constraints::UNBOUNDED
    }
}

fn add_limits(a: f32, b: f32) -> f32 {
    let a = sanitize_limit(a);
    let b = sanitize_limit(b);
    if a.is_finite() && b.is_finite() {
        a + b
    } else {
        Constraints::UNBOUNDED
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use std::sync::{Arc, Mutex};

    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_window::event::device_event::{
        Code, DeviceEvent, DeviceEventData, DeviceEventState, ElementState, Key, KeyInput,
        KeyboardState, Location, NamedKey,
    };

    use super::super::text_field::TextField;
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

    fn press_key(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        code: Code,
        logical_key: Key,
        text: Option<&str>,
        env: FrameEnv,
        services: &mut Services,
    ) {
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
        let _ = input::input(tree, &ev, env, services);
    }

    #[test]
    fn field_style_and_required_label_and_error_priority() {
        let light = ControlPalette::light();
        let style = FieldStyle::from_palette(&light);
        assert_eq!(style.gap, 4.0);
        assert_eq!(style.label_style, label_text_style(light.text));
        assert_eq!(style.required_color, light.danger);
        assert_eq!(style.helper_style, caption_text_style(light.text_muted));
        assert_eq!(style.error_style, caption_text_style(light.danger));

        // Required label builds rich multi-span Text with `" *"` in required_color.
        let required_field = Field::labeled("Email", TextField::new())
            .palette(&light)
            .required(true)
            .helper_text("We never spam")
            .error_text("Invalid address")
            .key(9)
            .label("email-field");
        assert_eq!(View::key(&required_field), Some(9));
        assert_eq!(View::label(&required_field), Some("email-field"));

        let slots = required_field.build_text_slots();
        let label_slot = slots.label.expect("label slot");
        assert_eq!(View::key(&label_slot), Some(FIELD_LABEL_KEY));
        assert_eq!(
            label_slot.kind.build_visual(&style),
            TextVisual::rich(vec![
                TextSpan::new("Email"),
                TextSpan::new(" *").color(light.danger),
            ])
            .style(style.label_style.clone())
        );
        // Error text takes priority over helper text.
        let caption_slot = slots.caption.expect("caption slot");
        assert_eq!(View::key(&caption_slot), Some(FIELD_CAPTION_KEY));
        assert_eq!(
            caption_slot.kind.build_visual(&style),
            TextVisual::new("Invalid address").style(style.error_style.clone())
        );

        // Required without field_label produces no label text.
        let unlabeled = Field::new(TextField::new()).required(true);
        assert!(unlabeled.build_text_slots().label.is_none());
    }

    #[test]
    fn toggling_error_text_and_label_preserves_text_field_focus_and_uncontrolled_buffer() {
        let initial = Field::labeled("Email", TextField::new().initial_value("abc"))
            .helper_text("We will never share your email.");

        let (mut tree, mut services, env) = setup_tree(&initial, Bounds::xy(260.0, 120.0));
        let mut device = DeviceEventState::default();

        // Tab focuses the inner TextInput.
        press_key(
            &mut device,
            &mut tree,
            Code::Tab,
            Key::Named(NamedKey::Tab),
            None,
            env,
            &mut services,
        );
        // Type 'd' into uncontrolled buffer -> "abcd".
        press_key(
            &mut device,
            &mut tree,
            Code::KeyD,
            Key::Character("d".into()),
            Some("d"),
            env,
            &mut services,
        );

        // Update with error_text added and invalid(true) on TextField; keyed slots keep focus & buffer!
        let observed = Arc::new(Mutex::new(Vec::<String>::new()));
        let observed_c = Arc::clone(&observed);
        let with_error = Field::labeled(
            "Email",
            TextField::new()
                .initial_value("SHOULD_NOT_OVERWRITE")
                .invalid(true)
                .on_change(move |s| observed_c.lock().expect("obs").push(s)),
        )
        .helper_text("We will never share your email.")
        .error_text("Invalid email address");

        tree.update(&with_error, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(260.0, 120.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        // Continue typing without re-focusing: proves focus and buffer ("abcd") survived!
        press_key(
            &mut device,
            &mut tree,
            Code::KeyE,
            Key::Character("e".into()),
            Some("e"),
            env,
            &mut services,
        );
        assert_eq!(*observed.lock().expect("obs"), vec![String::from("abcde")]);

        // Removing label completely also preserves focus & buffer thanks to FIELD_CONTROL_KEY.
        let observed2 = Arc::new(Mutex::new(Vec::<String>::new()));
        let observed2_c = Arc::clone(&observed2);
        let without_label = Field::new(
            TextField::new()
                .initial_value("ALSO_IGNORED")
                .on_change(move |s| observed2_c.lock().expect("obs2").push(s)),
        );
        tree.update(&without_label, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(260.0, 120.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        press_key(
            &mut device,
            &mut tree,
            Code::KeyF,
            Key::Character("f".into()),
            Some("f"),
            env,
            &mut services,
        );
        assert_eq!(*observed2.lock().expect("obs2"), vec![String::from("abcdef")]);
    }

    #[test]
    fn builder_mutation_invalidates_slot_cache_and_layout_keeps_natural_height() {
        let base = Field::labeled("Name", TextField::new().value("Ada")).required(false);
        let (mut tree, mut services, env) = setup_tree(&base, Bounds::xy(300.0, 400.0));
        let initial_scene = render::render(&mut tree, env, &mut services).expect("initial render");
        let initial_count = initial_scene.phases[0].objects.len();

        // Mutate already-mounted Field via builders: must invalidate `OnceLock` cache.
        let mutated = base.required(true).error_text("Required");
        tree.update(&mutated, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(300.0, 400.0), env, &mut services);
        let error_scene = render::render(&mut tree, env, &mut services).expect("error render");
        assert!(
            error_scene.phases[0].objects.len() > initial_count,
            "error caption should render after builder mutation"
        );

        // Verify natural height is NOT inflated to finite container height (400px):
        // check rendered caption y-offset stays near top (< 150px), not pushed to 380px.
        let max_y = error_scene.phases[0]
            .objects
            .iter()
            .map(|obj| obj.transform[(1, 3)])
            .fold(0.0_f32, f32::max);
        assert!(
            max_y < 150.0,
            "Field must keep natural control height instead of stretching to 400px (got max_y={max_y})"
        );
    }

    #[test]
    fn field_wraps_text_control_without_sibling_key_collision() {
        use crate::model::Text;
        let field = Field::labeled("Summary", Text::new("Read-only value").key(1))
            .helper_text("Cannot be edited");
        let (mut tree, mut services, env) = setup_tree(&field, Bounds::xy(240.0, 100.0));
        let scene = render::render(&mut tree, env, &mut services).expect("render text control");
        assert!(scene.phases[0].objects.len() >= 3);
    }

    fn click_at(
        device: &mut DeviceEventState,
        tree: &mut Tree,
        pos: [f32; 2],
        env: FrameEnv,
        services: &mut Services,
    ) {
        use matcha_window::event::device_event::MouseInput;
        use matcha_window::event::device_event::mouse_input::PhysicalMouseButton;

        let mv = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: pos }),
            }))
            .expect("move");
        let _ = input::input(tree, &mv, env, services);

        let down = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Pressed(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("down");
        let _ = input::input(tree, &down, env, services);

        let up = device
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ButtonInput {
                    state: ElementState::Released(0),
                    button: PhysicalMouseButton::Left,
                }),
            }))
            .expect("up");
        let _ = input::input(tree, &up, env, services);
    }

    #[test]
    fn clicking_label_focuses_control_without_blur_flicker_and_preserves_child_hits() {
        use crate::function::{FocusChange, KeyArea, TextState};
        use matcha_better_tree::widget::Presence;

        let state = TextState::new();
        let events = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let events_c = Arc::clone(&events);

        let view = KeyArea::new(Field::labeled(
            "Email",
            TextField::with_state(state.clone()),
        ))
        .hit_policy(HitPolicy::PASSTHROUGH)
        .focus_policy(FocusPolicy::None)
        .on_focus_change(move |fc| events_c.lock().expect("events").push(fc));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(260.0, 160.0));
        let mut device = DeviceEventState::default();

        // Clicking the top label rect focuses the inner TextInput.
        click_at(&mut device, &mut tree, [12.0, 6.0], env, &mut services);
        assert_eq!(events.lock().expect("events").len(), 1);
        assert_eq!(events.lock().expect("events")[0].presence, Presence::Descendant);
        press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("a".into()),
            Some("a"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "a");

        // Clicking the label again while already focused produces ZERO FocusChanged(None) flicker.
        events.lock().expect("events").clear();
        click_at(&mut device, &mut tree, [24.0, 6.0], env, &mut services);
        assert!(
            events.lock().expect("events").is_empty(),
            "clicking label while already focused must produce zero blur flicker (got {:?})",
            *events.lock().expect("events")
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyB,
            Key::Character("b".into()),
            Some("b"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "ab");

        // Blur via empty space below control, then verify clicking the wrapped TextField directly
        // still works normally (HitPolicy::OPAQUE does not clip children).
        click_at(&mut device, &mut tree, [12.0, 145.0], env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::KeyX,
            Key::Character("x".into()),
            Some("x"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "ab");

        // Fresh DeviceEventState avoids synthetic sub-millisecond multi-click word selection.
        let mut click_device = DeviceEventState::default();
        click_at(&mut click_device, &mut tree, [40.0, 36.0], env, &mut services);
        press_key(
            &mut click_device,
            &mut tree,
            Code::KeyC,
            Key::Character("c".into()),
            Some("c"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "abc");
    }

    #[test]
    fn clicking_caption_or_empty_space_does_not_hit_field_or_steal_focus() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        use crate::function::{ClickArea, TextState};
        use crate::layout::{Empty, LayoutExt, Stack};

        let state = TextState::new();
        let bg_clicks = Arc::new(AtomicUsize::new(0));
        let build_scene = |error: Option<&str>| {
            let bg_c = Arc::clone(&bg_clicks);
            let mut field = Field::labeled("Email", TextField::with_state(state.clone()))
                .helper_text("We never spam");
            if let Some(err) = error {
                field = field.error_text(err);
            }
            Stack::new()
                .child(
                    ClickArea::new(Empty::new().sized_px(260.0, 160.0)).on_click(move |_| {
                        bg_c.fetch_add(1, Ordering::SeqCst);
                    }),
                )
                .child(field)
        };

        let view_helper = build_scene(None);
        let (mut tree, mut services, env) = setup_tree(&view_helper, Bounds::xy(260.0, 160.0));
        let scene = render::render(&mut tree, env, &mut services).expect("render helper");
        let caption_y = scene.phases[0]
            .objects
            .iter()
            .map(|obj| obj.transform[(1, 3)])
            .fold(0.0_f32, f32::max);
        assert!(caption_y > 20.0, "expected caption below control, got {caption_y}");

        let mut device = DeviceEventState::default();

        // 1. Clicking helper caption passes through Field to background ClickArea and does not focus TextField.
        click_at(
            &mut device,
            &mut tree,
            [12.0, caption_y + 4.0],
            env,
            &mut services,
        );
        assert_eq!(
            bg_clicks.load(Ordering::SeqCst),
            1,
            "helper caption click must pass through Field without hitting Field"
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyX,
            Key::Character("x".into()),
            Some("x"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "");

        // 2. Clicking error caption also passes through Field and does not focus TextField.
        let view_error = build_scene(Some("Invalid email"));
        tree.update(&view_error, env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        layout::layout(&mut tree, Bounds::xy(260.0, 160.0), env, &mut services);
        let _ = input::sync_input_state(&mut tree, env, &mut services);

        click_at(
            &mut device,
            &mut tree,
            [12.0, caption_y + 4.0],
            env,
            &mut services,
        );
        assert_eq!(
            bg_clicks.load(Ordering::SeqCst),
            2,
            "error caption click must pass through Field without hitting Field"
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyY,
            Key::Character("y".into()),
            Some("y"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "");

        // 3. Clicking empty space below caption passes through Field and does not focus TextField.
        click_at(&mut device, &mut tree, [12.0, 145.0], env, &mut services);
        assert_eq!(
            bg_clicks.load(Ordering::SeqCst),
            3,
            "empty space click must pass through Field without hitting Field"
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyZ,
            Key::Character("z".into()),
            Some("z"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "");

        // 4. Clicking the label DOES hit Field (not background) and focuses TextField.
        click_at(&mut device, &mut tree, [12.0, 6.0], env, &mut services);
        assert_eq!(
            bg_clicks.load(Ordering::SeqCst),
            3,
            "label click must be absorbed by Field and not pass to background"
        );
        press_key(
            &mut device,
            &mut tree,
            Code::KeyK,
            Key::Character("k".into()),
            Some("k"),
            env,
            &mut services,
        );
        assert_eq!(state.text(), "k");

        // 5. Unlabeled Field never hits itself even in the top-left gap/empty area.
        let unlabeled_clicks = Arc::new(AtomicUsize::new(0));
        let unlabeled_c = Arc::clone(&unlabeled_clicks);
        let unlabeled = Stack::new()
            .child(
                ClickArea::new(Empty::new().sized_px(260.0, 160.0)).on_click(move |_| {
                    unlabeled_c.fetch_add(1, Ordering::SeqCst);
                }),
            )
            .child(Field::new(TextField::new()).helper_text("No label here"));
        let (mut tree_u, mut services_u, env_u) = setup_tree(&unlabeled, Bounds::xy(260.0, 160.0));
        click_at(&mut device, &mut tree_u, [12.0, 145.0], env_u, &mut services_u);
        assert_eq!(unlabeled_clicks.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn clicking_label_when_wrapped_control_is_disabled_does_not_focus() {
        use crate::function::{FocusChange, KeyArea, TextState};

        let state = TextState::with_text("locked");
        let events = Arc::new(Mutex::new(Vec::<FocusChange>::new()));
        let events_c = Arc::clone(&events);

        let view = KeyArea::new(Field::labeled(
            "Email",
            TextField::with_state(state.clone()).disabled(true),
        ))
        .hit_policy(HitPolicy::PASSTHROUGH)
        .focus_policy(FocusPolicy::None)
        .on_focus_change(move |fc| events_c.lock().expect("events").push(fc));

        let (mut tree, mut services, env) = setup_tree(&view, Bounds::xy(260.0, 120.0));
        let mut device = DeviceEventState::default();

        click_at(&mut device, &mut tree, [12.0, 6.0], env, &mut services);
        press_key(
            &mut device,
            &mut tree,
            Code::KeyA,
            Key::Character("a".into()),
            Some("a"),
            env,
            &mut services,
        );
        assert!(
            events.lock().expect("events").is_empty(),
            "clicking label of disabled control must not focus it"
        );
        assert_eq!(state.text(), "locked");
    }

    #[test]
    fn field_inherits_provided_control_palette_and_respects_explicit_override() {
        use matcha_better_tree::provide::Provide;

        let dark = ControlPalette::dark();
        let light = ControlPalette::light();

        let make_inherited = || {
            Field::labeled("Email", TextField::new().value("ada@example.com"))
                .required(true)
                .helper_text("We never spam")
        };
        let (mut tree, mut services, env) =
            setup_tree(&Provide::new(dark, make_inherited()), Bounds::xy(280.0, 120.0));
        let dark_scene = render::render(&mut tree, env, &mut services).expect("render dark");
        let dark_textures: Vec<_> = dark_scene.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        // Label + TextField (fill, border, text) + helper caption => at least 5 objects.
        assert!(dark_textures.len() >= 5);

        // Toggle Dark -> Light: label, TextField, and helper caption all repaint!
        tree.update(&Provide::new(light, make_inherited()), env, &mut services);
        let _ = poll::poll(&mut tree, env, &mut services);
        let light_scene = render::render(&mut tree, env, &mut services).expect("render light");
        let light_textures: Vec<_> = light_scene.phases[0]
            .objects
            .iter()
            .map(|o| o.texture)
            .collect();
        assert_eq!(light_textures.len(), dark_textures.len());
        assert_ne!(light_textures[0], dark_textures[0], "field label must update");
        assert_ne!(
            light_textures.last(),
            dark_textures.last(),
            "field helper caption must update"
        );

        // Explicit `.palette(&dark)` on Field + TextField overrides ancestor `Provide(light)`.
        let make_explicit = || {
            Field::labeled("Email", TextField::new().value("ada@example.com").palette(&dark))
                .required(true)
                .helper_text("We never spam")
                .palette(&dark)
        };
        let (mut ov_tree, mut ov_services, ov_env) =
            setup_tree(&Provide::new(light, make_explicit()), Bounds::xy(280.0, 120.0));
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
            "explicit .palette() on Field must override ancestor Provide<ControlPalette>"
        );
    }
}
