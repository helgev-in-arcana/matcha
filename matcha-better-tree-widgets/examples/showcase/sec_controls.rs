//! Section 5 of the showcase: interactive gallery of standard controls in
//! `matcha_better_tree_widgets::control` with live Dark / Light [`ControlPalette`] theming.

use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::time::Duration;

use matcha_better_tree::app::model::ModelContext;
use matcha_better_tree::component::{Component, EventSender};
use matcha_better_tree::context::{BuildContext, Context};
use matcha_better_tree::metrics::{Bounds, Constraints, Measured, Position};
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{
    Children, Dirty, Draw, HitPolicy, LayoutEffect, MeasureChildren, View, Widget,
};
use matcha_better_tree_widgets::prelude::*;
use nalgebra::Matrix4;

use crate::theme;

const SHARED_FIELD_INITIAL: &str = "Shared TextState buffer (SSoT)";
const SHARED_FIELD_PRESET: &str = "Matcha Controls Preset — 2026";
const MULTILINE_INITIAL: &str = concat!(
    "Standard multiline TextField wrapping TextInput.\n",
    "Supports soft wrapping, selection, clipboard, and IME.\n",
    "Hover or focus to see reactive border states.",
);

const PERMISSION_LABELS: [&str; 3] = [
    "Auto-save workspace",
    "Hardware acceleration",
    "Crash diagnostics",
];

const INITIAL_BADGE_TAGS: [(&str, BadgeVariant); 5] = [
    ("rust-2024", BadgeVariant::Accent),
    ("zero-unwrap", BadgeVariant::Success),
    ("layout-safe", BadgeVariant::Info),
    ("experimental", BadgeVariant::Warning),
    ("breaking", BadgeVariant::Danger),
];

const EXPORT_PRESETS: [(&str, bool); 7] = [
    ("PNG (Lossless)", false),
    ("WebP (Balanced)", false),
    ("AVIF (High Compression)", false),
    ("SVG (Vector)", false),
    ("PDF (Print CMYK)", false),
    ("EXR (HDR · Enterprise only)", true),
    ("RAW (Uncompressed)", false),
];

const DEPLOY_TARGETS: [(&str, bool); 4] = [
    ("Staging (us-east)", false),
    ("Canary (10% traffic)", false),
    ("Production (global)", false),
    ("Air-gapped (maintenance)", true),
];

const TABLE_ROWS_DATA: [(u64, &str, &str, &str, u32); 5] = [
    (1, "Grid", "Layout", "Stable", 140),
    (2, "RangeSlider", "Input", "Stable", 95),
    (3, "SplitPane", "Container", "Stable", 112),
    (4, "Table", "Data", "Beta", 268),
    (5, "TreeView", "Data", "Beta", 184),
];

fn map2<A, B, M: Send + 'static>(
    events: &EventSender<M>,
    f: impl Fn(A, B) -> M + Send + Sync + 'static,
) -> impl Fn(A, B) + Send + Sync + 'static {
    let tx = events.clone();
    move |a, b| {
        let _ = tx.try_emit(f(a, b));
    }
}

/// Showcase-local headless wrapper that calls [`Context::request_focus_for`] whenever `seq`
/// advances, letting a regular `Button` jump focus into a [`FocusTarget`] without stealing
/// focus on initial mount.
struct FocusJumpTrigger<V: View> {
    target: FocusHandle,
    seq: u64,
    child: V,
}

impl<V: View> FocusJumpTrigger<V> {
    #[must_use]
    fn new(target: FocusHandle, seq: u64, child: V) -> Self {
        Self { target, seq, child }
    }
}

impl<V: View> View for FocusJumpTrigger<V> {
    type ChildData = ();

    fn build(&self, _ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        FocusJumpTriggerWidget::<V> {
            last_seq: self.seq,
            _marker: PhantomData,
        }
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        children.child(&self.child);
    }
}

struct FocusJumpTriggerWidget<V: View> {
    last_seq: u64,
    _marker: PhantomData<fn() -> V>,
}

impl<V: View> Widget for FocusJumpTriggerWidget<V> {
    type V = FocusJumpTrigger<V>;

    fn update(&mut self, view: &Self::V, ctx: &mut Context<'_>) -> Dirty {
        if view.seq != self.last_seq {
            self.last_seq = view.seq;
            ctx.request_focus_for(view.target);
        }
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
        let mut active_m = None;
        children.for_each(|_, mut child| {
            let m = child.measure(constraints, ctx);
            if active_m.is_none() {
                active_m = Some(m);
            }
        });
        active_m.unwrap_or_default()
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

#[derive(Debug, Clone)]
pub enum ControlsMsg {
    // Palette theme toggle
    SetLightTheme(bool),

    // Buttons & ToggleButton
    ButtonClicked(&'static str),
    ResetClicks,
    ToggleBold(bool),
    ToggleItalic(bool),
    ToggleUnderline(bool),
    TogglePinned(bool),

    // Checkboxes & switches
    ToggleAllPermissions(bool),
    TogglePermission(usize, bool),
    ToggleNotifications(bool),
    ToggleCompact(bool),

    // Sliders
    ContinuousChanged(f32),
    ContinuousCommitted(f32),
    SteppedChanged(f32),
    SteppedCommitted(f32),
    ResponsiveChanged(f32),
    ResponsiveCommitted(f32),

    // Scrollbars & ScrollArea
    ScrollChanged,
    JumpHorizontalStart,
    JumpHorizontalEnd,

    // Field & TextFields
    ValidatedChanged(String),
    ValidatedSubmitted(String),
    FocusProjectNameField,
    SharedChanged,
    SharedFillPreset,
    SharedReset,
    MultilineChanged(String),

    // Selection (RadioGroup, SegmentedControl, ListBox)
    RadioProfileChanged(usize),
    RadioDensityChanged(usize),
    SegmentChanged(usize),
    ListSingleSelected(usize),
    ListMultiChanged(Vec<usize>),

    // RangeSlider, NumberInput, SplitPane
    RangeChanged(f32, f32),
    RangeCommitted(f32, f32),
    NumberScaleChanged(f64),
    NumberBatchChanged(f64),
    SplitRatioChanged(f32),
    SplitRatioReset,

    // Tabs, Collapsible, Accordion
    TabChanged(usize),
    CollapsibleToggled(bool),
    AccordionSingleChanged(Option<usize>),
    AccordionMultiChanged(Vec<usize>),

    // Feedback & Status (Meter, Spinner, Badge, Alert)
    MeterAdjust(f32),
    SpinnerRunningChanged(bool),
    RemoveBadgeTag(&'static str),
    RestoreBadgeTags,
    DismissAlert(usize),
    RestoreAlerts,

    // Data Display (Table, TreeView)
    TableRowSelected(usize),
    TableSorted(usize, SortDirection),
    TableColumnResized(usize, f32),
    TreeToggled(u64, bool),
    TreeSelected(u64),
    TreeGuidesChanged(bool),
    TreeExpandAll,
    TreeCollapseAll,

    // Overlays & Floating Controls (Tooltip, Popover, Select, Dialog)
    SetPopoverOpen(bool),
    PopoverAutoCloseChanged(bool),
    PopoverPinToolbarChanged(bool),
    ExportPresetChanged(usize),
    SetDialogOpen(bool),
    DialogTargetEnvChanged(usize),
    ConfirmDialog,
}

/// Section 5 showcase component demonstrating all standard controls and live
/// Dark / Light [`ControlPalette`] switching.
pub struct ControlsSection {
    light_theme: bool,

    // Button & ToggleButton demo
    click_count: usize,
    last_button: &'static str,
    toggle_bold: bool,
    toggle_italic: bool,
    toggle_underline: bool,
    toggle_pinned: bool,

    // Checkbox & Switch demo
    permissions: [bool; 3],
    notifications: bool,
    compact_density: bool,

    // Slider demo
    continuous_value: f32,
    stepped_value: f32,
    responsive_value: f32,
    commit_count: usize,
    last_commit_label: String,

    // Scrollbar & ScrollArea demo (SSoT via ScrollState)
    v_scroll: ScrollState,
    h_scroll: ScrollState,

    // TextField & Field demo
    validated_name: String,
    validated_submit_count: usize,
    project_name_focus: FocusHandle,
    project_name_focus_seq: u64,
    shared_text: TextState,
    multiline_value: String,

    // Selection demo
    radio_profile: Option<usize>,
    radio_density: Option<usize>,
    segment_index: usize,
    list_single: Option<usize>,
    list_multi: Vec<usize>,

    // Range, Numeric & Split demo
    range_low: f32,
    range_high: f32,
    range_commit_count: usize,
    num_scale: f64,
    num_batch: f64,
    split_ratio: f32,

    // Navigation & Disclosure demo
    active_tab: usize,
    collapsible_open: bool,
    acc_single: Option<usize>,
    acc_multi: Vec<usize>,

    // Feedback & Status demo
    meter_value: f32,
    spinner_running: bool,
    badge_tags: Vec<(&'static str, BadgeVariant)>,
    alerts_visible: [bool; 4],

    // Data Display demo
    table_selected: Option<usize>,
    table_sort: Option<(usize, SortDirection)>,
    table_col_widths: [f32; 4],
    tree_expanded: BTreeSet<u64>,
    tree_selected: Option<u64>,
    tree_show_guides: bool,

    // Overlays & Floating Controls demo
    popover_open: bool,
    popover_auto_close: bool,
    popover_pin_toolbar: bool,
    export_preset: Option<usize>,
    dialog_open: bool,
    dialog_target_env: Option<usize>,
    dialog_confirm_count: usize,
    dialog_last_summary: String,
}

impl Default for ControlsSection {
    fn default() -> Self {
        Self {
            light_theme: false,

            click_count: 0,
            last_button: "(none)",
            toggle_bold: true,
            toggle_italic: false,
            toggle_underline: false,
            toggle_pinned: false,

            permissions: [true, false, true],
            notifications: true,
            compact_density: false,

            continuous_value: 62.5,
            stepped_value: 40.0,
            responsive_value: 75.0,
            commit_count: 0,
            last_commit_label: String::from("(drag or use arrows to commit)"),

            v_scroll: ScrollState::new(),
            h_scroll: ScrollState::new(),

            validated_name: String::from("Matcha"),
            validated_submit_count: 0,
            project_name_focus: FocusHandle::new(),
            project_name_focus_seq: 0,
            shared_text: TextState::with_text(SHARED_FIELD_INITIAL),
            multiline_value: String::from(MULTILINE_INITIAL),

            radio_profile: Some(1),
            radio_density: Some(0),
            segment_index: 1,
            list_single: Some(0),
            list_multi: vec![0, 2],

            range_low: 20.0,
            range_high: 75.0,
            range_commit_count: 0,
            num_scale: 1.25,
            num_batch: 32.0,
            split_ratio: 0.42,

            active_tab: 0,
            collapsible_open: true,
            acc_single: Some(0),
            acc_multi: vec![0, 2],

            meter_value: 68.0,
            spinner_running: true,
            badge_tags: INITIAL_BADGE_TAGS.to_vec(),
            alerts_visible: [true; 4],

            table_selected: Some(0),
            table_sort: Some((0, SortDirection::Ascending)),
            table_col_widths: [170.0, 120.0, 110.0, 130.0],
            tree_expanded: BTreeSet::from([1, 2, 3]),
            tree_selected: Some(31),
            tree_show_guides: true,

            popover_open: false,
            popover_auto_close: true,
            popover_pin_toolbar: false,
            export_preset: Some(1),
            dialog_open: false,
            dialog_target_env: Some(0),
            dialog_confirm_count: 0,
            dialog_last_summary: String::from("(not confirmed yet)"),
        }
    }
}

impl ControlsSection {
    fn active_palette(&self) -> ControlPalette {
        if self.light_theme {
            ControlPalette::light()
        } else {
            ControlPalette::dark()
        }
    }

    fn select_all_state(&self) -> CheckState {
        let checked_count = self.permissions.iter().filter(|&&on| on).count();
        if checked_count == 0 {
            CheckState::Unchecked
        } else if checked_count == self.permissions.len() {
            CheckState::Checked
        } else {
            CheckState::Indeterminate
        }
    }

    fn inner_card_style(palette: &ControlPalette) -> CardStyle {
        CardStyle {
            background: palette.surface,
            padding: EdgeInsets::all(14.0),
            ..CardStyle::from_palette(palette)
        }
    }

    fn palette_title(text: impl Into<String>, palette: &ControlPalette) -> Text {
        Text::new(text).style(
            theme::title_style()
                .font_size(14.0)
                .color(palette.text),
        )
    }

    fn palette_body(text: impl Into<String>, palette: &ControlPalette) -> Text {
        Text::new(text).style(theme::body_style().color(palette.text))
    }

    fn palette_caption(text: impl Into<String>, palette: &ControlPalette) -> Text {
        Text::new(text).style(theme::caption_style().color(palette.text_muted))
    }

    fn palette_mono(text: impl Into<String>, palette: &ControlPalette) -> Text {
        Text::new(text).style(theme::mono_style().font_size(12.0).color(palette.text_muted))
    }

    fn build_palette_toolbar(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        let mode_label = if self.light_theme {
            "Active Palette: ControlPalette::light()"
        } else {
            "Active Palette: ControlPalette::dark()"
        };

        let left = row()
            .gap(12.0)
            .cross_align(CrossAlign::Center)
            .child(
                Switch::new(self.light_theme)
                    .text("Light Palette")
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::SetLightTheme))
                    .label("controls_palette_switch"),
            )
            .child(Self::palette_mono(mode_label, palette));

        let right = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(
                Button::new("Dark")
                    .variant(if self.light_theme {
                        ButtonVariant::Ghost
                    } else {
                        ButtonVariant::Primary
                    })
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::SetLightTheme(false))),
            )
            .child(
                Button::new("Light")
                    .variant(if self.light_theme {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    })
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::SetLightTheme(true))),
            );

        row()
            .gap(12.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(left)
            .child(right)
    }

    fn build_buttons_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        let custom_child = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(
                Graphic::new(ShapeStyle::rounded(999.0).fill(palette.accent))
                    .sized_px(8.0, 8.0),
            )
            .child(
                Text::new("Custom Child")
                    .style(
                        theme::body_style()
                            .font_weight(FontWeight::SEMI_BOLD)
                            .color(palette.text),
                    )
                    .wrap(TextWrap::NoWrap),
            );

        let variant_row = Wrap::horizontal()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(
                Button::new("Primary")
                    .variant(ButtonVariant::Primary)
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::ButtonClicked("Primary"))),
            )
            .child(
                Button::new("Secondary")
                    .variant(ButtonVariant::Secondary)
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::ButtonClicked("Secondary"))),
            )
            .child(
                Button::new("Ghost")
                    .variant(ButtonVariant::Ghost)
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::ButtonClicked("Ghost"))),
            )
            .child(
                Button::new("Danger")
                    .variant(ButtonVariant::Danger)
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::ButtonClicked("Danger"))),
            )
            .child(
                Button::new("Link Variant")
                    .variant(ButtonVariant::Link)
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::ButtonClicked("Link"))),
            )
            .child(
                Button::with_child(custom_child)
                    .variant(ButtonVariant::Secondary)
                    .palette(palette)
                    .on_click(events.emit(ControlsMsg::ButtonClicked("Custom Child"))),
            )
            .child(
                Button::new("Disabled")
                    .variant(ButtonVariant::Primary)
                    .palette(palette)
                    .disabled(true),
            );

        let pin_child = row()
            .gap(6.0)
            .cross_align(CrossAlign::Center)
            .child(
                Graphic::new(ShapeStyle::circle().fill(if self.toggle_pinned {
                    palette.text_on_accent
                } else {
                    palette.accent
                }))
                .sized_px(8.0, 8.0),
            )
            .child(
                Text::new(if self.toggle_pinned { "Pinned" } else { "Pin Panel" })
                    .style(
                        theme::body_style()
                            .font_weight(FontWeight::MEDIUM)
                            .color(if self.toggle_pinned {
                                palette.text_on_accent
                            } else {
                                palette.text
                            }),
                    )
                    .wrap(TextWrap::NoWrap),
            );

        let toggle_row = row()
            .gap(8.0)
            .cross_align(CrossAlign::Center)
            .child(Self::palette_caption("ToggleButton:", palette))
            .child(
                ToggleButton::new("Bold", self.toggle_bold)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ToggleBold)),
            )
            .child(
                ToggleButton::new("Italic", self.toggle_italic)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ToggleItalic)),
            )
            .child(
                ToggleButton::new("Underline", self.toggle_underline)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ToggleUnderline)),
            )
            .child(
                ToggleButton::with_child(pin_child, self.toggle_pinned)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::TogglePinned)),
            )
            .child(
                ToggleButton::new("Locked", true)
                    .palette(palette)
                    .disabled(true),
            );

        let mut active_toggles = Vec::new();
        if self.toggle_bold {
            active_toggles.push("Bold");
        }
        if self.toggle_italic {
            active_toggles.push("Italic");
        }
        if self.toggle_underline {
            active_toggles.push("Underline");
        }
        if self.toggle_pinned {
            active_toggles.push("Pinned");
        }
        let toggles_summary = if active_toggles.is_empty() {
            String::from("none")
        } else {
            active_toggles.join(", ")
        };

        let readout_row = row()
            .gap(12.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(Self::palette_mono(
                format!(
                    "Clicks: {} · Last: {} · Toggles: [{}]",
                    self.click_count, self.last_button, toggles_summary
                ),
                palette,
            ))
            .child(
                Button::new("Reset Counter")
                    .variant(ButtonVariant::Ghost)
                    .palette(palette)
                    .disabled(self.click_count == 0)
                    .on_click(events.emit(ControlsMsg::ResetClicks)),
            );

        Card::new(
            column()
                .gap(10.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "1. Actions: Button Variants (incl. Link) & ToggleButton",
                    palette,
                ))
                .child(variant_row)
                .child(toggle_row)
                .child(Separator::horizontal().palette(palette))
                .child(readout_row),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_toggles_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        let select_all = self.select_all_state();
        let state_label = match select_all {
            CheckState::Unchecked => "Unchecked",
            CheckState::Checked => "Checked",
            CheckState::Indeterminate => "Indeterminate",
        };

        let mut checkbox_col = column()
            .gap(8.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_title("2. Checkbox (Tri-state)", palette))
            .child(
                Checkbox::tristate(select_all)
                    .text(format!("Select All ({state_label})"))
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ToggleAllPermissions)),
            );

        let mut child_boxes = column().gap(6.0).cross_align(CrossAlign::Start);
        for (idx, label) in PERMISSION_LABELS.iter().enumerate() {
            child_boxes = child_boxes.child(
                Checkbox::new(self.permissions[idx])
                    .text(*label)
                    .palette(palette)
                    .on_change(
                        events.map(move |checked| ControlsMsg::TogglePermission(idx, checked)),
                    ),
            );
        }

        checkbox_col = checkbox_col
            .child(child_boxes.padding(EdgeInsets::only(0.0, 0.0, 0.0, 20.0)))
            .child(
                row()
                    .gap(14.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Checkbox::new(true)
                            .text("Disabled On")
                            .palette(palette)
                            .disabled(true),
                    )
                    .child(
                        Checkbox::new(false)
                            .text("Disabled Off")
                            .palette(palette)
                            .disabled(true),
                    ),
            );

        let switch_col = column()
            .gap(10.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_title("3. Switch Toggles", palette))
            .child(
                Switch::new(self.notifications)
                    .text(if self.notifications {
                        "Notifications: Enabled"
                    } else {
                        "Notifications: Muted"
                    })
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ToggleNotifications)),
            )
            .child(
                Switch::new(self.compact_density)
                    .text(if self.compact_density {
                        "Compact Density: On"
                    } else {
                        "Compact Density: Off"
                    })
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ToggleCompact)),
            )
            .child(
                row()
                    .gap(14.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Switch::new(true)
                            .text("Locked On")
                            .palette(palette)
                            .disabled(true),
                    )
                    .child(
                        Switch::new(false)
                            .text("Locked Off")
                            .palette(palette)
                            .disabled(true),
                    ),
            )
            .child(Self::palette_caption(
                "Separated by a vertical Separator stretching across row height.",
                palette,
            ));

        Card::new(
            row()
                .gap(16.0)
                .cross_align(CrossAlign::Stretch)
                .expand(checkbox_col, 1.0)
                .child(Separator::vertical().palette(palette).margin(2.0))
                .expand(switch_col, 1.0),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_sliders_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        let continuous_block = column()
            .gap(4.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_body(
                format!("Continuous (0..=100): {:.1}", self.continuous_value),
                palette,
            ))
            .child(
                Slider::new(self.continuous_value, 0.0..=100.0)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ContinuousChanged))
                    .on_commit(events.map(ControlsMsg::ContinuousCommitted))
                    .label("controls_slider_continuous"),
            );

        let stepped_block = column()
            .gap(4.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_body(
                format!("Stepped (.step(10.0)): {:.0}", self.stepped_value),
                palette,
            ))
            .child(
                Slider::new(self.stepped_value, 0.0..=100.0)
                    .step(10.0)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::SteppedChanged))
                    .on_commit(events.map(ControlsMsg::SteppedCommitted))
                    .label("controls_slider_stepped"),
            );

        let disabled_block = column()
            .gap(4.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_caption("Disabled (fixed at 35)", palette))
            .child(
                Slider::new(35.0, 0.0..=100.0)
                    .palette(palette)
                    .disabled(true)
                    .label("controls_slider_disabled"),
            );

        let responsive_block = column()
            .gap(4.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Self::palette_body(
                        "Full-Width Responsive Slider (Length::FULL — bounds-driven drag & paint)",
                        palette,
                    ))
                    .child(Self::palette_mono(
                        format!("{:.1}%", self.responsive_value),
                        palette,
                    )),
            )
            .child(
                Slider::new(self.responsive_value, 0.0..=100.0)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ResponsiveChanged))
                    .on_commit(events.map(ControlsMsg::ResponsiveCommitted))
                    .label("controls_slider_responsive")
                    .width(Length::FULL),
            );

        Card::new(
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "4. Slider (Continuous, Stepped, Responsive & Disabled)",
                    palette,
                ))
                .child(
                    row()
                        .gap(20.0)
                        .cross_align(CrossAlign::Start)
                        .expand(continuous_block, 1.0)
                        .expand(stepped_block, 1.0)
                        .expand(disabled_block, 1.0),
                )
                .child(responsive_block)
                .child(Separator::horizontal().palette(palette))
                .child(Self::palette_mono(
                    format!(
                        "Commits: {} · Last commit: {}",
                        self.commit_count, self.last_commit_label
                    ),
                    palette,
                )),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_scroll_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        let v_metrics = self.v_scroll.metrics();
        let h_metrics = self.h_scroll.metrics();

        // --- Vertical ScrollArea (25 items) ---
        let mut v_list = column().gap(6.0).cross_align(CrossAlign::Stretch);
        for i in 1..=25 {
            let stripe_bg = if i % 2 == 0 {
                palette.surface_subtle
            } else {
                palette.well
            };
            let item = row()
                .gap(10.0)
                .main_align(MainAlign::SpaceBetween)
                .cross_align(CrossAlign::Center)
                .child(Self::palette_body(format!("Track Item #{i:02}"), palette))
                .child(Self::palette_mono(format!("row {:02} / 25", i), palette))
                .padding_xy(10.0, 6.0)
                .surface(
                    ShapeStyle::rounded(6.0)
                        .fill(stripe_bg)
                        .stroke(1.0, palette.border),
                );
            v_list = v_list.child(item);
        }

        let vertical_area = ScrollArea::vertical(self.v_scroll.clone(), v_list.padding_all(8.0))
            .palette(palette)
            .auto_hide(false)
            .on_scroll(events.emit_any(ControlsMsg::ScrollChanged))
            .label("controls_vertical_scroll_area")
            .sized(Length::FULL, Length::px(200.0))
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(palette.well)
                    .stroke(1.0, palette.border),
            );

        let v_max = v_metrics.max_offset();
        let vertical_col = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_title(
                "5A. Vertical ScrollArea (25 items)",
                palette,
            ))
            .child(vertical_area)
            .child(Self::palette_mono(
                format!(
                    "offset.y: {:.0} / {:.0} px · viewport: {:.0}×{:.0} · content: {:.0}×{:.0}",
                    v_metrics.offset.y,
                    v_max.y,
                    v_metrics.viewport_size[0],
                    v_metrics.viewport_size[1],
                    v_metrics.content_size[0],
                    v_metrics.content_size[1],
                ),
                palette,
            ));

        // --- Standalone Horizontal Scrollbar synced with ScrollView ---
        let mut h_strip = row().gap(10.0).cross_align(CrossAlign::Center);
        for i in 1..=14 {
            let tile = column()
                .gap(4.0)
                .cross_align(CrossAlign::Start)
                .child(Self::palette_body(format!("Clip #{i:02}"), palette))
                .child(Self::palette_caption("120×72 tile", palette))
                .padding_all(10.0)
                .sized_px(120.0, 72.0)
                .surface(
                    ShapeStyle::rounded(8.0)
                        .fill(palette.surface_subtle)
                        .stroke(1.0, palette.border),
                );
            h_strip = h_strip.child(tile);
        }

        let h_viewport = ScrollView::new(h_strip.padding_all(8.0))
            .axis(ScrollAxis::Horizontal)
            .state(self.h_scroll.clone())
            .on_scroll(events.emit_any(ControlsMsg::ScrollChanged))
            .sized(Length::FULL, Length::px(92.0))
            .surface(
                ShapeStyle::rounded(8.0)
                    .fill(palette.well)
                    .stroke(1.0, palette.border),
            );

        let standalone_h_bar = Scrollbar::horizontal(self.h_scroll.clone())
            .palette(palette)
            .auto_hide(false)
            .on_scroll(events.emit_any(ControlsMsg::ScrollChanged))
            .label("controls_standalone_h_scrollbar")
            .width(Length::FULL);

        let h_max = h_metrics.max_offset();
        let horizontal_col = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Self::palette_title(
                        "5B. Standalone Horizontal Scrollbar + ScrollView",
                        palette,
                    ))
                    .child(
                        row()
                            .gap(6.0)
                            .child(
                                Button::new("Start")
                                    .variant(ButtonVariant::Ghost)
                                    .palette(palette)
                                    .on_click(events.emit(ControlsMsg::JumpHorizontalStart)),
                            )
                            .child(
                                Button::new("End")
                                    .variant(ButtonVariant::Ghost)
                                    .palette(palette)
                                    .on_click(events.emit(ControlsMsg::JumpHorizontalEnd)),
                            ),
                    ),
            )
            .child(h_viewport)
            .child(standalone_h_bar)
            .child(Self::palette_mono(
                format!(
                    "offset.x: {:.0} / {:.0} px · viewport.w: {:.0} · content.w: {:.0}",
                    h_metrics.offset.x,
                    h_max.x,
                    h_metrics.viewport_size[0],
                    h_metrics.content_size[0],
                ),
                palette,
            ));

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(vertical_col)
                .child(Separator::horizontal().palette(palette))
                .child(horizontal_col),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_text_fields_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        // 1. Controlled TextField wrapped in Field with required marker & live validation
        let trimmed = self.validated_name.trim();
        let validation_error = if trimmed.is_empty() {
            Some("Project name is required.")
        } else if trimmed.chars().count() < 3 {
            Some("Must be at least 3 characters long.")
        } else {
            None
        };

        let validated_input = TextField::new()
            .value(self.validated_name.as_str())
            .placeholder("Enter at least 3 characters...")
            .invalid(validation_error.is_some())
            .palette(palette)
            .on_change(events.map(ControlsMsg::ValidatedChanged))
            .on_submit(events.map(ControlsMsg::ValidatedSubmitted))
            .label("controls_tf_validated");

        let mut validated_field = Field::labeled(
            "Project Name (Controlled + Live Validation)",
            validated_input,
        )
        .required(true)
        .palette(palette);

        if let Some(err) = validation_error {
            validated_field = validated_field.error_text(err);
        } else {
            validated_field = validated_field.helper_text(format!(
                "Looks good ({} chars) · Submits: {}",
                trimmed.chars().count(),
                self.validated_submit_count
            ));
        }

        let validated_field = validated_field.focus_target(self.project_name_focus);

        // 2. Shared TextState + programmatic buttons
        let shared_len = self.shared_text.with_str(|s| s.chars().count());
        let shared_block = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                Field::labeled(
                    "Shared TextState (SSoT)",
                    TextField::with_state(self.shared_text.clone())
                        .placeholder("Type or use buttons below...")
                        .palette(palette)
                        .on_change(events.emit_any(ControlsMsg::SharedChanged))
                        .label("controls_tf_shared"),
                )
                .helper_text(format!("Shared buffer length: {shared_len} chars"))
                .palette(palette),
            )
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Button::new("Fill Preset")
                            .variant(ButtonVariant::Secondary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::SharedFillPreset)),
                    )
                    .child(
                        Button::new("Reset")
                            .variant(ButtonVariant::Ghost)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::SharedReset)),
                    ),
            );

        // 3. Multiline TextField
        let multiline_lines = self.multiline_value.lines().count().max(1);
        let multiline_field = Field::labeled(
            "Multiline Notes (.multiline(true))",
            TextField::new()
                .value(self.multiline_value.as_str())
                .placeholder("Write multi-line notes...")
                .multiline(true)
                .palette(palette)
                .on_change(events.map(ControlsMsg::MultilineChanged))
                .label("controls_tf_multiline"),
        )
        .helper_text(format!(
            "{multiline_lines} line(s) · {} chars",
            self.multiline_value.chars().count()
        ))
        .palette(palette);

        // 4. Read-only & Disabled TextFields
        let readonly_field = Field::labeled(
            "Read-Only (.read_only(true))",
            TextField::new()
                .initial_value("matcha_ctrl_readonly_token_v1")
                .read_only(true)
                .palette(palette)
                .label("controls_tf_readonly"),
        )
        .helper_text("Focusable and selectable for copy, ignores edits.")
        .palette(palette);

        let disabled_field = Field::labeled(
            "Disabled (.disabled(true))",
            TextField::new()
                .initial_value("Disabled input value")
                .disabled(true)
                .palette(palette)
                .label("controls_tf_disabled"),
        )
        .helper_text("Skips focus traversal and pointer/keyboard input.")
        .palette(palette);

        Card::new(
            column()
                .gap(12.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "6. Field & TextField (Validation, Shared TextState, Multiline, Read-Only & Disabled)",
                    palette,
                ))
                .child(
                    row()
                        .gap(16.0)
                        .cross_align(CrossAlign::Start)
                        .expand(validated_field, 1.0)
                        .expand(shared_block, 1.0),
                )
                .child(multiline_field)
                .child(
                    row()
                        .gap(16.0)
                        .cross_align(CrossAlign::Start)
                        .expand(readonly_field, 1.0)
                        .expand(disabled_field, 1.0),
                )
                .child(Separator::horizontal().palette(palette))
                .child(
                    row()
                        .gap(12.0)
                        .cross_align(CrossAlign::Center)
                        .child(FocusJumpTrigger::new(
                            self.project_name_focus,
                            self.project_name_focus_seq,
                            Button::new("Focus Project Name (FocusTarget)")
                                .variant(ButtonVariant::Secondary)
                                .palette(palette)
                                .on_click(events.emit(ControlsMsg::FocusProjectNameField)),
                        ))
                        .expand(
                            Self::palette_caption(
                                "FocusTarget + FocusHandle calls ctx.request_focus_for to jump straight into the wrapped Field/TextField. Click any Field label or TextField padding for flicker-free FocusPolicy::Delegate focus; Section 12 overlays use FocusScope for Tab trapping and automatic focus restore.",
                                palette,
                            ),
                            1.0,
                        ),
                ),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_selection_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        let profile_names = ["Debug", "Release", "Profiling", "Legacy (disabled)"];
        let profile_opts = vec![
            RadioOption::new("Debug"),
            RadioOption::new("Release"),
            RadioOption::new("Profiling"),
            RadioOption::new("Legacy (disabled)").disabled(true),
        ];

        let density_names = ["Compact", "Standard", "Relaxed"];
        let density_opts = vec![
            RadioOption::new("Compact"),
            RadioOption::new("Standard"),
            RadioOption::new("Relaxed"),
        ];

        let radio_col = column()
            .gap(10.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_body("RadioGroup (Vertical & Horizontal)", palette))
            .child(
                RadioGroup::new(profile_opts, self.radio_profile)
                    .axis(Axis::Vertical)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::RadioProfileChanged))
                    .label("controls_radio_profile"),
            )
            .child(
                RadioGroup::new(density_opts, self.radio_density)
                    .axis(Axis::Horizontal)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::RadioDensityChanged))
                    .label("controls_radio_density"),
            )
            .child(Self::palette_mono(
                format!(
                    "Profile: {} · Density: {}",
                    self.radio_profile
                        .and_then(|i| profile_names.get(i).copied())
                        .unwrap_or("(none)"),
                    self.radio_density
                        .and_then(|i| density_names.get(i).copied())
                        .unwrap_or("(none)"),
                ),
                palette,
            ));

        let segment_names = ["Day", "Week", "Month", "Year", "Archive"];
        let segment_opts = vec![
            SegmentOption::new("Day"),
            SegmentOption::new("Week"),
            SegmentOption::new("Month"),
            SegmentOption::new("Year"),
            SegmentOption::new("Archive").disabled(true),
        ];

        let segmented_col = column()
            .gap(10.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_body("SegmentedControl", palette))
            .child(
                SegmentedControl::new(segment_opts, self.segment_index)
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::SegmentChanged))
                    .label("controls_segmented_timeframe"),
            )
            .child(Self::palette_mono(
                format!(
                    "Active window: {} (index {})",
                    segment_names.get(self.segment_index).copied().unwrap_or("?"),
                    self.segment_index
                ),
                palette,
            ));

        let single_items = vec![
            ListBoxItem::new("Vulkan Backend").secondary("High-throughput native GPU"),
            ListBoxItem::new("DirectX 12").secondary("Windows primary adapter"),
            ListBoxItem::new("Metal").secondary("macOS / Apple Silicon"),
            ListBoxItem::new("OpenGL ES (Legacy)").secondary("Deprecated").disabled(true),
        ];
        let single_names = ["Vulkan Backend", "DirectX 12", "Metal", "OpenGL ES"];

        let list_single_col = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body("ListBox::single", palette))
            .child(
                ListBox::single(single_items, self.list_single)
                    .palette(palette)
                    .on_select(events.map(ControlsMsg::ListSingleSelected))
                    .label("controls_listbox_single"),
            )
            .child(Self::palette_mono(
                format!(
                    "Selected: {}",
                    self.list_single
                        .and_then(|i| single_names.get(i).copied())
                        .unwrap_or("(none)")
                ),
                palette,
            ));

        let multi_items = vec![
            ListBoxItem::new("Telemetry").secondary("Frame timing & layout pass"),
            ListBoxItem::new("Hot Reload").secondary("Watch asset directory"),
            ListBoxItem::new("Validation Layers").secondary("GPU command diagnostics"),
            ListBoxItem::new("Read-Only Policy").secondary("Locked by org").disabled(true),
        ];
        let multi_names = [
            "Telemetry",
            "Hot Reload",
            "Validation Layers",
            "Read-Only Policy",
        ];

        let multi_summary: Vec<&str> = self
            .list_multi
            .iter()
            .filter_map(|&i| multi_names.get(i).copied())
            .collect();

        let list_multi_col = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body("ListBox::multi", palette))
            .child(
                ListBox::multi(multi_items, self.list_multi.clone())
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::ListMultiChanged))
                    .label("controls_listbox_multi"),
            )
            .child(Self::palette_mono(
                format!(
                    "Selected ({}): [{}]",
                    multi_summary.len(),
                    multi_summary.join(", ")
                ),
                palette,
            ));

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "7. Selection: RadioGroup, SegmentedControl & ListBox (Single + Multi)",
                    palette,
                ))
                .child(
                    row()
                        .gap(18.0)
                        .cross_align(CrossAlign::Start)
                        .expand(radio_col, 1.0)
                        .child(Separator::vertical().palette(palette).margin(2.0))
                        .expand(segmented_col, 1.0),
                )
                .child(Separator::horizontal().palette(palette))
                .child(
                    row()
                        .gap(16.0)
                        .cross_align(CrossAlign::Start)
                        .expand(list_single_col, 1.0)
                        .expand(list_multi_col, 1.0),
                ),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_range_numeric_split_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        // 1. RangeSlider
        let range_block = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Self::palette_body(
                        "RangeSlider (0..=100, step=5, min_gap=10)",
                        palette,
                    ))
                    .child(Self::palette_mono(
                        format!(
                            "Window: {:.0} – {:.0} (span {:.0}) · Commits: {}",
                            self.range_low,
                            self.range_high,
                            self.range_high - self.range_low,
                            self.range_commit_count
                        ),
                        palette,
                    )),
            )
            .child(
                RangeSlider::new(self.range_low, self.range_high, 0.0..=100.0)
                    .step(5.0)
                    .min_gap(10.0)
                    .palette(palette)
                    .on_change(map2(events, ControlsMsg::RangeChanged))
                    .on_commit(map2(events, ControlsMsg::RangeCommitted))
                    .label("controls_range_slider")
                    .width(Length::FULL),
            );

        // 2. NumberInput wrapped in Field
        let scale_field = Field::labeled(
            "Viewport Scale (scrubbable, 0.25..=4.0)",
            NumberInput::new(self.num_scale)
                .range(0.25..=4.0)
                .step(0.05)
                .precision(2)
                .scrubbable(true)
                .palette(palette)
                .on_change(events.map(ControlsMsg::NumberScaleChanged))
                .label("controls_num_scale"),
        )
        .required(true)
        .helper_text(format!(
            "Current scale: {:.2}× (use +/-, arrows, or horizontal scrub)",
            self.num_scale
        ))
        .palette(palette);

        let batch_too_high = self.num_batch > 64.0;
        let mut batch_field = Field::labeled(
            "Batch Size (recommended <= 64)",
            NumberInput::new(self.num_batch)
                .range(1.0..=128.0)
                .step(4.0)
                .precision(0)
                .invalid(batch_too_high)
                .palette(palette)
                .on_change(events.map(ControlsMsg::NumberBatchChanged))
                .label("controls_num_batch"),
        )
        .palette(palette);

        if batch_too_high {
            batch_field = batch_field.error_text(format!(
                "Value {:.0} exceeds recommended batch limit of 64.",
                self.num_batch
            ));
        } else {
            batch_field = batch_field.helper_text(format!(
                "Within budget ({:.0} / 64 items per pass).",
                self.num_batch
            ));
        }

        // 3. SplitPane (fixed 200px height box, never inflates in ScrollView!)
        let left_pane = column()
            .gap(6.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_body("Navigator Pane", palette))
            .child(Self::palette_caption(
                "Drag the divider or focus it and press Left / Right arrows.",
                palette,
            ))
            .child(Self::palette_mono(
                format!("Left share: {:.0}%", self.split_ratio * 100.0),
                palette,
            ))
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(6.0)
                    .fill(palette.well)
                    .stroke(1.0, palette.border),
            );

        let right_pane = column()
            .gap(6.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_body("Inspector Pane", palette))
            .child(Self::palette_caption(
                "Clamped with min_first=120px and min_second=120px.",
                palette,
            ))
            .child(Self::palette_mono(
                format!("Right share: {:.0}%", (1.0 - self.split_ratio) * 100.0),
                palette,
            ))
            .padding_all(12.0)
            .surface(
                ShapeStyle::rounded(6.0)
                    .fill(palette.surface_subtle)
                    .stroke(1.0, palette.border),
            );

        let split_header = row()
            .gap(8.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(Self::palette_body(
                "SplitPane (Horizontal, fixed 200px box with draggable divider)",
                palette,
            ))
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(Self::palette_mono(
                        format!("ratio = {:.2}", self.split_ratio),
                        palette,
                    ))
                    .child(
                        Button::new("Reset 50/50")
                            .variant(ButtonVariant::Ghost)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::SplitRatioReset)),
                    ),
            );

        let split_stage = SplitPane::horizontal(left_pane, right_pane)
            .ratio(self.split_ratio)
            .min_first(120.0)
            .min_second(120.0)
            .palette(palette)
            .on_ratio_change(events.map(ControlsMsg::SplitRatioChanged))
            .label("controls_split_pane")
            .sized(Length::FULL, Length::px(200.0));

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "8. Range, Numeric & Split: RangeSlider, NumberInput & SplitPane",
                    palette,
                ))
                .child(range_block)
                .child(Separator::horizontal().palette(palette))
                .child(
                    row()
                        .gap(16.0)
                        .cross_align(CrossAlign::Start)
                        .expand(scale_field, 1.0)
                        .expand(batch_field, 1.0),
                )
                .child(Separator::horizontal().palette(palette))
                .child(split_header)
                .child(split_stage),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_navigation_disclosure_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        // 1. Tabs
        let tabs = Tabs::new(self.active_tab)
            .tab(
                "Overview",
                column()
                    .gap(6.0)
                    .cross_align(CrossAlign::Start)
                    .child(Self::palette_body(
                        "Overview Panel — Retained Widget Architecture",
                        palette,
                    ))
                    .child(Self::palette_caption(
                        "Tabs render a single active content panel with full keyboard navigation (Left/Right/Home/End).",
                        palette,
                    ))
                    .padding_all(10.0),
            )
            .tab(
                "Metrics",
                column()
                    .gap(6.0)
                    .cross_align(CrossAlign::Start)
                    .child(Self::palette_body("Metrics Panel — Live State", palette))
                    .child(Self::palette_mono(
                        format!(
                            "meter={:.0}% · range=[{:.0}, {:.0}] · split={:.2}",
                            self.meter_value, self.range_low, self.range_high, self.split_ratio
                        ),
                        palette,
                    ))
                    .padding_all(10.0),
            )
            .tab(
                "Settings",
                column()
                    .gap(6.0)
                    .cross_align(CrossAlign::Start)
                    .child(Self::palette_body("Settings Panel", palette))
                    .child(Self::palette_caption(
                        "Theme palette propagates automatically to Tabs, Collapsible, and Accordion.",
                        palette,
                    ))
                    .padding_all(10.0),
            )
            .tab_item(
                TabItem::new("Audit (Disabled)", Empty::new()).disabled(true),
            )
            .palette(palette)
            .on_change(events.map(ControlsMsg::TabChanged))
            .label("controls_tabs");

        // 2. Collapsible
        let collapsible_block = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body("Collapsible Disclosure", palette))
            .child(
                Collapsible::new(
                    "Build & Layout Diagnostics",
                    self.collapsible_open,
                    column()
                        .gap(4.0)
                        .cross_align(CrossAlign::Start)
                        .child(Self::palette_caption(
                            "Collapsible mounts its body only when open, keeping ScrollView heights tight.",
                            palette,
                        ))
                        .child(Self::palette_mono(
                            format!("open = {} · active_tab = {}", self.collapsible_open, self.active_tab),
                            palette,
                        )),
                )
                .palette(palette)
                .on_toggle(events.map(ControlsMsg::CollapsibleToggled))
                .label("controls_collapsible_main"),
            )
            .child(
                Collapsible::new(
                    "Disabled Collapsible (Locked Closed)",
                    false,
                    Self::palette_caption("Hidden body", palette),
                )
                .disabled(true)
                .palette(palette),
            );

        // 3. Accordion (Single + Multi)
        let acc_single = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body("Accordion::single (collapsible)", palette))
            .child(
                Accordion::single(self.acc_single)
                    .collapsible(true)
                    .item(
                        "1. Proposal Sizing",
                        Self::palette_caption(
                            "Widgets negotiate min/preferred/max without parent clamping.",
                            palette,
                        ),
                    )
                    .item(
                        "2. Single Source of Truth",
                        Self::palette_caption(
                            "Controlled state stays in your Component; widgets emit intent callbacks.",
                            palette,
                        ),
                    )
                    .item(
                        "3. Palette Consistency",
                        Self::palette_caption(
                            "Every control derives colors from ControlPalette::dark() or light().",
                            palette,
                        ),
                    )
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::AccordionSingleChanged))
                    .label("controls_accordion_single"),
            );

        let acc_multi = column()
            .gap(6.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body("Accordion::multi", palette))
            .child(
                Accordion::multi(self.acc_multi.clone())
                    .item(
                        "Keyboard Navigation",
                        Self::palette_caption(
                            "Tab focus, Enter/Space activation, and Arrow keys with command-modifier guards.",
                            palette,
                        ),
                    )
                    .accordion_item(
                        AccordionItem::new(
                            "Disabled Section",
                            Self::palette_caption("Unavailable", palette),
                        )
                        .disabled(true),
                    )
                    .item(
                        "Independent Open Panels",
                        Self::palette_caption(
                            "Multiple panels remain expanded simultaneously in multi mode.",
                            palette,
                        ),
                    )
                    .palette(palette)
                    .on_change_multi(events.map(ControlsMsg::AccordionMultiChanged))
                    .label("controls_accordion_multi"),
            );

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "9. Navigation & Disclosure: Tabs, Collapsible & Accordion",
                    palette,
                ))
                .child(tabs)
                .child(Separator::horizontal().palette(palette))
                .child(collapsible_block)
                .child(Separator::horizontal().palette(palette))
                .child(
                    row()
                        .gap(16.0)
                        .cross_align(CrossAlign::Start)
                        .expand(acc_single, 1.0)
                        .expand(acc_multi, 1.0),
                ),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_feedback_status_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        // 1. Meter (variants + indeterminate)
        let meter_controls = row()
            .gap(8.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(Self::palette_body(
                format!("Meter Variants ({:.0}%)", self.meter_value),
                palette,
            ))
            .child(
                row()
                    .gap(6.0)
                    .child(
                        Button::new("-10%")
                            .variant(ButtonVariant::Secondary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::MeterAdjust(-10.0))),
                    )
                    .child(
                        Button::new("+10%")
                            .variant(ButtonVariant::Secondary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::MeterAdjust(10.0))),
                    ),
            );

        let meters_grid = Grid::with_columns(vec![TrackSize::px(110.0), TrackSize::fr(1.0)])
            .col_gap(12.0)
            .row_gap(8.0)
            .align_y(CrossAlign::Center)
            .child(Self::palette_caption("Accent", palette))
            .child(
                Meter::new(self.meter_value, 0.0..=100.0)
                    .variant(MeterVariant::Accent)
                    .palette(palette)
                    .width(Length::FULL),
            )
            .child(Self::palette_caption("Success", palette))
            .child(
                Meter::fraction((self.meter_value + 15.0).min(100.0) / 100.0)
                    .variant(MeterVariant::Success)
                    .palette(palette)
                    .width(Length::FULL),
            )
            .child(Self::palette_caption("Warning", palette))
            .child(
                Meter::new(self.meter_value, 0.0..=100.0)
                    .variant(MeterVariant::Warning)
                    .palette(palette)
                    .width(Length::FULL),
            )
            .child(Self::palette_caption("Danger", palette))
            .child(
                Meter::new((self.meter_value * 0.5).max(12.0), 0.0..=100.0)
                    .variant(MeterVariant::Danger)
                    .palette(palette)
                    .width(Length::FULL),
            )
            .child(Self::palette_caption("Info", palette))
            .child(
                Meter::new(self.meter_value, 0.0..=100.0)
                    .variant(MeterVariant::Info)
                    .palette(palette)
                    .width(Length::FULL),
            )
            .child(Self::palette_caption("Indeterminate", palette))
            .child(
                Meter::indeterminate()
                    .variant(MeterVariant::Accent)
                    .palette(palette)
                    .width(Length::FULL),
            );

        // 2. Spinner with running toggle
        let spinner_row = row()
            .gap(16.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(
                row()
                    .gap(14.0)
                    .cross_align(CrossAlign::Center)
                    .child(Self::palette_body("Spinner:", palette))
                    .child(
                        Spinner::new()
                            .size(16.0)
                            .stroke_width(2.0)
                            .running(self.spinner_running)
                            .palette(palette),
                    )
                    .child(
                        Spinner::new()
                            .size(24.0)
                            .stroke_width(2.5)
                            .running(self.spinner_running)
                            .palette(palette),
                    )
                    .child(
                        Spinner::new()
                            .size(32.0)
                            .stroke_width(3.0)
                            .running(self.spinner_running)
                            .palette(palette)
                            .color(palette.success),
                    )
                    .child(Self::palette_mono(
                        if self.spinner_running {
                            "running (NextPoll::Poll)"
                        } else {
                            "paused (NextPoll::Wait)"
                        },
                        palette,
                    )),
            )
            .child(
                Switch::new(self.spinner_running)
                    .text("Running")
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::SpinnerRunningChanged)),
            );

        // 3. Badge variants + removable tags
        let static_badges = Wrap::horizontal()
            .gap(8.0)
            .child(Badge::new("Neutral").variant(BadgeVariant::Neutral).palette(palette))
            .child(Badge::new("Accent").variant(BadgeVariant::Accent).palette(palette))
            .child(Badge::new("Success").variant(BadgeVariant::Success).palette(palette))
            .child(Badge::new("Warning").variant(BadgeVariant::Warning).palette(palette))
            .child(Badge::new("Danger").variant(BadgeVariant::Danger).palette(palette))
            .child(Badge::new("Info").variant(BadgeVariant::Info).palette(palette));

        let mut tag_wrap = Wrap::horizontal().gap(8.0);
        for &(tag, variant) in &self.badge_tags {
            tag_wrap = tag_wrap.child(
                Badge::new(tag)
                    .variant(variant)
                    .palette(palette)
                    .on_remove(events.emit(ControlsMsg::RemoveBadgeTag(tag))),
            );
        }

        let badge_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body("Badge Variants & Removable Tags", palette))
            .child(static_badges)
            .child(
                row()
                    .gap(10.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(if self.badge_tags.is_empty() {
                        Self::palette_caption("All tags removed.", palette)
                    } else {
                        Self::palette_caption(
                            format!("Removable tags ({} remaining — click ×):", self.badge_tags.len()),
                            palette,
                        )
                    })
                    .child(
                        Button::new("Restore Tags")
                            .variant(ButtonVariant::Ghost)
                            .palette(palette)
                            .disabled(self.badge_tags.len() == INITIAL_BADGE_TAGS.len())
                            .on_click(events.emit(ControlsMsg::RestoreBadgeTags)),
                    ),
            )
            .child(tag_wrap);

        // 4. Alerts (4 variants, dismissible + restore button)
        let alert_defs = [
            (
                AlertVariant::Info,
                "Palette Linked",
                "All status tones automatically adapt between dark and light palettes.",
            ),
            (
                AlertVariant::Success,
                "Build Passing",
                "Zero unwrap calls and proposal-safe sizing verified across all Wave 2 controls.",
            ),
            (
                AlertVariant::Warning,
                "High Batch Size",
                "Large batches may increase layout time on constrained viewports.",
            ),
            (
                AlertVariant::Danger,
                "Validation Alert",
                "Dismiss any alert via the × button or keyboard, then click Restore Alerts.",
            ),
        ];

        let visible_alerts = self.alerts_visible.iter().filter(|&&v| v).count();
        let mut alert_col = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                row()
                    .gap(10.0)
                    .main_align(MainAlign::SpaceBetween)
                    .cross_align(CrossAlign::Center)
                    .child(Self::palette_body(
                        format!("Alert Banners ({visible_alerts} / 4 visible)"),
                        palette,
                    ))
                    .child(
                        Button::new("Restore Alerts")
                            .variant(ButtonVariant::Ghost)
                            .palette(palette)
                            .disabled(visible_alerts == 4)
                            .on_click(events.emit(ControlsMsg::RestoreAlerts)),
                    ),
            );

        for (idx, (variant, title, msg)) in alert_defs.into_iter().enumerate() {
            if self.alerts_visible[idx] {
                alert_col = alert_col.child(
                    Alert::titled(title, msg)
                        .variant(variant)
                        .palette(palette)
                        .on_dismiss(events.emit(ControlsMsg::DismissAlert(idx))),
                );
            }
        }
        if visible_alerts == 0 {
            alert_col = alert_col.child(Self::palette_caption(
                "All alerts dismissed — click Restore Alerts to bring them back.",
                palette,
            ));
        }

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "10. Feedback & Status: Meter, Spinner, Badge & Alert",
                    palette,
                ))
                .child(meter_controls)
                .child(meters_grid)
                .child(Separator::horizontal().palette(palette))
                .child(spinner_row)
                .child(Separator::horizontal().palette(palette))
                .child(badge_section)
                .child(Separator::horizontal().palette(palette))
                .child(alert_col),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_data_display_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        // 1. Table (sortable, resizable columns, row selection)
        let columns = vec![
            TableColumn::new("Control")
                .width(self.table_col_widths[0])
                .min_width(90.0)
                .sortable(true)
                .resizable(true),
            TableColumn::new("Category")
                .width(self.table_col_widths[1])
                .min_width(80.0)
                .sortable(true)
                .resizable(true),
            TableColumn::new("Status")
                .width(self.table_col_widths[2])
                .min_width(80.0)
                .sortable(true)
                .resizable(true),
            TableColumn::new("Measure (µs)")
                .width(self.table_col_widths[3])
                .min_width(90.0)
                .sortable(true)
                .resizable(true)
                .align(TextAlign::End),
        ];

        let mut sorted_data = TABLE_ROWS_DATA.to_vec();
        if let Some((col, dir)) = self.table_sort {
            sorted_data.sort_by(|a, b| {
                let ord = match col {
                    0 => a.1.cmp(b.1),
                    1 => a.2.cmp(b.2),
                    2 => a.3.cmp(b.3),
                    3 => a.4.cmp(&b.4),
                    _ => a.0.cmp(&b.0),
                };
                match dir {
                    SortDirection::Ascending => ord,
                    SortDirection::Descending => ord.reverse(),
                }
            });
        }

        let selected_summary = self
            .table_selected
            .and_then(|idx| sorted_data.get(idx))
            .map(|r| format!("{} ({}, {} µs)", r.1, r.2, r.4))
            .unwrap_or_else(|| String::from("(none)"));

        let table_rows: Vec<TableRow> = sorted_data
            .iter()
            .map(|&(id, name, cat, status, us)| {
                TableRow::with_id(
                    id,
                    vec![
                        name.to_string(),
                        cat.to_string(),
                        status.to_string(),
                        format!("{us}"),
                    ],
                )
            })
            .collect();

        let table_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_body(
                "Table (Sortable headers, resizable column borders, striped rows & selection)",
                palette,
            ))
            .child(
                Table::new(columns, table_rows)
                    .selected_row(self.table_selected)
                    .sort(self.table_sort)
                    .striped(true)
                    .palette(palette)
                    .on_select_row(events.map(ControlsMsg::TableRowSelected))
                    .on_sort(map2(events, ControlsMsg::TableSorted))
                    .on_column_resize(map2(events, ControlsMsg::TableColumnResized))
                    .label("controls_data_table"),
            )
            .child(Self::palette_mono(
                format!(
                    "Selected row: {selected_summary} · Col widths: [{:.0}, {:.0}, {:.0}, {:.0}]",
                    self.table_col_widths[0],
                    self.table_col_widths[1],
                    self.table_col_widths[2],
                    self.table_col_widths[3],
                ),
                palette,
            ));

        // 2. TreeView (hierarchical expand/collapse + selection + guides)
        let tree_roots = vec![
            TreeNode::branch(
                1,
                "matcha-better-tree-widgets",
                vec![
                    TreeNode::branch(
                        2,
                        "src/layout",
                        vec![
                            TreeNode::leaf(21, "grid.rs"),
                            TreeNode::leaf(22, "wrap.rs"),
                            TreeNode::leaf(23, "aspect_ratio.rs"),
                        ],
                    ),
                    TreeNode::branch(
                        3,
                        "src/control",
                        vec![
                            TreeNode::leaf(31, "table.rs"),
                            TreeNode::leaf(32, "tree_view.rs"),
                            TreeNode::leaf(33, "split_pane.rs"),
                            TreeNode::leaf(34, "deprecated.rs (disabled)").disabled(true),
                        ],
                    ),
                    TreeNode::branch(
                        4,
                        "examples/showcase",
                        vec![
                            TreeNode::leaf(41, "sec_layout.rs"),
                            TreeNode::leaf(42, "sec_controls.rs"),
                        ],
                    ),
                ],
            ),
        ];

        let selected_node_label = match self.tree_selected {
            Some(1) => "matcha-better-tree-widgets",
            Some(2) => "src/layout",
            Some(21) => "grid.rs",
            Some(22) => "wrap.rs",
            Some(23) => "aspect_ratio.rs",
            Some(3) => "src/control",
            Some(31) => "table.rs",
            Some(32) => "tree_view.rs",
            Some(33) => "split_pane.rs",
            Some(4) => "examples/showcase",
            Some(41) => "sec_layout.rs",
            Some(42) => "sec_controls.rs",
            _ => "(none)",
        };

        let tree_toolbar = row()
            .gap(10.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(Self::palette_body("TreeView (Expand / Collapse, Guides & Selection)", palette))
            .child(
                row()
                    .gap(8.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Switch::new(self.tree_show_guides)
                            .text("Guides")
                            .palette(palette)
                            .on_change(events.map(ControlsMsg::TreeGuidesChanged)),
                    )
                    .child(
                        Button::new("Expand All")
                            .variant(ButtonVariant::Ghost)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::TreeExpandAll)),
                    )
                    .child(
                        Button::new("Collapse All")
                            .variant(ButtonVariant::Ghost)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::TreeCollapseAll)),
                    ),
            );

        let tree_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Stretch)
            .child(tree_toolbar)
            .child(
                TreeView::new(tree_roots)
                    .expanded(self.tree_expanded.iter().copied())
                    .selected(self.tree_selected)
                    .show_guides(self.tree_show_guides)
                    .palette(palette)
                    .on_toggle(map2(events, ControlsMsg::TreeToggled))
                    .on_select(events.map(ControlsMsg::TreeSelected))
                    .label("controls_tree_view"),
            )
            .child(Self::palette_mono(
                format!(
                    "Selected node: {} (id {:?}) · Expanded branches: {}",
                    selected_node_label,
                    self.tree_selected,
                    self.tree_expanded.len()
                ),
                palette,
            ));

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "11. Data Display: Table & TreeView",
                    palette,
                ))
                .child(table_section)
                .child(Separator::horizontal().palette(palette))
                .child(tree_section),
        )
        .style(Self::inner_card_style(palette))
    }

    fn build_overlays_card(
        &self,
        palette: &ControlPalette,
        events: &EventSender<ControlsMsg>,
    ) -> impl View {
        // 1. Tooltip triggers (different placements, delays, and passthrough clip-escape).
        let tooltip_row = Wrap::new()
            .spacing(10.0)
            .run_spacing(8.0)
            .child(
                Tooltip::new(
                    Button::new("Hover (Instant · Top)")
                        .variant(ButtonVariant::Secondary)
                        .palette(palette)
                        .on_click(events.emit(ControlsMsg::ButtonClicked("Tooltip Trigger"))),
                    "Instant tooltip (Duration::ZERO) positioned above the trigger.",
                )
                .placement(AnchorPlacement::Top)
                .delay(Duration::ZERO)
                .palette(palette),
            )
            .child(
                Tooltip::new(
                    Button::new("Hover (300ms · Bottom)")
                        .variant(ButtonVariant::Primary)
                        .palette(palette)
                        .on_click(events.emit(ControlsMsg::ButtonClicked("Delayed Tooltip"))),
                    "Default 300ms hover delay · auto-flips if near viewport edge.",
                )
                .placement(AnchorPlacement::Bottom)
                .palette(palette),
            )
            .child(
                Tooltip::new(
                    Badge::new("Hover Badge · Right")
                        .variant(BadgeVariant::Info)
                        .palette(palette),
                    "Non-modal HitPolicy::PASSTHROUGH tooltip escaping ScrollView clip.",
                )
                .placement(AnchorPlacement::Right)
                .delay(Duration::from_millis(120))
                .palette(palette),
            );

        let tooltip_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_caption(
                "Tooltip — uncontrolled hover pills escaping ScrollView clipping without blocking clicks:",
                palette,
            ))
            .child(tooltip_row);

        // 2. Popover (anchored floating panel with interactive controls & scroll tracking).
        let popover_trigger = Button::new(if self.popover_open {
            "Close Quick Settings Popover"
        } else {
            "Open Quick Settings Popover"
        })
        .variant(if self.popover_open {
            ButtonVariant::Primary
        } else {
            ButtonVariant::Secondary
        })
        .palette(palette)
        .on_click(events.emit(ControlsMsg::SetPopoverOpen(!self.popover_open)));

        let popover_panel = column()
            .gap(10.0)
            .cross_align(CrossAlign::Stretch)
            .child(Self::palette_title("Quick Settings", palette))
            .child(
                Checkbox::new(self.popover_auto_close)
                    .text("Auto-close after apply")
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::PopoverAutoCloseChanged)),
            )
            .child(
                Switch::new(self.popover_pin_toolbar)
                    .text("Pin floating toolbar")
                    .palette(palette)
                    .on_change(events.map(ControlsMsg::PopoverPinToolbarChanged)),
            )
            .child(Separator::horizontal().palette(palette))
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::End)
                    .child(
                        Button::new("Done")
                            .variant(ButtonVariant::Primary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::SetPopoverOpen(false))),
                    ),
            );

        let popover_demo = Popover::new(self.popover_open, popover_trigger, popover_panel)
            .placement(AnchorPlacement::BottomStart)
            .on_dismiss(events.emit(ControlsMsg::SetPopoverOpen(false)))
            .palette(palette);

        let popover_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_caption(
                "Popover — anchored overlay panel (scroll the page while open to test 0-frame-lag anchor tracking, click outside or press Escape to light-dismiss):",
                palette,
            ))
            .child(
                Wrap::new()
                    .spacing(12.0)
                    .run_spacing(8.0)
                    .child(popover_demo)
                    .child(Self::palette_caption(
                        format!(
                            "auto_close={} · pin_toolbar={}",
                            self.popover_auto_close, self.popover_pin_toolbar
                        ),
                        palette,
                    )),
            );

        // 3. Select (dropdown with disabled option, plus invalid and disabled previews).
        let export_options: Vec<SelectOption> = EXPORT_PRESETS
            .iter()
            .map(|&(name, disabled)| SelectOption::new(name).disabled(disabled))
            .collect();
        let active_preset_label = self
            .export_preset
            .and_then(|idx| EXPORT_PRESETS.get(idx))
            .map_or("(none)", |&(name, _)| name);

        let select_row = Wrap::new()
            .spacing(14.0)
            .run_spacing(10.0)
            .child(
                Field::labeled(
                    "Export Preset",
                    Select::new(export_options)
                        .selected(self.export_preset)
                        .placeholder("Choose format...")
                        .palette(palette)
                        .on_change(events.map(ControlsMsg::ExportPresetChanged)),
                )
                .helper_text(format!("Selected: {active_preset_label}"))
                .palette(palette),
            )
            .child(
                Field::labeled(
                    "Invalid Select",
                    Select::new(["Low", "Medium", "High"])
                        .placeholder("Required selection...")
                        .invalid(true)
                        .palette(palette),
                )
                .error_text("Select a priority level")
                .palette(palette),
            )
            .child(
                Field::labeled(
                    "Disabled Select",
                    Select::new(["Locked preset"])
                        .selected(Some(0))
                        .disabled(true)
                        .palette(palette),
                )
                .helper_text("Read-only control")
                .palette(palette),
            );

        let select_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_caption(
                "Select — uncontrolled dropdown open state, anchor-width matching, keyboard navigation, disabled option skipping, and wheel scroll:",
                palette,
            ))
            .child(select_row);

        // 4. Modal Dialog containing a nested Select and nested Tooltip!
        let deploy_options: Vec<SelectOption> = DEPLOY_TARGETS
            .iter()
            .map(|&(name, disabled)| SelectOption::new(name).disabled(disabled))
            .collect();

        let dialog_body = column()
            .gap(14.0)
            .cross_align(CrossAlign::Stretch)
            .child(
                Field::labeled(
                    "Target Environment (Nested Select)",
                    Select::new(deploy_options)
                        .selected(self.dialog_target_env)
                        .placeholder("Pick environment...")
                        .palette(palette)
                        .on_change(events.map(ControlsMsg::DialogTargetEnvChanged)),
                )
                .helper_text("Dropdown opens in a nested Overlay stacked above this modal.")
                .palette(palette),
            )
            .child(
                row()
                    .gap(10.0)
                    .cross_align(CrossAlign::Center)
                    .child(
                        Tooltip::new(
                            Badge::new("Hover Nested Tooltip")
                                .variant(BadgeVariant::Accent)
                                .palette(palette),
                            "Nested Tooltip inside Dialog renders & tracks above the modal panel.",
                        )
                        .placement(AnchorPlacement::Top)
                        .delay(Duration::ZERO)
                        .palette(palette),
                    )
                    .child(Self::palette_caption(
                        "Nested overlays render & hit-test cleanly above the dialog.",
                        palette,
                    )),
            )
            .child(Separator::horizontal().palette(palette))
            .child(
                row()
                    .gap(8.0)
                    .main_align(MainAlign::End)
                    .child(
                        Button::new("Cancel")
                            .variant(ButtonVariant::Secondary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::SetDialogOpen(false))),
                    )
                    .child(
                        Button::new("Confirm Deploy")
                            .variant(ButtonVariant::Primary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::ConfirmDialog)),
                    ),
            );

        let modal_dialog = Dialog::new(self.dialog_open, dialog_body)
            .title("Deploy Release Artifact")
            .description(
                "Choose a target environment and confirm deployment. Press Escape or click the dimmed backdrop to dismiss.",
            )
            .on_dismiss(events.emit(ControlsMsg::SetDialogOpen(false)))
            .palette(palette);

        let dialog_section = column()
            .gap(8.0)
            .cross_align(CrossAlign::Start)
            .child(Self::palette_caption(
                "Dialog — full-viewport modal scrim blocking background clicks, Escape dismissal, and nested Select + Tooltip stacking:",
                palette,
            ))
            .child(
                Wrap::new()
                    .spacing(12.0)
                    .run_spacing(8.0)
                    .child(
                        Button::new("Open Modal Dialog")
                            .variant(ButtonVariant::Primary)
                            .palette(palette)
                            .on_click(events.emit(ControlsMsg::SetDialogOpen(true))),
                    )
                    .child(Self::palette_caption(
                        format!(
                            "Confirmed {}× · Last: {}",
                            self.dialog_confirm_count, self.dialog_last_summary
                        ),
                        palette,
                    )),
            )
            .child(modal_dialog);

        Card::new(
            column()
                .gap(14.0)
                .cross_align(CrossAlign::Stretch)
                .child(Self::palette_title(
                    "12. Overlays & Floating Controls: Tooltip, Popover, Select & Dialog",
                    palette,
                ))
                .child(tooltip_section)
                .child(Separator::horizontal().palette(palette))
                .child(popover_section)
                .child(Separator::horizontal().palette(palette))
                .child(select_section)
                .child(Separator::horizontal().palette(palette))
                .child(dialog_section),
        )
        .style(Self::inner_card_style(palette))
    }
}

impl Component for ControlsSection {
    type Message = ControlsMsg;

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &ModelContext<'_>,
        _events: &EventSender<Self::Message>,
    ) {
        match message {
            ControlsMsg::SetLightTheme(light) => {
                self.light_theme = light;
            }
            ControlsMsg::ButtonClicked(name) => {
                self.click_count += 1;
                self.last_button = name;
            }
            ControlsMsg::ResetClicks => {
                self.click_count = 0;
                self.last_button = "(reset)";
            }
            ControlsMsg::ToggleBold(on) => self.toggle_bold = on,
            ControlsMsg::ToggleItalic(on) => self.toggle_italic = on,
            ControlsMsg::ToggleUnderline(on) => self.toggle_underline = on,
            ControlsMsg::TogglePinned(on) => self.toggle_pinned = on,
            ControlsMsg::ToggleAllPermissions(checked) => {
                self.permissions = [checked; 3];
            }
            ControlsMsg::TogglePermission(idx, checked) => {
                if let Some(slot) = self.permissions.get_mut(idx) {
                    *slot = checked;
                }
            }
            ControlsMsg::ToggleNotifications(on) => {
                self.notifications = on;
            }
            ControlsMsg::ToggleCompact(on) => {
                self.compact_density = on;
            }
            ControlsMsg::ContinuousChanged(v) => {
                self.continuous_value = v;
            }
            ControlsMsg::ContinuousCommitted(v) => {
                self.continuous_value = v;
                self.commit_count += 1;
                self.last_commit_label = format!("Continuous -> {v:.1}");
            }
            ControlsMsg::SteppedChanged(v) => {
                self.stepped_value = v;
            }
            ControlsMsg::SteppedCommitted(v) => {
                self.stepped_value = v;
                self.commit_count += 1;
                self.last_commit_label = format!("Stepped -> {v:.0}");
            }
            ControlsMsg::ResponsiveChanged(v) => {
                self.responsive_value = v;
            }
            ControlsMsg::ResponsiveCommitted(v) => {
                self.responsive_value = v;
                self.commit_count += 1;
                self.last_commit_label = format!("Responsive -> {v:.1}%");
            }
            ControlsMsg::ScrollChanged => {}
            ControlsMsg::JumpHorizontalStart => {
                self.h_scroll.set_offset(ScrollOffset::ZERO);
            }
            ControlsMsg::JumpHorizontalEnd => {
                let max_x = self.h_scroll.metrics().max_offset().x;
                self.h_scroll.set_offset(ScrollOffset::new(max_x, 0.0));
            }
            ControlsMsg::ValidatedChanged(text) => {
                self.validated_name = text;
            }
            ControlsMsg::ValidatedSubmitted(text) => {
                self.validated_name = text;
                self.validated_submit_count += 1;
            }
            ControlsMsg::FocusProjectNameField => {
                self.project_name_focus_seq = self.project_name_focus_seq.wrapping_add(1);
            }
            ControlsMsg::SharedChanged => {}
            ControlsMsg::SharedFillPreset => {
                self.shared_text.set_text(SHARED_FIELD_PRESET);
            }
            ControlsMsg::SharedReset => {
                self.shared_text.set_text(SHARED_FIELD_INITIAL);
            }
            ControlsMsg::MultilineChanged(text) => {
                self.multiline_value = text;
            }
            ControlsMsg::RadioProfileChanged(idx) => {
                self.radio_profile = Some(idx);
            }
            ControlsMsg::RadioDensityChanged(idx) => {
                self.radio_density = Some(idx);
            }
            ControlsMsg::SegmentChanged(idx) => {
                self.segment_index = idx;
            }
            ControlsMsg::ListSingleSelected(idx) => {
                self.list_single = Some(idx);
            }
            ControlsMsg::ListMultiChanged(indices) => {
                self.list_multi = indices;
            }
            ControlsMsg::RangeChanged(low, high) => {
                self.range_low = low;
                self.range_high = high;
            }
            ControlsMsg::RangeCommitted(low, high) => {
                self.range_low = low;
                self.range_high = high;
                self.range_commit_count += 1;
            }
            ControlsMsg::NumberScaleChanged(v) => {
                self.num_scale = v;
            }
            ControlsMsg::NumberBatchChanged(v) => {
                self.num_batch = v;
            }
            ControlsMsg::SplitRatioChanged(r) => {
                self.split_ratio = r;
            }
            ControlsMsg::SplitRatioReset => {
                self.split_ratio = 0.5;
            }
            ControlsMsg::TabChanged(idx) => {
                self.active_tab = idx;
            }
            ControlsMsg::CollapsibleToggled(open) => {
                self.collapsible_open = open;
            }
            ControlsMsg::AccordionSingleChanged(open) => {
                self.acc_single = open;
            }
            ControlsMsg::AccordionMultiChanged(open) => {
                self.acc_multi = open;
            }
            ControlsMsg::MeterAdjust(delta) => {
                self.meter_value = (self.meter_value + delta).clamp(0.0, 100.0);
            }
            ControlsMsg::SpinnerRunningChanged(running) => {
                self.spinner_running = running;
            }
            ControlsMsg::RemoveBadgeTag(tag) => {
                self.badge_tags.retain(|&(t, _)| t != tag);
            }
            ControlsMsg::RestoreBadgeTags => {
                self.badge_tags = INITIAL_BADGE_TAGS.to_vec();
            }
            ControlsMsg::DismissAlert(idx) => {
                if let Some(slot) = self.alerts_visible.get_mut(idx) {
                    *slot = false;
                }
            }
            ControlsMsg::RestoreAlerts => {
                self.alerts_visible = [true; 4];
            }
            ControlsMsg::TableRowSelected(idx) => {
                self.table_selected = Some(idx);
            }
            ControlsMsg::TableSorted(col, dir) => {
                self.table_sort = Some((col, dir));
            }
            ControlsMsg::TableColumnResized(col, width) => {
                if let Some(slot) = self.table_col_widths.get_mut(col) {
                    *slot = width;
                }
            }
            ControlsMsg::TreeToggled(id, expanded) => {
                if expanded {
                    self.tree_expanded.insert(id);
                } else {
                    self.tree_expanded.remove(&id);
                }
            }
            ControlsMsg::TreeSelected(id) => {
                self.tree_selected = Some(id);
            }
            ControlsMsg::TreeGuidesChanged(show) => {
                self.tree_show_guides = show;
            }
            ControlsMsg::TreeExpandAll => {
                self.tree_expanded = BTreeSet::from([1, 2, 3, 4]);
            }
            ControlsMsg::TreeCollapseAll => {
                self.tree_expanded.clear();
            }
            ControlsMsg::SetPopoverOpen(open) => {
                self.popover_open = open;
            }
            ControlsMsg::PopoverAutoCloseChanged(on) => {
                self.popover_auto_close = on;
            }
            ControlsMsg::PopoverPinToolbarChanged(on) => {
                self.popover_pin_toolbar = on;
            }
            ControlsMsg::ExportPresetChanged(idx) => {
                self.export_preset = Some(idx);
            }
            ControlsMsg::SetDialogOpen(open) => {
                self.dialog_open = open;
            }
            ControlsMsg::DialogTargetEnvChanged(idx) => {
                self.dialog_target_env = Some(idx);
            }
            ControlsMsg::ConfirmDialog => {
                let target = self
                    .dialog_target_env
                    .and_then(|idx| DEPLOY_TARGETS.get(idx))
                    .map_or("(none)", |&(name, _)| name);
                self.dialog_confirm_count += 1;
                self.dialog_last_summary = String::from(target);
                self.dialog_open = false;
            }
        }
    }

    fn view(
        &mut self,
        _ctx: &ModelContext<'_>,
        events: EventSender<Self::Message>,
    ) -> impl View {
        let palette = self.active_palette();

        let preview_card = Card::new(
            column()
                .gap(16.0)
                .cross_align(CrossAlign::Stretch)
                .child(self.build_palette_toolbar(&palette, &events))
                .child(Separator::horizontal().palette(&palette))
                .child(self.build_buttons_card(&palette, &events))
                .child(self.build_toggles_card(&palette, &events))
                .child(self.build_sliders_card(&palette, &events))
                .child(self.build_scroll_card(&palette, &events))
                .child(self.build_text_fields_card(&palette, &events))
                .child(self.build_selection_card(&palette, &events))
                .child(self.build_range_numeric_split_card(&palette, &events))
                .child(self.build_navigation_disclosure_card(&palette, &events))
                .child(self.build_feedback_status_card(&palette, &events))
                .child(self.build_data_display_card(&palette, &events))
                .child(self.build_overlays_card(&palette, &events)),
        )
        .palette(&palette)
        .padding(EdgeInsets::all(18.0))
        .label("controls_palette_preview_card");

        theme::section_card(
            "Standard Controls",
            "Styled interactive controls built on metrics, layout, model & function with live Dark / Light ControlPalette theming.",
            preview_card,
        )
    }
}
