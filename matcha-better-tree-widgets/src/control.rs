//! Standard styled UI controls built on `matcha-better-tree-widgets`.
//!
//! `control` provides ready-to-use interactive, structural, navigation, feedback, overlay,
//! and data display controls—including [`Button`], [`ToggleButton`], [`Card`], [`Checkbox`],
//! [`Switch`], [`RadioGroup`], [`SegmentedControl`], [`ListBox`], [`Select`], [`Slider`],
//! [`RangeSlider`], [`NumberInput`], [`Field`], [`TextField`], [`SplitPane`], [`ScrollArea`],
//! [`Scrollbar`], [`Separator`], [`Tabs`], [`Collapsible`], [`Accordion`], [`Meter`],
//! [`Spinner`], [`Badge`], [`Alert`], [`Tooltip`], [`Popover`], [`Dialog`], [`Table`], and
//! [`TreeView`]—themed consistently from a single [`ControlPalette`]
//! (with built-in [`ControlPalette::dark`] and [`ControlPalette::light`] presets) and
//! per-control `*Style` descriptors.
//!
//! # Layering & Dependencies
//!
//! `control` sits strictly **above** the lower widget layers with a **one-way dependency**
//! on [`metrics`](crate::metrics), [`layout`](crate::layout), [`model`](crate::model), and
//! [`function`](crate::function): none of those foundational modules ever import `control`.
//! Each control creates or reuses its widget in [`View::apply`](matcha_better_tree::widget::View::apply).
//! The caller owns controlled values and may share a
//! [`ScrollState`](crate::function::ScrollState) or
//! [`TextState`](crate::function::TextState).

use matcha_better_tree::widget::{Dirty, NextPoll};
use matcha_window::event::device_event::KeyInput;

const DEFAULT_FRAME_INTERVAL: std::time::Duration = std::time::Duration::from_nanos(16_666_667);

fn animation_deadline(now: web_time::Instant, interval: std::time::Duration) -> NextPoll {
    if interval.is_zero() {
        return NextPoll::Poll;
    }
    now.checked_add(interval)
        .map_or(NextPoll::Wait, NextPoll::WaitUntil)
}

mod accordion;
mod alert;
mod badge;
mod button;
mod button_content;
mod card;
mod checkbox;
mod choice;
mod collapsible;
mod dialog;
mod field;
mod header;
mod icon;
mod input_chrome;
mod label;
mod list_box;
mod meter;
mod number_input;
mod panel;
mod popover;
mod press;
mod radio_group;
mod range_slider;
mod scrollbar;
mod segmented_control;
mod select;
mod separator;
mod slider;
mod slider_input;
mod slider_track;
mod spinner;
mod split_pane;
mod style;
mod switch;
mod table;
mod tabs;
mod text_field;
mod toggle;
mod toggle_button;
mod tooltip;
mod tree_view;

pub use accordion::{Accordion, AccordionItem, AccordionStyle};
pub use alert::{Alert, AlertStyle, AlertVariant};
pub use badge::{Badge, BadgeStyle, BadgeVariant};
pub use button::{Button, ButtonStyle, ButtonVariant};
pub use card::{Card, CardStyle};
pub use checkbox::{CheckState, Checkbox, CheckboxStyle};
pub use choice::ChoiceOption;
pub use collapsible::{Collapsible, CollapsibleStyle};
pub use dialog::{Dialog, DialogStyle};
pub use field::{Field, FieldStyle};
pub use list_box::{ListBox, ListBoxItem, ListBoxStyle};
pub use meter::{Meter, MeterStyle, MeterVariant};
pub use number_input::{NumberInput, NumberInputStyle};
pub use popover::{Popover, PopoverStyle};
pub use radio_group::{RadioGroup, RadioGroupStyle};
pub use range_slider::RangeSlider;
pub use scrollbar::{ScrollArea, Scrollbar, ScrollbarStyle};
pub use segmented_control::{SegmentedControl, SegmentedControlStyle};
pub use select::{Select, SelectStyle};
pub use separator::{Separator, SeparatorStyle};
pub use slider::Slider;
pub use slider_track::SliderStyle;
pub use spinner::{Spinner, SpinnerStyle};
pub use split_pane::{SplitPane, SplitPaneStyle};
pub use style::ControlPalette;
pub use switch::{Switch, SwitchStyle};
pub use table::{SortDirection, Table, TableColumn, TableRow, TableStyle};
pub use tabs::{TabItem, Tabs, TabsStyle};
pub use text_field::{TextField, TextFieldStyle};
pub use toggle_button::{ToggleButton, ToggleButtonStyle};
pub use tooltip::{Tooltip, TooltipStyle};
pub use tree_view::{TreeNode, TreeView, TreeViewStyle};

/// A control can invalidate its geometry and its own draw independently.
fn dirty_flags(layout: bool, render: bool) -> Dirty {
    let mut dirty = Dirty::empty();
    dirty.set(Dirty::LAYOUT, layout);
    dirty.set(Dirty::RENDER, render);
    dirty
}

/// Leave Ctrl, Alt and Super combinations available for shortcuts.
/// Shift alone does not suppress a control's normal keys.
fn has_command_modifier(key: &KeyInput) -> bool {
    key.ctrl_held() || key.alt_held() || key.super_held()
}
