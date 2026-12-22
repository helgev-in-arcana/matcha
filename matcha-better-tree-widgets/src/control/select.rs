//! Dropdown single-selection control ([`Select`], [`SelectOption`], and [`SelectStyle`]).
//!
//! `Select` combines a controlled `selected: Option<usize>` value with an uncontrolled
//! dropdown `open` state so callers never need per-select open-flag boilerplate in their
//! application model. The trigger renders the selected option label (or muted placeholder)
//! with a crisp vector chevron that flips upward while open, and mounts a viewport-aware
//! [`Anchored`] menu inside [`Overlay`] with light-dismiss backdrop, keyboard navigation,
//! and clipped wheel scrolling when options exceed [`SelectStyle::menu_max_height`].
//!
//! All retained `Widget` implementations stay private behind [`View::build`].

mod menu;
mod paint;
mod popup;
mod state;
mod trigger;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::{Arc, OnceLock};

use matcha_better_tree::context::BuildContext;
use matcha_better_tree::layer::Overlay;
use matcha_better_tree::tree::reconcile::DeclContext;
use matcha_better_tree::widget::{View, Widget};

use crate::function::SharedCallback;
use crate::layout::{AnchorPlacement, Anchored};
use crate::metrics::sanitize_non_negative;
use crate::model::Color;

use super::style::ControlPalette;

use menu::SelectMenu;
use popup::SelectPopupBackdrop;
use state::PopupState;
use trigger::SelectWidget;

const MENU_VIEWPORT_MARGIN: f32 = 8.0;

/// Single selectable option inside a [`Select`] dropdown.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectOption {
    /// Visible label displayed in the dropdown menu and trigger when selected.
    pub label: String,
    /// Disables pointer and keyboard selection for this individual option.
    pub disabled: bool,
}

impl SelectOption {
    /// Creates an enabled [`SelectOption`] with `label`.
    #[must_use]
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            disabled: false,
        }
    }

    /// Sets whether this option is individually disabled.
    #[must_use]
    pub const fn disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }
}

impl From<&str> for SelectOption {
    fn from(label: &str) -> Self {
        Self::new(label)
    }
}

impl From<String> for SelectOption {
    fn from(label: String) -> Self {
        Self::new(label)
    }
}

/// Complete visual and layout styling descriptor for [`Select`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SelectStyle {
    /// Trigger box background fill color at rest.
    pub background: Color,
    /// Trigger box background fill color while hovered.
    pub hover_background: Color,
    /// Trigger box background fill color while the dropdown menu is open.
    pub open_background: Color,
    /// Trigger box background fill color when disabled.
    pub disabled_background: Color,
    /// Trigger box resting border color.
    pub border_color: Color,
    /// Trigger box border ring color while keyboard-focused or open.
    pub focus_border_color: Color,
    /// Trigger box border color when marked invalid.
    pub invalid_border_color: Color,
    /// Foreground color for the selected option label in the trigger and enabled menu items.
    pub text_color: Color,
    /// Foreground color for the trigger placeholder text when no option is selected.
    pub placeholder_color: Color,
    /// Foreground color for trigger text and chevron when disabled.
    pub disabled_text_color: Color,
    /// Stroke color of the right-side trigger chevron while enabled.
    pub chevron_color: Color,
    /// Uniform corner radius of the trigger box in logical pixels (default `6.0`).
    pub radius: f32,
    /// Resting border width of the trigger box in logical pixels (default `1.0`).
    pub border_width: f32,
    /// Trigger box height in logical pixels (default `34.0`).
    pub height: f32,
    /// Horizontal inner padding of the trigger box in logical pixels (default `12.0`).
    pub padding_x: f32,
    /// Font size used for trigger and menu option labels in logical pixels (default `13.0`).
    pub font_size: f32,
    /// Minimum preferred trigger width in logical pixels (default `160.0`).
    pub min_width: f32,

    /// Dropdown menu panel surface fill color.
    pub menu_background: Color,
    /// Dropdown menu panel border color.
    pub menu_border_color: Color,
    /// Dropdown menu panel border width in logical pixels (default `1.0`).
    pub menu_border_width: f32,
    /// Dropdown menu panel uniform corner radius in logical pixels (default `8.0`).
    pub menu_radius: f32,
    /// Uniform inner padding inside the dropdown menu panel in logical pixels (default `4.0`).
    pub menu_padding: f32,
    /// Gap between the trigger and the anchored dropdown menu in logical pixels (default `4.0`).
    pub menu_offset: f32,
    /// Maximum height of the dropdown menu before vertical scrolling engages (default `240.0`).
    pub menu_max_height: f32,
    /// Height of each option row in the dropdown menu in logical pixels (default `30.0`).
    pub item_height: f32,
    /// Horizontal inner padding inside each option row in logical pixels (default `10.0`).
    pub item_padding_x: f32,
    /// Uniform corner radius of each option row highlight in logical pixels (default `5.0`).
    pub item_radius: f32,
    /// Background highlight color for hovered or keyboard-active unselected option rows.
    pub item_hover_bg: Color,
    /// Background fill color for the currently selected option row.
    pub item_selected_bg: Color,
    /// Foreground label color for the currently selected option row.
    pub item_selected_text: Color,
    /// Foreground label color for disabled option rows.
    pub item_disabled_text: Color,
    /// Stroke color of the selected option checkmark glyph.
    pub check_color: Color,
}

impl SelectStyle {
    /// Derives a [`SelectStyle`] from `palette`.
    #[must_use]
    pub fn from_palette(palette: &ControlPalette) -> Self {
        Self {
            background: palette.surface,
            hover_background: palette.surface_hover,
            open_background: palette.surface_hover,
            disabled_background: palette.disabled_bg,
            border_color: palette.border,
            focus_border_color: palette.focus_ring,
            invalid_border_color: palette.danger,
            text_color: palette.text,
            placeholder_color: palette.text_muted,
            disabled_text_color: palette.disabled_fg,
            chevron_color: palette.text_muted,
            radius: 6.0,
            border_width: 1.0,
            height: 34.0,
            padding_x: 12.0,
            font_size: 13.0,
            min_width: 160.0,

            menu_background: palette.surface,
            menu_border_color: palette.border_strong,
            menu_border_width: 1.0,
            menu_radius: 8.0,
            menu_padding: 4.0,
            menu_offset: 4.0,
            menu_max_height: 240.0,
            item_height: 30.0,
            item_padding_x: 10.0,
            item_radius: 5.0,
            item_hover_bg: palette.surface_hover,
            item_selected_bg: palette.accent,
            item_selected_text: palette.text_on_accent,
            item_disabled_text: palette.disabled_fg,
            check_color: palette.text_on_accent,
        }
    }
}

impl Default for SelectStyle {
    fn default() -> Self {
        Self::from_palette(&ControlPalette::default())
    }
}

#[must_use]
pub(super) fn apply_select_palette(base: SelectStyle, palette: &ControlPalette) -> SelectStyle {
    let themed = SelectStyle::from_palette(palette);
    SelectStyle {
        background: themed.background,
        hover_background: themed.hover_background,
        open_background: themed.open_background,
        disabled_background: themed.disabled_background,
        border_color: themed.border_color,
        focus_border_color: themed.focus_border_color,
        invalid_border_color: themed.invalid_border_color,
        text_color: themed.text_color,
        placeholder_color: themed.placeholder_color,
        disabled_text_color: themed.disabled_text_color,
        chevron_color: themed.chevron_color,
        menu_background: themed.menu_background,
        menu_border_color: themed.menu_border_color,
        item_hover_bg: themed.item_hover_bg,
        item_selected_bg: themed.item_selected_bg,
        item_selected_text: themed.item_selected_text,
        item_disabled_text: themed.item_disabled_text,
        check_color: themed.check_color,
        ..base
    }
}

/// Dropdown single-selection control with controlled `selected` value and uncontrolled
/// dropdown `open` state.
///
/// Clicking the trigger or activating it via keyboard (`Enter`, `Space`, `ArrowDown`, or
/// `ArrowUp`) opens a viewport-aware [`Anchored`] dropdown menu in [`Overlay`]. Selecting an
/// enabled option invokes [`Self::on_change`] with its index, closes the dropdown, and
/// restores keyboard focus to the trigger.
pub struct Select {
    options: Vec<SelectOption>,
    selected: Option<usize>,
    placeholder: String,
    disabled: bool,
    invalid: bool,
    placement: AnchorPlacement,
    style: SelectStyle,
    explicit_palette: bool,
    on_change: Option<SharedCallback<usize>>,
    key: Option<u64>,
    label: Option<String>,
    popup: PopupState,
    overlay: OnceLock<Overlay<SelectPopupBackdrop>>,
}

impl Clone for Select {
    fn clone(&self) -> Self {
        Self {
            options: self.options.clone(),
            selected: self.selected,
            placeholder: self.placeholder.clone(),
            disabled: self.disabled,
            invalid: self.invalid,
            placement: self.placement,
            style: self.style,
            explicit_palette: self.explicit_palette,
            on_change: self.on_change.clone(),
            key: self.key,
            label: self.label.clone(),
            popup: PopupState::new(),
            overlay: OnceLock::new(),
        }
    }
}

impl fmt::Debug for Select {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Select")
            .field("options", &self.options)
            .field("selected", &self.selected)
            .field("placeholder", &self.placeholder)
            .field("disabled", &self.disabled)
            .field("invalid", &self.invalid)
            .field("placement", &self.placement)
            .field("style", &self.style)
            .field("explicit_palette", &self.explicit_palette)
            .field("has_on_change", &self.on_change.is_some())
            .field("key", &self.key)
            .field("label", &self.label)
            .finish_non_exhaustive()
    }
}

impl Select {
    /// Creates a `Select` control populated with `options`.
    ///
    /// Defaults to `selected = None`, `placeholder = "Select..."`, `disabled = false`,
    /// `invalid = false`, `placement = AnchorPlacement::BottomStart`, and
    /// `SelectStyle::default()`.
    #[must_use]
    pub fn new<I, O>(options: I) -> Self
    where
        I: IntoIterator<Item = O>,
        O: Into<SelectOption>,
    {
        Self {
            options: options.into_iter().map(Into::into).collect(),
            selected: None,
            placeholder: String::from("Select..."),
            disabled: false,
            invalid: false,
            placement: AnchorPlacement::BottomStart,
            style: SelectStyle::default(),
            explicit_palette: false,
            on_change: None,
            key: None,
            label: None,
            popup: PopupState::new(),
            overlay: OnceLock::new(),
        }
    }

    /// Sets the controlled selected option index (or `None` to display the placeholder).
    #[must_use]
    pub fn selected(mut self, selected: Option<usize>) -> Self {
        let _ = self.overlay.take();
        self.selected = selected;
        self
    }

    /// Registers a callback invoked with the chosen option index when the user selects an option.
    #[must_use]
    pub fn on_change(
        mut self,
        handler: impl Fn(usize) + utils::MaybeSendSync + 'static,
    ) -> Self {
        let _ = self.overlay.take();
        self.on_change = Some(Arc::new(handler));
        self
    }

    /// Sets the muted placeholder text shown when no valid option is selected (default `"Select..."`).
    #[must_use]
    pub fn placeholder(mut self, placeholder: impl Into<String>) -> Self {
        let _ = self.overlay.take();
        self.placeholder = placeholder.into();
        self
    }

    /// Disables pointer and keyboard interaction for this select control.
    #[must_use]
    pub fn disabled(mut self, disabled: bool) -> Self {
        let _ = self.overlay.take();
        self.disabled = disabled;
        self
    }

    /// Marks the control as invalid, rendering [`SelectStyle::invalid_border_color`].
    #[must_use]
    pub fn invalid(mut self, invalid: bool) -> Self {
        let _ = self.overlay.take();
        self.invalid = invalid;
        self
    }

    /// Sets the preferred popup [`AnchorPlacement`] relative to the trigger
    /// (default [`AnchorPlacement::BottomStart`]).
    #[must_use]
    pub fn placement(mut self, placement: AnchorPlacement) -> Self {
        let _ = self.overlay.take();
        self.placement = placement;
        self
    }

    /// Applies color tokens derived from `palette` while preserving sizing/spacing overrides.
    #[must_use]
    pub fn palette(mut self, palette: &ControlPalette) -> Self {
        let _ = self.overlay.take();
        self.style = apply_select_palette(self.style, palette);
        self.explicit_palette = true;
        self
    }

    /// Replaces the full [`SelectStyle`].
    #[must_use]
    pub fn style(mut self, style: SelectStyle) -> Self {
        let _ = self.overlay.take();
        self.style = style;
        self.explicit_palette = true;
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

impl View for Select {
    type ChildData = ();

    fn label(&self) -> Option<&str> {
        self.label.as_deref()
    }

    fn key(&self) -> Option<u64> {
        self.key
    }

    fn build(&self, ctx: &mut BuildContext<'_>) -> impl Widget<V = Self> {
        SelectWidget::from_view(self, ctx.context().node_id())
    }

    fn children<'a>(&'a self, children: &mut DeclContext<'a, ()>) {
        let overlay = self.overlay.get_or_init(|| {
            let menu = SelectMenu::new(
                self.popup.clone(),
                self.options.clone(),
                self.selected,
                self.style,
                self.explicit_palette,
                self.on_change.clone(),
            );
            let anchored = Anchored::new(menu)
                .placement(self.placement)
                .match_anchor_width(true)
                .offset(sanitize_non_negative(self.style.menu_offset))
                .viewport_margin(MENU_VIEWPORT_MARGIN);
            Overlay::new(SelectPopupBackdrop::new(self.popup.clone(), anchored))
        });
        children.child(overlay);
    }
}
