//! Active-descendant interaction shared by controls with one focus stop.
//! The parent controls selection. The active item can move ahead of that value.
use std::borrow::Cow;
use std::fmt;

use matcha_better_tree::widget::{
    CursorIcon, DeviceEvent, Dirty, FocusPolicy, FocusReason, HitPolicy, InputEffect, InputPolicy,
    MouseRay, PointerCapture, Propagation, WidgetEvent,
};
use matcha_window::event::device_event::{
    DeviceEventData, ElementState, Key, KeyInput, MouseInput, MouseLogicalButton, NamedKey,
};

use crate::function::SharedCallback;

/// A labeled option for [RadioGroup](super::RadioGroup),
/// [SegmentedControl](super::SegmentedControl), or [Select](super::Select).
/// Strings (`&str`, `String`, `&String`, and `Cow<str>`) convert to enabled options.
/// Borrowed labels are copied. Owned strings move into the option.
///
/// ```
/// use matcha_better_tree_widgets::control::{ChoiceOption, RadioGroup, SegmentedControl, Select};
/// use std::borrow::Cow;
///
/// let radio = RadioGroup::new(["Small", "Large"], Some(0));
/// let menu = Select::new(["Small", "Large"].map(String::from)).selected(Some(0));
///
/// let names = vec![String::from("Small"), String::from("Large")];
/// let radio = RadioGroup::new(&names, None);
/// let segments = SegmentedControl::new(&names, 0);
/// let menu = Select::new(&names);
///
/// let menu = Select::new([Cow::Borrowed("Small"), Cow::Owned(String::from("Large"))]);
///
/// let options = ["Small".into(), ChoiceOption::new("Large").disabled(true)];
/// let menu = Select::new(options);
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChoiceOption {
    /// Label displayed by the control.
    pub label: String,
    /// Disables pointer and keyboard selection for this individual option.
    pub disabled: bool,
}

impl ChoiceOption {
    /// Creates an enabled [`ChoiceOption`] with `label`.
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

impl From<&str> for ChoiceOption {
    fn from(label: &str) -> Self {
        Self::new(label)
    }
}

impl From<&String> for ChoiceOption {
    fn from(label: &String) -> Self {
        Self::new(label)
    }
}

impl From<Cow<'_, str>> for ChoiceOption {
    fn from(label: Cow<'_, str>) -> Self {
        Self::new(label)
    }
}

impl From<String> for ChoiceOption {
    fn from(label: String) -> Self {
        Self::new(label)
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct ItemRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl ItemRect {
    #[inline]
    #[must_use]
    pub fn contains(self, pos: [f32; 2]) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && pos[0].is_finite()
            && pos[1].is_finite()
            && pos[0] >= self.x
            && pos[0] <= self.x + self.w
            && pos[1] >= self.y
            && pos[1] <= self.y + self.h
    }
}

#[derive(Clone)]
pub(super) enum Selection {
    Single {
        selected: Option<usize>,
        on_select: Option<SharedCallback<usize>>,
    },
    Multi {
        selected: Vec<usize>,
        on_change: Option<SharedCallback<Vec<usize>>>,
    },
}

impl Selection {
    #[must_use]
    pub fn is_selected(&self, index: usize) -> bool {
        match self {
            Self::Single { selected, .. } => *selected == Some(index),
            Self::Multi { selected, .. } => selected.binary_search(&index).is_ok(),
        }
    }

    #[must_use]
    fn first_selected(&self) -> Option<usize> {
        match self {
            Self::Single { selected, .. } => *selected,
            Self::Multi { selected, .. } => selected.first().copied(),
        }
    }

    #[must_use]
    fn value_eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Single { selected: a, .. }, Self::Single { selected: b, .. }) => a == b,
            (Self::Multi { selected: a, .. }, Self::Multi { selected: b, .. }) => a == b,
            _ => false,
        }
    }
}

impl fmt::Debug for Selection {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Single {
                selected,
                on_select,
            } => f
                .debug_struct("Single")
                .field("selected", selected)
                .field("has_on_select", &on_select.is_some())
                .finish(),
            Self::Multi {
                selected,
                on_change,
            } => f
                .debug_struct("Multi")
                .field("selected", selected)
                .field("has_on_change", &on_change.is_some())
                .finish(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum ChoiceKind {
    Radio,
    Segments,
    List,
}

// Keep per-item layout metadata in the same allocation as the disabled flags.
#[derive(PartialEq)]
pub(super) struct ChoiceItem<T> {
    pub disabled: bool,
    pub data: T,
}

pub(super) struct ChoiceState<T = ()> {
    items: Vec<ChoiceItem<T>>,
    selection: Selection,
    disabled: bool,
    hovered: Option<usize>,
    pressed: Option<usize>,
    active: Option<usize>,
    focus: Option<FocusReason>,
    keyboard_navigated: bool,
    space_pressed: bool,
}

impl<T: PartialEq> ChoiceState<T> {
    pub fn new(items: Vec<ChoiceItem<T>>, selection: Selection, disabled: bool) -> Self {
        let active = selection
            .first_selected()
            .filter(|&i| items.get(i).is_some_and(|item| !item.disabled));
        Self {
            items,
            selection,
            disabled,
            active,
            hovered: None,
            pressed: None,
            focus: None,
            keyboard_navigated: false,
            space_pressed: false,
        }
    }

    pub fn items(&self) -> &[ChoiceItem<T>] {
        &self.items
    }

    pub fn update(
        &mut self,
        items: Vec<ChoiceItem<T>>,
        selection: Selection,
        disabled: bool,
    ) -> bool {
        let changed = !self.selection.value_eq(&selection);
        let redraw = changed || self.disabled != disabled || self.items != items;
        self.items = items;
        self.disabled = disabled;
        self.selection = selection;
        if changed && let Selection::Single { selected, .. } = self.selection {
            self.active = selected;
        }
        self.active = self.active.filter(|&i| self.enabled(i));
        self.hovered = self.hovered.filter(|&i| self.enabled(i));
        self.pressed = self.pressed.filter(|&i| self.enabled(i));
        if disabled {
            self.space_pressed = false;
        }
        redraw
    }

    pub fn enabled(&self, i: usize) -> bool {
        !self.disabled && self.items.get(i).is_some_and(|item| !item.disabled)
    }

    fn enabled_indices(&self) -> impl DoubleEndedIterator<Item = usize> + '_ {
        let len = if self.disabled { 0 } else { self.items.len() };
        (0..len).filter(|&i| !self.items[i].disabled)
    }

    pub fn active(&self) -> Option<usize> {
        self.active
            .filter(|&i| self.enabled(i))
            .or_else(|| self.selection.first_selected().filter(|&i| self.enabled(i)))
            .or_else(|| self.enabled_indices().next())
    }

    pub fn selected(&self, i: usize) -> bool {
        self.selection.is_selected(i)
    }

    pub fn hovered(&self, i: usize) -> bool {
        self.hovered == Some(i)
    }

    pub fn pressed(&self, i: usize, active: Option<usize>) -> bool {
        self.pressed == Some(i) || (self.space_pressed && active == Some(i))
    }

    pub fn focus_visible(&self) -> bool {
        self.focus.is_some()
            && (self.focus == Some(FocusReason::Keyboard) || self.keyboard_navigated)
            && self.enabled_indices().next().is_some()
    }

    pub fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            focus: if self.enabled_indices().next().is_some() {
                FocusPolicy::TabStop
            } else {
                FocusPolicy::None
            },
            ..Default::default()
        }
    }

    pub fn cursor(
        &self,
        ray: MouseRay,
        hit: impl FnOnce([f32; 2]) -> Option<usize>,
    ) -> Option<CursorIcon> {
        if self.disabled {
            return None;
        }
        hit(ray.intersect_xy()?)
            .filter(|&i| self.enabled(i))
            .map(|_| CursorIcon::Pointer)
    }

    pub fn notify(&mut self, event: WidgetEvent) -> Dirty {
        let changed = match event {
            WidgetEvent::HoverChanged(presence) => {
                !presence.is_within() && self.hovered.take().is_some()
            }
            WidgetEvent::FocusChanged { presence, reason } => {
                let prev = self.focus_visible();
                self.focus = presence.is_direct().then_some(reason);
                if !presence.is_direct() || reason == FocusReason::Pointer {
                    self.keyboard_navigated = false;
                }
                if !presence.is_direct() {
                    self.space_pressed = false;
                }
                self.focus_visible() != prev
            }
            WidgetEvent::CaptureLost => self.pressed.take().is_some(),
            WidgetEvent::PressedChanged(_) | WidgetEvent::AppLifecycle(_) => false,
        };
        if changed {
            Dirty::RENDER
        } else {
            Dirty::empty()
        }
    }

    pub fn input(
        &mut self,
        kind: ChoiceKind,
        event: &DeviceEvent,
        hit: impl FnOnce([f32; 2]) -> Option<usize>,
    ) -> InputEffect {
        if self.disabled {
            return InputEffect::default();
        }
        match event.event() {
            DeviceEventData::MouseInput { event: mouse, .. } => {
                self.mouse(kind, *mouse, || event.mouse_position().and_then(hit))
            }
            DeviceEventData::Keyboard(key) => self.keyboard(kind, key),
            _ => InputEffect::default(),
        }
    }

    fn mouse(
        &mut self,
        kind: ChoiceKind,
        mouse: Option<MouseInput>,
        hit: impl FnOnce() -> Option<usize>,
    ) -> InputEffect {
        let target = |state: &Self| hit().filter(|&i| state.enabled(i));
        let mut effect = InputEffect::default();
        match mouse {
            Some(MouseInput::Click {
                click_state,
                button: MouseLogicalButton::Primary,
            }) => {
                match click_state {
                    ElementState::Pressed(_) => {
                        let target = target(self);
                        let Some(i) = target else { return effect };
                        if kind != ChoiceKind::Radio
                            || self.hovered != target
                            || self.pressed != target
                        {
                            effect.dirty = Dirty::RENDER;
                        }
                        self.hovered = Some(i);
                        self.pressed = Some(i);
                        self.active = Some(i);
                    }
                    ElementState::LongPressed(_) if self.pressed.is_none() => return effect,
                    ElementState::LongPressed(_) => {}
                    ElementState::Released(_) => {
                        let Some(i) = self.pressed.take() else {
                            return effect;
                        };
                        self.hovered = target(self);
                        if self.hovered == Some(i) {
                            self.activate(i);
                        }
                        effect.dirty = Dirty::RENDER;
                    }
                }
                effect.propagation = Propagation::Stop;
            }
            None | Some(MouseInput::Moved { .. }) => {
                let next = target(self);
                if self.hovered != next {
                    self.hovered = next;
                    effect.dirty = Dirty::RENDER;
                }
            }
            _ => {}
        }
        if self.pressed.is_some() {
            effect.capture = PointerCapture::Shared;
        }
        effect
    }

    fn activate(&mut self, target: usize) {
        self.active = Some(target);
        match &self.selection {
            Selection::Single {
                selected,
                on_select: Some(cb),
            } if *selected != Some(target) => cb(target),
            Selection::Multi {
                selected,
                on_change: Some(cb),
            } => {
                // Multi-selection is sorted and unique at construction.
                let mut next = selected.clone();
                match next.binary_search(&target) {
                    Ok(pos) => {
                        next.remove(pos);
                    }
                    Err(pos) => next.insert(pos, target),
                }
                cb(next);
            }
            _ => {}
        }
    }

    fn keyboard(&mut self, kind: ChoiceKind, key: &KeyInput) -> InputEffect {
        if self.focus.is_none() || super::has_command_modifier(key) {
            return InputEffect::default();
        }
        let Some(active) = self.active() else {
            return InputEffect::default();
        };
        let redraw = match (key.logical_key(), key.state()) {
            (Key::Named(NamedKey::Enter), ElementState::Pressed(_)) => {
                let changed = self.active != Some(active);
                if !key.is_repeat() {
                    self.activate(active);
                }
                changed && !key.is_repeat()
            }
            (Key::Named(named), ElementState::Pressed(_)) => {
                let Some(target) = self.navigation_target(kind, *named, active) else {
                    return InputEffect::default();
                };
                let changed = self.active != Some(target);
                let prev_ring = self.focus_visible();
                self.active = Some(target);
                self.keyboard_navigated = kind == ChoiceKind::List;
                if let Selection::Single {
                    selected,
                    on_select: Some(cb),
                } = &self.selection
                    && (*selected != Some(target) || active != target)
                {
                    cb(target);
                }
                changed || self.focus_visible() != prev_ring
            }
            (Key::Character(text), ElementState::Pressed(_)) if text == " " => {
                if key.is_repeat() && !self.space_pressed {
                    return InputEffect::default();
                }
                self.space_pressed = true;
                !key.is_repeat()
            }
            (Key::Character(text), ElementState::Released(_))
                if text == " " && self.space_pressed =>
            {
                self.space_pressed = false;
                self.activate(active);
                true
            }
            _ => return InputEffect::default(),
        };
        let dirty = if redraw {
            Dirty::RENDER
        } else {
            Dirty::empty()
        };
        InputEffect::stop(dirty, PointerCapture::None)
    }

    fn navigation_target(&self, kind: ChoiceKind, key: NamedKey, active: usize) -> Option<usize> {
        let forward = match key {
            NamedKey::Home => return self.enabled_indices().next(),
            NamedKey::End => return self.enabled_indices().next_back(),
            NamedKey::ArrowUp if kind != ChoiceKind::Segments => false,
            NamedKey::ArrowDown if kind != ChoiceKind::Segments => true,
            NamedKey::ArrowLeft if kind != ChoiceKind::List => false,
            NamedKey::ArrowRight if kind != ChoiceKind::List => true,
            _ => return None,
        };
        let adjacent = if forward {
            (active + 1..self.items.len()).find(|&i| self.enabled(i))
        } else {
            (0..active).rfind(|&i| self.enabled(i))
        };
        adjacent.or_else(|| {
            if kind == ChoiceKind::List {
                Some(active)
            } else if forward {
                self.enabled_indices().next()
            } else {
                self.enabled_indices().next_back()
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::ChoiceOption;
    use std::borrow::Cow;

    #[test]
    fn strings_create_enabled_options() {
        let from_str: ChoiceOption = "Alpha".into();
        assert_eq!(from_str, ChoiceOption::new("Alpha"));
        assert!(!from_str.disabled);

        let from_string: ChoiceOption = String::from("Beta").into();
        assert_eq!(from_string, ChoiceOption::new("Beta"));

        let label = String::from("Beta");
        assert_eq!(ChoiceOption::from(&label), from_string);
        assert_eq!(ChoiceOption::from(Cow::Borrowed("Beta")), from_string);
        assert_eq!(ChoiceOption::from(Cow::Owned(label)), from_string);

        let disabled = ChoiceOption::new("Gamma").disabled(true);
        assert!(disabled.disabled);
    }
}
