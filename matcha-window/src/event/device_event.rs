// Internal implementation modules — not part of the public API.
// Types that consumers need are re-exported below via `pub use`.
mod button_state;
mod element_state;
mod ime;
mod key_input;
mod key_state;
pub mod mouse_input;
mod mouse_ray;
mod mouse_state;

use std::path::PathBuf;

use button_state::ButtonState;
use mouse_state::MouseState; // internal use only — not re-exported

// ----------------------------------------------------------------------------
// Public API re-exports
// ----------------------------------------------------------------------------
pub use element_state::ElementState;
pub use ime::ImeEvent;
pub use key_input::{Code, Key, KeyInput, Location, Modifiers, NamedKey};
pub use key_state::KeyboardState;
pub use mouse_input::{MouseInput, MouseLogicalButton, ScrollUnit};
pub use mouse_ray::MouseRay;
/// Configuration for the mouse state machine.
/// Pass to [`DeviceEventState::new`] to customise combo / long-press timings.
pub use mouse_state::{MousePrimaryButton, MouseStateConfig};

// ----------------------------------------------------------------------------
// DeviceEventState
// ----------------------------------------------------------------------------

/// Stateful processor for device input events.
///
/// All methods accept platform-agnostic custom types only; the caller
/// (e.g. `winit_interface`) is responsible for mapping platform types before calling.
#[derive(Debug)]
pub struct DeviceEventState {
    mouse: MouseState,
    keyboard: KeyboardState,
}

impl DeviceEventState {
    /// Creates a `DeviceEventState` with a custom mouse configuration.
    ///
    /// Returns `None` when the configuration is invalid
    /// (i.e. `combo_duration > long_press_duration`).
    pub fn new(config: MouseStateConfig) -> Option<Self> {
        Some(Self {
            mouse: config.init()?,
            keyboard: KeyboardState::new(),
        })
    }

    /// Returns the primary mouse button setting (needed by callers to map physical buttons).
    pub fn mouse_primary_button(&self) -> MousePrimaryButton {
        self.mouse.primary_button()
    }

    /// Returns the pixels-per-line scroll conversion factor (needed by callers to convert
    /// `LineDelta` scroll events).
    pub fn pixel_per_line(&self) -> f32 {
        self.mouse.pixel_per_line()
    }
}

impl Default for DeviceEventState {
    fn default() -> Self {
        Self::new(MouseStateConfig::default())
            .expect("default DeviceEventState config is always valid")
    }
}

impl DeviceEventState {
    /// Process a stateless input event and return a stateful output event.
    pub fn process(&mut self, event: DeviceEvent) -> Option<DeviceEvent> {
        let input_data = event.relative;
        let updated_data = match input_data {
            DeviceEventData::MouseInput {
                event: Some(mouse_input),
                ..
            } => match mouse_input {
                MouseInput::Moved { position } => self.mouse.cursor_moved(position),
                MouseInput::Entered => self.mouse.cursor_entered(),
                MouseInput::Left => self.mouse.cursor_left(),
                MouseInput::ScrollRaw { delta } => {
                    let (pixels, unit) = match delta {
                        crate::event::device_event::mouse_input::ScrollDelta::LineDelta(x, y) => (
                            [
                                x * self.mouse.pixel_per_line(),
                                y * self.mouse.pixel_per_line(),
                            ],
                            ScrollUnit::Line,
                        ),
                        crate::event::device_event::mouse_input::ScrollDelta::PixelDelta(pos) => {
                            (pos, ScrollUnit::Pixel)
                        }
                    };
                    self.mouse.mouse_wheel(pixels, unit)
                }
                MouseInput::ButtonInput { state, button } => {
                    let logical = self.mouse.map_logical_button(button)?;
                    match state {
                        ElementState::Pressed(_) => self.mouse.button_pressed(logical)?,
                        ElementState::Released(_) | ElementState::LongPressed(_) => {
                            self.mouse.button_released(logical)?
                        }
                    }
                }
                _ => return None,
            },
            DeviceEventData::Keyboard(mut key_input) => {
                self.keyboard.keyboard_input(&mut key_input)?
            }
            DeviceEventData::ModifiersChanged(modifiers) => {
                self.keyboard.modifiers_changed(modifiers);
                DeviceEventData::ModifiersChanged(modifiers)
            }
            // IME needs no state machine of its own: the platform IME already
            // tracks the composition, and each event is self-contained.
            DeviceEventData::Ime(ime_event) => DeviceEventData::Ime(ime_event),
            DeviceEventData::FileDrop { path_buf } => DeviceEventData::FileDrop { path_buf },
            DeviceEventData::FileHover { path_buf } => DeviceEventData::FileHover { path_buf },
            DeviceEventData::FileHoverCancelled => DeviceEventData::FileHoverCancelled,
            _ => return None,
        };

        Some(DeviceEvent::from_viewport(
            updated_data,
            self.mouse.position(),
        ))
    }

    /// Detect long presses for all mouse buttons.
    /// Should be called on every frame/poll cycle.
    pub fn long_pressing_detection(&mut self) -> Vec<DeviceEvent> {
        self.mouse
            .long_pressing_detection()
            .into_iter()
            .map(|data| DeviceEvent::from_viewport(data, self.mouse.position()))
            .collect()
    }
}

// ----------------------------------------------------------------------------
// DeviceEvent
// ----------------------------------------------------------------------------

/// A processed input event with context (mouse position, transform, etc.).
#[derive(Debug, Clone, PartialEq)]
pub struct DeviceEvent {
    // raw event data
    raw: DeviceEventData,
    // current mouse viewport position
    mouse_viewport_position: [f32; 2],
    mouse_ray: Option<MouseRay>,
    // Keep the 3D origins through intervening widgets whose XY plane the ray misses.
    drag_rays: [Option<MouseRay>; 3],
    relative: DeviceEventData,
}

impl DeviceEvent {
    pub fn stateless(data: DeviceEventData) -> Self {
        Self::from_viewport(data, [0.0, 0.0])
    }

    fn from_viewport(data: DeviceEventData, position: [f32; 2]) -> Self {
        Self {
            raw: data.clone(),
            mouse_viewport_position: position,
            mouse_ray: Some(MouseRay::from_screen(position)),
            drag_rays: data
                .drag_points()
                .map(|point| point.map(MouseRay::from_screen)),
            relative: data,
        }
    }

    /// Apply a child widget's affine transform to produce a new event in that widget's
    /// local coordinate space.
    pub fn transform(&self, child_affine: nalgebra::Matrix4<f32>) -> Self {
        self.to_local(child_affine.try_inverse().as_ref())
    }

    /// Enter a child using its cached parent-to-local affine. A singular placement
    /// has no inverse and yields an event without local pointer geometry.
    pub fn to_local(&self, parent_to_local: Option<&nalgebra::Matrix4<f32>>) -> Self {
        self.map_mouse_rays(|ray| ray.transformed(parent_to_local?))
    }

    /// Map the current and drag-start rays together, preserving the raw viewport
    /// coordinates and recomputing the relative drag points on the new XY plane.
    pub fn map_mouse_rays(&self, map: impl Fn(MouseRay) -> Option<MouseRay>) -> Self {
        let mut child = self.clone();
        child.mouse_ray = self.mouse_ray.and_then(&map);
        child.drag_rays = self.drag_rays.map(|ray| ray.and_then(&map));
        if let DeviceEventData::MouseInput {
            dragging_from_primary,
            dragging_from_secondary,
            dragging_from_middle,
            ..
        } = &mut child.relative
        {
            [
                *dragging_from_primary,
                *dragging_from_secondary,
                *dragging_from_middle,
            ] = child
                .drag_rays
                .map(|ray| ray.and_then(|ray| ray.intersect_xy()));
        }
        child
    }

    /// Override the relative event data. New 2D drag anchors start at z=0
    /// along local +Z; unmodified anchors keep their original rays.
    pub fn with_custom_relative(mut self, relative: DeviceEventData) -> Self {
        let previous = self.relative.drag_points();
        let points = relative.drag_points();
        for (i, ray) in self.drag_rays.iter_mut().enumerate() {
            if points[i] != previous[i] || !matches!(relative, DeviceEventData::MouseInput { .. }) {
                *ray = points[i].map(MouseRay::from_screen);
            }
        }
        self.relative = relative;
        self
    }
}

/// Getters
impl DeviceEvent {
    /// The mouse ray in local coordinates, or `None` after a singular transform.
    pub fn mouse_ray(&self) -> Option<MouseRay> {
        self.mouse_ray
    }

    /// The mouse ray's forward intersection with the receiving widget's XY plane.
    pub fn mouse_position(&self) -> Option<[f32; 2]> {
        self.mouse_ray?.intersect_xy()
    }

    /// Returns the raw (untransformed) event data.
    pub fn raw_event(&self) -> &DeviceEventData {
        &self.raw
    }

    /// Returns the mouse viewport position in the original screen space.
    pub fn mouse_viewport_position(&self) -> [f32; 2] {
        self.mouse_viewport_position
    }

    /// The delivered payload. Drag origins intersect this widget's XY plane.
    /// Low-level move and wheel subevents retain the host's position or delta
    /// (logical window units in better-tree); use `mouse_position()` or `mouse_ray()`
    /// for the current pointer in widget coordinates.
    pub fn event(&self) -> &DeviceEventData {
        &self.relative
    }
}

// Mouse click convenience methods
impl DeviceEvent {
    pub fn on_click<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Pressed(count),
                        button: MouseLogicalButton::Primary,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_click_counted<F, R>(&self, count: u32, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Pressed(c),
                        button: MouseLogicalButton::Primary,
                    }),
                ..
            } if *c == count => Some(f()),
            _ => None,
        }
    }

    pub fn on_long_press<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::LongPressed(count),
                        button: MouseLogicalButton::Primary,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_click_released<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Released(count),
                        button: MouseLogicalButton::Primary,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_secondary_click<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Pressed(count),
                        button: MouseLogicalButton::Secondary,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_secondary_click_counted<F, R>(&self, count: u32, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Pressed(c),
                        button: MouseLogicalButton::Secondary,
                    }),
                ..
            } if *c == count => Some(f()),
            _ => None,
        }
    }

    pub fn on_secondary_long_press<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::LongPressed(count),
                        button: MouseLogicalButton::Secondary,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_secondary_click_released<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Released(count),
                        button: MouseLogicalButton::Secondary,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_middle_click<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(u32) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event:
                    Some(MouseInput::Click {
                        click_state: ElementState::Pressed(count),
                        button: MouseLogicalButton::Middle,
                    }),
                ..
            } => Some(f(*count)),
            _ => None,
        }
    }

    pub fn on_mouse_button_event<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&MouseInput) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event: Some(mouse_event),
                ..
            } => Some(f(mouse_event)),
            _ => None,
        }
    }
}

// Mouse cursor / scroll / drag convenience methods
impl DeviceEvent {
    pub fn on_mouse_enter<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event: Some(MouseInput::Entered),
                ..
            } => Some(f()),
            _ => None,
        }
    }

    pub fn on_mouse_leave<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce() -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event: Some(MouseInput::Left),
                ..
            } => Some(f()),
            _ => None,
        }
    }

    pub fn on_scroll<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce([f32; 2]) -> R,
    {
        match &self.relative {
            DeviceEventData::MouseInput {
                event: Some(MouseInput::Scroll { delta, .. }),
                ..
            } => Some(f(*delta)),
            _ => None,
        }
    }

    /// The first active drag's starting ray in the receiving coordinate system.
    /// Buttons take priority in primary, secondary, then middle order.
    pub fn drag_start_ray(&self) -> Option<(MouseRay, MouseLogicalButton)> {
        let buttons = [
            MouseLogicalButton::Primary,
            MouseLogicalButton::Secondary,
            MouseLogicalButton::Middle,
        ];
        self.drag_rays
            .into_iter()
            .zip(buttons)
            .find_map(|(ray, button)| ray.map(|ray| (ray, button)))
    }

    /// Run `f` with the drag's starting point on the receiving widget's XY plane.
    pub fn on_drag<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce([f32; 2], MouseLogicalButton) -> R,
    {
        let (ray, button) = self.drag_start_ray()?;
        Some(f(ray.intersect_xy()?, button))
    }
}

// Keyboard convenience methods
impl DeviceEvent {
    pub fn on_key_down<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&KeyInput) -> R,
    {
        match &self.relative {
            DeviceEventData::Keyboard(key_input) => {
                if let ElementState::Pressed(_) = key_input.state() {
                    Some(f(key_input))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    pub fn on_key_up<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&KeyInput) -> R,
    {
        match &self.relative {
            DeviceEventData::Keyboard(key_input) => {
                if let ElementState::Released(_) = key_input.state() {
                    Some(f(key_input))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

// IME convenience methods
impl DeviceEvent {
    /// Run `f` if this is an IME event.
    pub fn on_ime<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&ImeEvent) -> R,
    {
        match &self.relative {
            DeviceEventData::Ime(ime_event) => Some(f(ime_event)),
            _ => None,
        }
    }
}

// File drag and drop convenience methods
impl DeviceEvent {
    pub fn on_file_drop<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&PathBuf) -> R,
    {
        match &self.relative {
            DeviceEventData::FileDrop { path_buf } => Some(f(path_buf)),
            _ => None,
        }
    }

    pub fn on_file_hover<F, R>(&self, f: F) -> Option<R>
    where
        F: FnOnce(&PathBuf) -> R,
    {
        match &self.relative {
            DeviceEventData::FileHover { path_buf } => Some(f(path_buf)),
            _ => None,
        }
    }
}

// ----------------------------------------------------------------------------
// DeviceEventData
// ----------------------------------------------------------------------------

/// The concrete payload of a device event.
///
/// Note: Window-level events (close request, resize, focus, theme, …) are handled
/// separately by [`crate::event::window_event::WindowEvent`].
#[derive(Debug, Clone, PartialEq)]
pub enum DeviceEventData {
    FileDrop {
        path_buf: PathBuf,
    },
    FileHover {
        path_buf: PathBuf,
    },
    FileHoverCancelled,
    Keyboard(KeyInput),
    ModifiersChanged(Modifiers),
    /// One step of an IME composition session. Delivered to the focused
    /// widget; carries no backend types (see [`ImeEvent`]).
    Ime(ImeEvent),
    MouseInput {
        dragging_from_primary: Option<[f32; 2]>,
        dragging_from_secondary: Option<[f32; 2]>,
        dragging_from_middle: Option<[f32; 2]>,
        event: Option<MouseInput>,
    },
    /// Not implemented yet.
    Touch,
}

impl DeviceEventData {
    fn drag_points(&self) -> [Option<[f32; 2]>; 3] {
        match self {
            Self::MouseInput {
                dragging_from_primary,
                dragging_from_secondary,
                dragging_from_middle,
                ..
            } => [
                *dragging_from_primary,
                *dragging_from_secondary,
                *dragging_from_middle,
            ],
            _ => [None; 3],
        }
    }
}
