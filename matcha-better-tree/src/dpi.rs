//! Logical-to-physical DPI scaling helpers shared across windowing, input, and rendering.

use matcha_window::event::device_event::{
    DeviceEvent, DeviceEventData, MouseInput, mouse_input::ScrollDelta,
};
use matcha_window::window::Window as OsWindow;
use nalgebra::{Matrix4, Vector3};

use crate::metrics::ScreenRect;

pub fn normalize_scale_factor(scale_factor: f64) -> f64 {
    if scale_factor.is_finite() && scale_factor > 0.0 {
        scale_factor
    } else {
        1.0
    }
}

pub fn window_scale_factor(window: &OsWindow) -> f64 {
    normalize_scale_factor(window.dpi())
}

pub fn logical_size_from_physical(physical_size: [u32; 2], scale_factor: f64) -> [f32; 2] {
    let scale = normalize_scale_factor(scale_factor);
    physical_size.map(|pixels| (f64::from(pixels) / scale) as f32)
}

pub fn scale_ime_cursor_area(area: ScreenRect, scale_factor: f64) -> ScreenRect {
    let scale = normalize_scale_factor(scale_factor) as f32;
    ScreenRect {
        position: area.position.map(|v| v * scale),
        size: area.size.map(|v| v * scale),
    }
}

pub fn scale_device_event_to_logical(event: &DeviceEvent, scale_factor: f64) -> DeviceEvent {
    let scale = normalize_scale_factor(scale_factor) as f32;
    if scale == 1.0 {
        return event.clone();
    }
    let inv_scale = 1.0 / scale;
    let scale_point = |[x, y]: [f32; 2]| [x * inv_scale, y * inv_scale];
    let physical_to_logical =
        Matrix4::new_nonuniform_scaling(&Vector3::new(inv_scale, inv_scale, 1.0));
    let scaled_event = event.to_local(Some(&physical_to_logical));
    match *scaled_event.event() {
        DeviceEventData::MouseInput {
            dragging_from_primary,
            dragging_from_secondary,
            dragging_from_middle,
            event: mouse_input,
        } => {
            let scaled_mouse_input = mouse_input.map(|input| match input {
                MouseInput::Moved { position } => MouseInput::Moved {
                    position: scale_point(position),
                },
                MouseInput::Scroll { delta, unit } => MouseInput::Scroll {
                    delta: scale_point(delta),
                    unit,
                },
                MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta(delta),
                } => MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta(scale_point(delta)),
                },
                other => other,
            });
            scaled_event.with_custom_relative(DeviceEventData::MouseInput {
                dragging_from_primary,
                dragging_from_secondary,
                dragging_from_middle,
                event: scaled_mouse_input,
            })
        }
        _ => scaled_event,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_window::event::device_event::{
        DeviceEventState, ElementState, MouseLogicalButton, ScrollUnit,
        mouse_input::PhysicalMouseButton,
    };

    #[test]
    fn scale_normalization_and_logical_size_conversion_handle_valid_and_invalid_scales() {
        assert_eq!(normalize_scale_factor(1.0), 1.0);
        assert_eq!(normalize_scale_factor(1.5), 1.5);
        assert_eq!(normalize_scale_factor(2.0), 2.0);
        for invalid in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(normalize_scale_factor(invalid), 1.0);
            assert_eq!(
                logical_size_from_physical([100, 80], invalid),
                [100.0, 80.0]
            );
        }
        assert_eq!(logical_size_from_physical([300, 150], 1.5), [200.0, 100.0]);
        assert_eq!(logical_size_from_physical([800, 600], 2.0), [400.0, 300.0]);
    }

    fn moved_event(x: f32, y: f32) -> DeviceEvent {
        let mut state = DeviceEventState::default();
        state
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved { position: [x, y] }),
            }))
            .expect("processed mouse move")
    }

    #[test]
    fn scale_device_event_to_logical_scales_viewport_transforms_and_mouse_payloads() {
        let mut state = DeviceEventState::default();
        let _ = state.process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved {
                position: [100.0, 50.0],
            }),
        }));
        let _ = state.process(DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ButtonInput {
                state: ElementState::Pressed(0),
                button: PhysicalMouseButton::Left,
            }),
        }));
        let dragged = state
            .process(DeviceEvent::stateless(DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [300.0, 200.0],
                }),
            }))
            .expect("processed drag move");

        let logical = scale_device_event_to_logical(&dragged, 2.0);
        assert_eq!(logical.mouse_viewport_position(), [300.0, 200.0]);
        assert_eq!(logical.mouse_position(), Some([150.0, 100.0]));
        let child = logical.transform(Matrix4::new_translation(&Vector3::new(10.0, 20.0, 0.0)));
        assert_eq!(child.mouse_position(), Some([140.0, 80.0]));
        assert_eq!(
            logical.event(),
            &DeviceEventData::MouseInput {
                dragging_from_primary: Some([50.0, 25.0]),
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: None,
            }
        );
        let fractional = scale_device_event_to_logical(&dragged, 1.25)
            .transform(Matrix4::new_translation(&Vector3::new(10.0, 20.0, 0.0)));
        assert_eq!(fractional.mouse_position(), Some([230.0, 140.0]));
        assert_eq!(
            fractional.on_drag(|origin, button| (origin, button)),
            Some(([70.0, 20.0], MouseLogicalButton::Primary)),
        );

        let moved = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Moved {
                position: [300.0, 200.0],
            }),
        });
        let logical_moved = scale_device_event_to_logical(&moved, 2.0);
        assert_eq!(
            logical_moved.event(),
            &DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Moved {
                    position: [150.0, 100.0],
                }),
            }
        );

        let scrolled = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: Some([40.0, 80.0]),
            dragging_from_secondary: Some([20.0, 10.0]),
            dragging_from_middle: Some([8.0, 12.0]),
            event: Some(MouseInput::Scroll {
                delta: [24.0, -48.0],
                unit: ScrollUnit::Pixel,
            }),
        });
        let logical_scroll = scale_device_event_to_logical(&scrolled, 2.0);
        assert_eq!(
            logical_scroll.event(),
            &DeviceEventData::MouseInput {
                dragging_from_primary: Some([20.0, 40.0]),
                dragging_from_secondary: Some([10.0, 5.0]),
                dragging_from_middle: Some([4.0, 6.0]),
                event: Some(MouseInput::Scroll {
                    delta: [12.0, -24.0],
                    unit: ScrollUnit::Pixel,
                }),
            }
        );

        let scrolled_line = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::Scroll {
                delta: [24.0, -48.0],
                unit: ScrollUnit::Line,
            }),
        });
        let logical_scroll_line = scale_device_event_to_logical(&scrolled_line, 2.0);
        assert_eq!(
            logical_scroll_line.event(),
            &DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::Scroll {
                    delta: [12.0, -24.0],
                    unit: ScrollUnit::Line,
                }),
            }
        );

        let raw_scroll = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw {
                delta: ScrollDelta::PixelDelta([15.0, 30.0]),
            }),
        });
        let logical_raw_scroll = scale_device_event_to_logical(&raw_scroll, 1.5);
        assert_eq!(
            logical_raw_scroll.event(),
            &DeviceEventData::MouseInput {
                dragging_from_primary: None,
                dragging_from_secondary: None,
                dragging_from_middle: None,
                event: Some(MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta([10.0, 20.0]),
                }),
            }
        );

        let line_scroll = DeviceEvent::stateless(DeviceEventData::MouseInput {
            dragging_from_primary: None,
            dragging_from_secondary: None,
            dragging_from_middle: None,
            event: Some(MouseInput::ScrollRaw {
                delta: ScrollDelta::LineDelta(1.0, -2.0),
            }),
        });
        assert_eq!(
            scale_device_event_to_logical(&line_scroll, 2.0).event(),
            line_scroll.event()
        );

        let unchanged = moved_event(42.0, 24.0);
        assert_eq!(
            scale_device_event_to_logical(&unchanged, 0.0).mouse_position(),
            Some([42.0, 24.0])
        );
    }
}
