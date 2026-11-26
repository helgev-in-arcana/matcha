//! Pairs the retained Tree with OS windows and persistent application services.

use matcha_window::event::device_event::{
    DeviceEvent, DeviceEventData, MouseInput, mouse_input::ScrollDelta,
};
use matcha_window::event::window_event::WindowEvent;
use matcha_window::window::{Window as OsWindow, WindowError, WindowId};
use nalgebra::{Matrix4, Vector3};
use render_interface::Scene;
use web_time::Instant;

use super::window_manager::{WindowManager, normalize_scale_factor, window_scale_factor};
use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::pass::input::{
    InputState, input_subtree, sync_pointer_subtree, window_focus_gained_subtree,
    window_focus_lost_subtree,
};
use crate::pass::layout::layout_subtree;
use crate::pass::poll::{PollSummary, poll_subtree};
use crate::pass::render::{RenderError, render_subtree};
use crate::services::{PlatformState, SharedServices};
use crate::tree::Tree;
use crate::tree::reconcile::host::ReconcileHost;
use crate::widget::{InputResult, UpdateResult, View};
use crate::window::config::{WindowConfig, WindowSpec};

#[derive(Default)]
pub(crate) struct WindowedUi {
    tree: Tree,
    windows: WindowManager,
    shared: SharedServices,
}

struct WindowedReconcile<'a> {
    windows: &'a mut WindowManager,
    shared: &'a mut SharedServices,
    scope_stack: Vec<WindowId>,
    open_window: &'a mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    first_error: Option<WindowError>,
}

impl ReconcileHost for WindowedReconcile<'_> {
    fn widget_context(&mut self, env: FrameEnv) -> Context<'_> {
        if let Some(&id) = self.scope_stack.last() {
            let (platform, input) = self
                .windows
                .entry_mut(id)
                .expect("active window scope must be registered")
                .platform_and_input_mut();
            Context::new(env, Some(platform), self.shared)
                .with_focus_slot(Some(input.pending_focus_mut()))
        } else {
            Context::new(env, None, self.shared)
        }
    }

    fn enter_window(
        &mut self,
        node: NodeId,
        spec: WindowSpec<'_>,
        frame_time: Instant,
    ) -> Option<FrameEnv> {
        if let Some(entry) = self.windows.entry_for_node_mut(node) {
            spec.config.apply_updates(entry.window());
            entry.window().request_redraw();
            entry.set_close_handler(spec.on_close_requested.clone());
            let id = entry.window().id();
            let env = entry.frame_env(frame_time);
            self.scope_stack.push(id);
            return Some(env);
        }

        match (self.open_window)(spec.config) {
            Ok(window) => {
                window.request_redraw();
                let id = self
                    .windows
                    .register(node, window, spec.on_close_requested.clone());
                let env = self
                    .windows
                    .entry_mut(id)
                    .expect("newly registered window")
                    .frame_env(frame_time);
                self.scope_stack.push(id);
                Some(env)
            }
            Err(error) => {
                self.first_error.get_or_insert(error);
                None
            }
        }
    }

    fn leave_window(&mut self) {
        let popped = self.scope_stack.pop();
        debug_assert!(popped.is_some());
    }

    fn remove_window(&mut self, node: NodeId) {
        self.windows.remove_node(node);
    }
}

impl WindowedUi {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn try_update<V: View>(
        &mut self,
        view: &V,
        frame_time: Instant,
        open_window: &mut dyn FnMut(&WindowConfig) -> Result<OsWindow, WindowError>,
    ) -> Result<(), WindowError> {
        let mut host = WindowedReconcile {
            windows: &mut self.windows,
            shared: &mut self.shared,
            scope_stack: Vec::new(),
            open_window,
            first_error: None,
        };
        let env = FrameEnv::default().with_frame_time(frame_time);
        self.tree.reconcile_with(view, env, false, &mut host);
        host.first_error.map_or(Ok(()), Err)
    }

    pub fn clear(&mut self) {
        self.tree.clear_with(|id| self.windows.remove_node(id));
    }

    pub fn window_ids(&self) -> Vec<WindowId> {
        self.windows.ids()
    }

    pub fn window(&self, id: WindowId) -> Option<&OsWindow> {
        self.windows.window(id)
    }

    pub fn live_windows_mut(
        &mut self,
    ) -> impl Iterator<Item = (&mut OsWindow, &mut PlatformState)> {
        self.windows.live_windows_mut()
    }

    pub fn sync_window_platform(&mut self, id: WindowId) {
        self.windows.sync_to_window(id);
    }

    /// Deliver a native window event. Unknown/deleted windows are ignored. Metric notifications
    /// request a redraw immediately and are coalesced until the next poll or direct window pass.
    pub fn window_event(&mut self, id: WindowId, event: &WindowEvent) -> Option<UpdateResult> {
        let entry = self.windows.entry_mut(id)?;
        let node_id = entry.node();
        let flags = match event {
            WindowEvent::CloseRequested => {
                entry.close_requested();
                return Some(UpdateResult::empty());
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if entry.check_viewport_changed() {
                    entry.note_env_change(EnvMask::VIEWPORT_SIZE);
                    UpdateResult::LAYOUT | UpdateResult::RENDER
                } else {
                    UpdateResult::empty()
                }
            }
            WindowEvent::Resized { .. } => {
                entry.note_env_change(EnvMask::VIEWPORT_SIZE);
                UpdateResult::LAYOUT | UpdateResult::RENDER
            }
            WindowEvent::Theme(_) => {
                entry.window().request_redraw();
                self.tree
                    .invalidate_caches_from(node_id, UpdateResult::RENDER);
                return Some(UpdateResult::RENDER);
            }
            WindowEvent::Focus(false) => {
                let flags = self
                    .window_focus_lost(id, Instant::now())
                    .unwrap_or_default();
                if !flags.is_empty()
                    && let Some(window) = self.windows.window(id)
                {
                    window.request_redraw();
                }
                self.windows.sync_to_window(id);
                return Some(flags);
            }
            WindowEvent::Focus(true) => {
                let flags = self
                    .window_focus_gained(id, Instant::now())
                    .unwrap_or_default();
                if !flags.is_empty()
                    && let Some(window) = self.windows.window(id)
                {
                    window.request_redraw();
                }
                self.windows.sync_to_window(id);
                return Some(flags);
            }
            _ => return Some(UpdateResult::empty()),
        };
        entry.window().request_redraw();
        Some(flags)
    }

    /// Release the destroyed OS window. The next declaration supplies fresh creation settings.
    pub fn window_destroyed(&mut self, id: WindowId) -> bool {
        let Some(node_id) = self.windows.unregister(id) else {
            return false;
        };
        self.tree
            .invalidate_caches_from(node_id, UpdateResult::LAYOUT | UpdateResult::RENDER);
        true
    }

    /// Explicit environment invalidation, e.g. when a target/device change requires new drawing.
    /// Surface recreation alone does not imply CPU Draw definitions became invalid.
    /// Releases selected CPU cache values in this window, excluding nested windows.
    #[cfg(test)]
    pub fn invalidate_window_caches(&mut self, id: WindowId, flags: UpdateResult) -> bool {
        let Some(entry) = self.windows.entry_mut(id) else {
            return false;
        };
        let node_id = entry.node();
        entry.window().request_redraw();
        self.tree.invalidate_caches_from(node_id, flags);
        true
    }

    /// Poll one window's content before its measurement/layout/rendering passes.
    /// Nested native windows are polled separately.
    pub fn poll_window(&mut self, id: WindowId, frame_time: Instant) -> Option<PollSummary> {
        let entry = self.windows.entry_mut(id)?;
        let content = self.tree.window_content(entry.node());
        let (env, changed, platform, input) = entry.prepare_pass(frame_time);
        let mut summary = poll_subtree(
            &mut self.tree,
            content,
            env,
            changed,
            platform,
            &mut self.shared,
            input.pending_focus_mut(),
        );
        if changed.contains(EnvMask::VIEWPORT_SIZE)
            && self.tree.is_subtree_resized(content, env.bounds())
        {
            summary.update |= UpdateResult::LAYOUT;
        }
        Some(summary)
    }

    /// Lay out one native window's content in its own viewport, independently of parent placement.
    pub fn layout_window(&mut self, id: WindowId, frame_time: Instant) -> bool {
        let Some((content, env, platform, _)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return false;
        };
        layout_subtree(
            &mut self.tree,
            content,
            env.bounds(),
            env,
            platform,
            &mut self.shared,
        );
        true
    }

    /// Build only this window's Scene. Nested native windows have separate passes.
    pub fn render_window(
        &mut self,
        id: WindowId,
        frame_time: Instant,
    ) -> Result<Option<Scene>, RenderError> {
        let Some((content, env, platform, _)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return Ok(None);
        };
        if self.tree.is_subtree_resized(content, env.bounds()) {
            return Err(RenderError::LayoutRequired);
        }
        render_subtree(&mut self.tree, content, env, platform, &mut self.shared).map(Some)
    }

    /// Dispatch input inside one native window; bubbling ends at its content root.
    pub fn input_window(
        &mut self,
        id: WindowId,
        event: &DeviceEvent,
        frame_time: Instant,
    ) -> InputResult {
        let Some(scale_factor) = self.windows.window(id).map(window_scale_factor) else {
            return InputResult::default();
        };
        let logical_event = scale_device_event_to_logical(event, scale_factor);
        let Some((content, env, platform, input)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return InputResult::default();
        };
        input_subtree(
            &mut self.tree,
            content,
            &logical_event,
            env,
            platform,
            &mut self.shared,
            input,
        )
    }

    /// Re-synchronize pointer hover/capture/cursor state after layout or tree changes.
    pub fn sync_pointer_window(&mut self, id: WindowId, frame_time: Instant) -> UpdateResult {
        let Some((content, env, platform, input)) =
            prepare_window_pass(&mut self.windows, &mut self.tree, id, frame_time)
        else {
            return UpdateResult::empty();
        };
        sync_pointer_subtree(
            &mut self.tree,
            content,
            env,
            platform,
            &mut self.shared,
            input,
        )
    }

    /// Release captures, active/hover state, and cursor when a window loses focus.
    pub fn window_focus_lost(&mut self, id: WindowId, frame_time: Instant) -> Option<UpdateResult> {
        let entry = self.windows.entry_mut(id)?;
        let content = self.tree.window_content(entry.node());
        let env = entry.frame_env(frame_time);
        let (platform, input) = entry.platform_and_input_mut();
        Some(window_focus_lost_subtree(
            &mut self.tree,
            content,
            env,
            platform,
            &mut self.shared,
            input,
        ))
    }

    /// Restore retained logical focus when a window regains focus.
    pub fn window_focus_gained(
        &mut self,
        id: WindowId,
        frame_time: Instant,
    ) -> Option<UpdateResult> {
        let entry = self.windows.entry_mut(id)?;
        let content = self.tree.window_content(entry.node());
        let env = entry.frame_env(frame_time);
        let (platform, input) = entry.platform_and_input_mut();
        Some(window_focus_gained_subtree(
            &mut self.tree,
            content,
            env,
            platform,
            &mut self.shared,
            input,
        ))
    }

    pub fn has_pending_focus(&mut self, id: WindowId) -> bool {
        self.windows
            .entry_mut(id)
            .is_some_and(|entry| entry.platform_and_input_mut().1.has_pending_focus())
    }

    #[cfg(test)]
    pub fn tree(&self) -> &Tree {
        &self.tree
    }

    #[cfg(test)]
    pub fn tree_mut(&mut self) -> &mut Tree {
        &mut self.tree
    }

    #[cfg(test)]
    pub fn windows(&self) -> &WindowManager {
        &self.windows
    }

    #[cfg(test)]
    pub fn windows_mut(&mut self) -> &mut WindowManager {
        &mut self.windows
    }

    #[cfg(test)]
    pub fn shared_services_mut(&mut self) -> &mut SharedServices {
        &mut self.shared
    }

    #[cfg(test)]
    pub fn measure_window_node(
        &mut self,
        id: WindowId,
        node: NodeId,
        constraints: crate::metrics::Constraints,
        frame_time: Instant,
    ) -> crate::metrics::Measured {
        let entry = self.windows.entry_mut(id).expect("registered window");
        let env = entry.frame_env(frame_time);
        let platform = entry.platform_mut();
        crate::pass::layout::measure_subtree(
            &mut self.tree,
            node,
            constraints,
            env,
            platform,
            &mut self.shared,
        )
    }
}

pub(crate) fn scale_device_event_to_logical(event: &DeviceEvent, scale_factor: f64) -> DeviceEvent {
    let scale = normalize_scale_factor(scale_factor) as f32;
    if scale == 1.0 {
        return event.clone();
    }
    let inv_scale = 1.0 / scale;
    let scale_point = |[x, y]: [f32; 2]| [x * inv_scale, y * inv_scale];
    let scaled_event = event.transform(Matrix4::new_nonuniform_scaling(&Vector3::new(
        scale, scale, 1.0,
    )));
    match event.event() {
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
                MouseInput::Scroll { delta } => MouseInput::Scroll {
                    delta: scale_point(delta),
                },
                MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta(delta),
                } => MouseInput::ScrollRaw {
                    delta: ScrollDelta::PixelDelta(scale_point(delta)),
                },
                other => other,
            });
            scaled_event.with_custom_relative(DeviceEventData::MouseInput {
                dragging_from_primary: dragging_from_primary.map(scale_point),
                dragging_from_secondary: dragging_from_secondary.map(scale_point),
                dragging_from_middle: dragging_from_middle.map(scale_point),
                event: scaled_mouse_input,
            })
        }
        _ => scaled_event,
    }
}

fn prepare_window_pass<'a>(
    windows: &'a mut WindowManager,
    tree: &mut Tree,
    id: WindowId,
    frame_time: Instant,
) -> Option<(NodeId, FrameEnv, &'a mut PlatformState, &'a mut InputState)> {
    let entry = windows.entry_mut(id)?;
    let content = tree.window_content(entry.node());
    let (env, changed, platform, input) = entry.prepare_pass(frame_time);
    if !changed.is_empty() {
        tree.apply_env_changes_subtree(content, changed);
    }
    Some((content, env, platform, input))
}

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_window::event::device_event::{
        DeviceEventState, ElementState, mouse_input::PhysicalMouseButton,
    };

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
                    delta: [12.0, -24.0]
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
