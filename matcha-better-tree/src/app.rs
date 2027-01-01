//! Drive the root tree and each native window on independent schedules.

use std::time::Duration;

use gpu_utils::gpu::Gpu;
use matcha_window::adapter::{ControlFlow, EventLoop, EventLoopProxy};
use matcha_window::application::Application;
use matcha_window::event::{device_event::DeviceEvent, window_event::WindowEvent};
use matcha_window::window::{Window as OsWindow, WindowId};
pub use plain_renderer::{PlainRendererConfig, UnsupportedSampleCount};
use web_time::Instant;

use crate::shared::Shared;
use crate::widget::{AppLifecycle, NextPoll, View};
use crate::window::config::WindowConfig;
pub use redraw::RedrawHandle;

mod presentation;
pub(crate) mod redraw;
pub(crate) mod runtime;
mod schedule;
pub(crate) mod window_manager;
pub(crate) mod window_ui;

use presentation::Presentation;
use redraw::RedrawQueue;
use runtime::Runtime;
use schedule::PollSchedule;
use window_ui::WindowedUi;

/// Retry interval for transient window creation and frame failures.
const RETRY_DELAY: Duration = Duration::from_millis(100);

enum Dispatch {
    UiCommand,
    CreateSurface,
}

/// Retained UI, window schedules and presentation resources for one event loop.
/// After frame acquisition, the window's viewport, scale, time and inherited
/// values stay fixed through presentation. Changes apply to the next frame.
/// Device input uses the last successfully presented viewport, scale and inherited
/// values at each window boundary, with the current event time. Once a new frame
/// starts mutating the tree, input waits for successful presentation.
pub struct App<V> {
    root: Option<V>,
    ui: WindowedUi,
    request: Option<Shared<RedrawQueue>>,
    presentation: Presentation,
    active_schedule: Option<PollSchedule>,
    runtime: Shared<Runtime>,
}

impl<V: View> App<V> {
    /// Start directly from any root view, including a window or a component.
    ///
    /// ```no_run
    /// # use gpu_utils::gpu::Gpu;
    /// # use matcha_better_tree::{app::App, widget::View, window::Window};
    /// # fn start<V: View>(view: V, gpu: Gpu) {
    /// let app = App::new(Window::new(view), gpu);
    /// # }
    /// ```
    pub fn new(view: V, gpu: Gpu) -> Self {
        Self::with_renderer_config(view, gpu, PlainRendererConfig::default())
            .expect("default renderer config")
    }

    /// Validate the renderer configuration before opening any window.
    /// All windows share one renderer and inherit these settings unless
    /// overridden with [`crate::window::Window::with_renderer_config`].
    ///
    /// ```no_run
    /// # use gpu_utils::gpu::Gpu;
    /// # use matcha_better_tree::{app::{App, PlainRendererConfig}, widget::View};
    /// # fn start<V: View>(view: V, gpu: Gpu) {
    /// let config = PlainRendererConfig { sample_count: 4, depth_test: true };
    /// let result = App::with_renderer_config(view, gpu, config);
    /// # }
    /// ```
    pub fn with_renderer_config(
        view: V,
        gpu: Gpu,
        config: PlainRendererConfig,
    ) -> Result<Self, UnsupportedSampleCount> {
        let ui = WindowedUi::with_renderer_config(config);
        let runtime = ui.runtime();
        Ok(Self {
            root: Some(view),
            ui,
            runtime,
            request: None,
            presentation: Presentation::new(gpu, config)?,
            active_schedule: None,
        })
    }

    fn lifecycle(&mut self, event: AppLifecycle) {
        let now = Instant::now();
        self.runtime.with_context(|| self.ui.lifecycle(event, now));
    }

    fn finish_windows(&mut self, event_loop: &impl EventLoop, now: Instant) {
        let presentation = &self.presentation;
        let (redraw, err) = self.ui.flush_windows_with_renderer(
            now,
            |config| presentation.resolve_renderer(config),
            &mut |config: &WindowConfig| {
                OsWindow::new(
                    &config.to_inner_config(presentation.surface_config().clone()),
                    event_loop,
                )
            },
        );
        if let Some(err) = err {
            log::error!("Mounting window: {err}");
        }
        if let Some(schedule) = &mut self.active_schedule {
            schedule.retain_live(|id| self.ui.window(id).is_some());
        }
        self.ui.request_redraws(redraw);
    }

    fn poll_root(&mut self, now: Instant) {
        if let Some(schedule) = &mut self.active_schedule {
            schedule.root = self
                .runtime
                .with_context(|| self.ui.poll_root(now))
                .next_poll;
        }
    }

    fn dispatch(&mut self, event_loop: &impl EventLoop, source: Dispatch) {
        let create = matches!(source, Dispatch::CreateSurface);
        let resuming = self.active_schedule.is_none();
        if create {
            self.active_schedule.get_or_insert_default();
        } else if resuming {
            // Keep commands queued while there are no surfaces.
            return;
        }
        let Some(request) = &self.request else { return };
        let pending = request.take_pending().unwrap_or_default();
        let root = self.ui.queue_redraws(pending.nodes) || resuming;
        if create {
            self.ui.queue_unattached_windows();
        }
        if root {
            self.poll_root(Instant::now());
        }
        if root || create || pending.windows {
            self.finish_windows(event_loop, Instant::now());
        } else {
            // A widget wake only needs the owning windows, even with many live windows.
            let redraw = self.ui.take_redraws();
            self.ui.request_redraws(redraw);
        }
        self.set_poll_control_flow(event_loop);
    }

    fn poll_ready(&mut self, event_loop: &impl EventLoop, now: Instant) {
        let Some(schedule) = &mut self.active_schedule else {
            return;
        };
        self.ui.request_redraws(schedule.take_ready_windows(now));
        let root_due = schedule.root.is_due(now);
        if root_due {
            self.poll_root(now);
        }
        if root_due || self.ui.window_retry().is_due(now) {
            self.finish_windows(event_loop, now);
        }
        self.set_poll_control_flow(event_loop);
    }

    fn set_poll_control_flow(&self, event_loop: &impl EventLoop) {
        let flow = self
            .active_schedule
            .as_ref()
            .map_or(ControlFlow::Wait, |schedule| {
                schedule.control_flow().merge(self.ui.window_retry().into())
            });
        event_loop.set_control_flow(flow);
    }

    fn render_at(&mut self, id: WindowId, now: Instant) {
        let Some(schedule) = &mut self.active_schedule else {
            return;
        };
        let Some(window) = self.ui.drawable(id) else {
            return;
        };
        let retry = NextPoll::WaitUntil(now + RETRY_DELAY);
        let frame = self.presentation.acquire(window).unwrap_or_else(|err| {
            log::error!("Acquiring frame: {err}");
            None
        });
        let Some(frame) = frame else {
            // A transient timeout must not strand pending declarations or messages.
            schedule.record(id, retry);
            return;
        };
        let Some(env) = self.ui.begin_frame(id, now) else {
            return;
        };
        let summary = self
            .runtime
            .with_context(|| self.ui.poll_frame(id, &env))
            .unwrap_or_default();
        schedule.retain_live(|id| self.ui.window(id).is_some());
        if self.ui.has_pending_windows(now)
            && let Some(request) = &self.request
        {
            request.windows();
        }
        self.ui.layout_frame(id, &env);
        let rendered = match self.ui.render_frame(id, &env) {
            Ok(Some(scene)) => scene,
            Ok(None) => return,
            Err(err) => {
                log::error!("Building scene: {err}");
                schedule.record(id, retry);
                return;
            }
        };
        let Some((window, history)) = self.ui.presentation_target(id) else {
            return;
        };
        if let Err(err) = self
            .presentation
            .present(window, history, frame, &rendered.scene, &env)
        {
            log::error!("Presenting frame: {err}");
            schedule.record(id, retry);
            return;
        }
        schedule.record(id, summary.next_poll.merge(rendered.next_animation));
        self.ui.end_frame(id, env);
        // Hover changes may request another frame, never loop back into this one.
        let _ = self.ui.sync_input_state_window(id, now);
    }
}

impl<V: View> Application for App<V> {
    type Command = ();

    fn init(&mut self, proxy: Box<dyn EventLoopProxy<Self>>, _: &impl EventLoop) {
        let request = RedrawQueue::with_proxy(proxy);
        self.ui.set_redraw_queue(Some(Shared::downgrade(&request)));
        self.request = Some(request);
        if let Some(view) = self.root.take() {
            let now = Instant::now();
            self.runtime.with_context(|| {
                self.ui.declare(&view, now);
            });
        }
    }

    fn resumed(&mut self, _: &impl EventLoop) {
        self.lifecycle(AppLifecycle::Resumed);
    }

    fn create_surface(&mut self, event_loop: &impl EventLoop) {
        self.dispatch(event_loop, Dispatch::CreateSurface);
        self.ui.sync_all_platforms();
    }

    fn destroy_surface(&mut self, event_loop: &impl EventLoop) {
        self.active_schedule = None;
        self.set_poll_control_flow(event_loop);
        self.ui.destroy_surfaces();
    }

    fn suspended(&mut self, _: &impl EventLoop) {
        self.lifecycle(AppLifecycle::Suspended);
    }

    fn exiting(&mut self, event_loop: &impl EventLoop) {
        self.request = None;
        self.ui.set_redraw_queue(None);
        self.active_schedule = None;
        self.set_poll_control_flow(event_loop);
        self.lifecycle(AppLifecycle::Exiting);
        self.ui.clear();
    }

    fn render(&mut self, id: WindowId) {
        self.render_at(id, Instant::now());
    }

    fn window_event(&mut self, _: &impl EventLoop, id: WindowId, event: WindowEvent) {
        if matches!(
            event,
            WindowEvent::Resized { .. } | WindowEvent::ScaleFactorChanged { .. }
        ) && let Some(window) = self.ui.window(id)
        {
            self.presentation.reconfigure_surface(window);
        }
        self.ui.window_event(id, &event);
    }

    fn window_destroyed(&mut self, event_loop: &impl EventLoop, id: WindowId) {
        if let Some(schedule) = &mut self.active_schedule {
            schedule.remove(id);
        }
        let was_declared = self.ui.window_destroyed(id);
        // Reopen on the next dispatch, after any queued declaration changes.
        if was_declared
            && !event_loop.exiting()
            && let Some(request) = &self.request
        {
            request.windows();
        }
        self.set_poll_control_flow(event_loop);
    }

    fn device_event(&mut self, _: &impl EventLoop, id: WindowId, event: DeviceEvent) {
        if self.active_schedule.is_none() || !self.ui.has_frame(id) {
            return;
        }
        let _ = self.ui.input_window(id, &event, Instant::now());
    }

    fn ui_command(&mut self, event_loop: &impl EventLoop, (): ()) {
        self.dispatch(event_loop, Dispatch::UiCommand);
    }

    fn poll(&mut self, event_loop: &impl EventLoop) {
        self.poll_ready(event_loop, Instant::now());
    }

    fn resume_time_reached(
        &mut self,
        event_loop: &impl EventLoop,
        _start: Instant,
        _requested_resume: Instant,
    ) {
        self.poll_ready(event_loop, Instant::now());
    }

    fn wait_cancelled(
        &mut self,
        event_loop: &impl EventLoop,
        _start: Instant,
        _requested_resume: Option<Instant>,
    ) {
        self.poll_ready(event_loop, Instant::now());
    }

    fn about_to_wait(&mut self, event_loop: &impl EventLoop) {
        self.set_poll_control_flow(event_loop);
    }
}

#[cfg(test)]
mod tests;
