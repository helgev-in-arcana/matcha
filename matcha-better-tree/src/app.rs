//! Drive the root tree and each native window on independent schedules.

use std::collections::HashSet;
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

/// Retry interval when surface acquisition, scene assembly, or presentation fails transiently.
const FRAME_RETRY_DELAY: Duration = Duration::from_millis(100);

/// Retained UI, window schedules and presentation resources for one event loop.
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
    ///
    /// ```no_run
    /// # use gpu_utils::gpu::Gpu;
    /// # use matcha_better_tree::{app::{App, PlainRendererConfig}, widget::View};
    /// # fn start<V: View>(view: V, gpu: Gpu) {
    /// let config = PlainRendererConfig { sample_count: 4 };
    /// let result = App::with_renderer_config(view, gpu, config);
    /// # }
    /// ```
    pub fn with_renderer_config(
        view: V,
        gpu: Gpu,
        config: PlainRendererConfig,
    ) -> Result<Self, UnsupportedSampleCount> {
        let ui = WindowedUi::new();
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

    fn finish_windows(
        &mut self,
        event_loop: &impl EventLoop,
        all: bool,
        mut redraw: HashSet<WindowId>,
    ) {
        let presentation = &self.presentation;
        let (changed, err) = self.ui.flush_windows(&mut |config: &WindowConfig| {
            OsWindow::new(
                &config.to_inner_config(presentation.surface_config().clone()),
                event_loop,
            )
        });
        if let Some(err) = err {
            log::error!("Mounting window: {err}");
        }
        redraw.extend(changed);
        if let Some(schedule) = &mut self.active_schedule {
            schedule.retain_live(|id| self.ui.window(id).is_some());
        }
        self.ui.for_each_window_mut(|window| {
            if !all && !redraw.contains(&window.id()) {
                return;
            }
            match presentation.attach(window) {
                Ok(new) if new || redraw.contains(&window.id()) => window.request_redraw(),
                Err(err) => log::error!("Attaching surface: {err}"),
                _ => {}
            }
        });
    }

    fn dispatch(&mut self, event_loop: &impl EventLoop, create: bool, resuming: bool) {
        let Some(request) = &self.request else { return };
        let Some(schedule) = &mut self.active_schedule else {
            return;
        };
        let pending = request.take_pending();
        let mut redraw = HashSet::new();
        let mut root = resuming;
        for node in pending.nodes {
            match self.ui.owner(node) {
                Some(Some(id)) => {
                    redraw.insert(id);
                }
                Some(None) => root = true,
                None => {}
            }
        }
        if root {
            let now = Instant::now();
            let next_poll = self
                .runtime
                .with_context(|| self.ui.poll_root(now))
                .next_poll;
            schedule.record_root(next_poll);
        }
        if root || create || pending.windows {
            self.finish_windows(event_loop, create, redraw);
        } else {
            // A widget wake only needs the owning windows, even with many live windows.
            for id in redraw {
                if let Some(window) = self.ui.window(id) {
                    window.request_redraw();
                }
            }
        }
        self.set_poll_control_flow(event_loop);
    }

    fn poll_ready(&mut self, event_loop: &impl EventLoop, now: Instant) {
        let Some(schedule) = &mut self.active_schedule else {
            return;
        };
        for id in schedule.ready_windows(now) {
            schedule.remove(id);
            if let Some(window) = self.ui.window(id) {
                window.request_redraw();
            }
        }
        if schedule.is_root_due(now) {
            let next_poll = self
                .runtime
                .with_context(|| self.ui.poll_root(now))
                .next_poll;
            schedule.record_root(next_poll);
            self.finish_windows(event_loop, false, HashSet::new());
        }
        self.set_poll_control_flow(event_loop);
    }

    fn set_poll_control_flow(&self, event_loop: &impl EventLoop) {
        event_loop.set_control_flow(
            self.active_schedule
                .as_ref()
                .map_or(ControlFlow::Wait, PollSchedule::control_flow),
        );
    }

    fn render_at(&mut self, id: WindowId, now: Instant) {
        let Some(schedule) = &mut self.active_schedule else {
            return;
        };
        let Some(window) = self.ui.drawable(id) else {
            return;
        };
        let retry = NextPoll::WaitUntil(now + FRAME_RETRY_DELAY);
        let frame = self.presentation.acquire(window).unwrap_or_else(|err| {
            log::error!("Acquiring frame: {err}");
            None
        });
        let Some(frame) = frame else {
            // A transient timeout must not strand pending declarations or messages.
            schedule.record(id, retry);
            return;
        };
        self.ui.begin_frame(id);
        let summary = self
            .runtime
            .with_context(|| self.ui.poll_window(id, now))
            .unwrap_or_default();
        schedule.record(id, summary.next_poll);
        schedule.retain_live(|id| self.ui.window(id).is_some());
        if self.ui.has_pending_windows()
            && let Some(request) = &self.request
        {
            request.windows();
        }
        self.ui.layout_window(id, now);
        let scene = match self.ui.render_window(id, now) {
            Ok(Some(scene)) => scene,
            Ok(None) => return,
            Err(err) => {
                log::error!("Building scene: {err}");
                schedule.record(id, retry);
                return;
            }
        };
        let Some(window) = self.ui.window(id) else {
            return;
        };
        if let Err(err) = self.presentation.present(window, frame, &scene) {
            log::error!("Presenting frame: {err}");
            schedule.record(id, retry);
            return;
        }
        self.ui.end_frame(id);
        // Hover changes may request another frame, never loop back into this one.
        let sync = self.ui.sync_input_state_window(id, now);
        self.ui.finish_window_update(id, sync);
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
        let now = Instant::now();
        self.runtime.with_context(|| {
            self.ui.lifecycle(AppLifecycle::Resumed, now);
        });
    }

    fn create_surface(&mut self, event_loop: &impl EventLoop) {
        let resuming = self.active_schedule.is_none();
        self.active_schedule.get_or_insert_default();
        self.dispatch(event_loop, true, resuming);
        self.ui.sync_all_platforms();
    }

    fn destroy_surface(&mut self, event_loop: &impl EventLoop) {
        self.active_schedule = None;
        self.set_poll_control_flow(event_loop);
        self.ui.for_each_window_mut(OsWindow::destroy_surface);
    }

    fn suspended(&mut self, _: &impl EventLoop) {
        let now = Instant::now();
        self.runtime.with_context(|| {
            self.ui.lifecycle(AppLifecycle::Suspended, now);
        });
    }

    fn exiting(&mut self, event_loop: &impl EventLoop) {
        self.request = None;
        self.ui.set_redraw_queue(None);
        self.active_schedule = None;
        self.set_poll_control_flow(event_loop);
        let now = Instant::now();
        self.runtime.with_context(|| {
            self.ui.lifecycle(AppLifecycle::Exiting, now);
        });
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
        let now = Instant::now();
        let result = self.ui.input_window(id, &event, now);
        self.ui.finish_window_update(id, result.dirty);
    }

    fn ui_command(&mut self, event_loop: &impl EventLoop, (): ()) {
        self.dispatch(event_loop, false, false);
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
