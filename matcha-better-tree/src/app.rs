//! A matcha-window application driving one model and its declared native windows.

use gpu_utils::gpu::Gpu;
use matcha_window::adapter::{ControlFlow, EventLoop, EventLoopProxy};
use matcha_window::application::Application;
use matcha_window::event::{device_event::DeviceEvent, window_event::WindowEvent};
use matcha_window::window::{Window as OsWindow, WindowId};
pub use plain_renderer::{PlainRendererConfig, UnsupportedSampleCount};
use web_time::Instant;

use crate::widget::lifecycle::Dirty;
use crate::window::config::WindowConfig;

pub mod model;
mod presentation;
mod runtime;
mod schedule;
pub(crate) mod window_manager;
pub(crate) mod window_ui;

use model::{Model, ModelContext, Shared, ViewRequest};
use presentation::Presentation;
use runtime::Runtime;
use schedule::PollSchedule;
use window_ui::WindowedUi;

/// Owns the model, its retained widgets and window resources for a window event loop.
pub struct App<M> {
    model: M,
    ui: WindowedUi,
    request: Option<Shared<ViewRequest>>,
    presentation: Presentation,
    /// Present while the host allows surfaces and widget polling.
    active_schedule: Option<PollSchedule>,
    runtime: Runtime,
}

impl<M: Model + utils::MaybeSendSync + 'static> App<M> {
    /// Pass the app to [`matcha_window::adapter::Adapter::new`]. The first view
    /// is evaluated when the event loop permits window and surface creation.
    ///
    /// Starting the native winit backend:
    /// ```no_run
    /// # use gpu_utils::gpu::{Gpu, GpuDescriptor};
    /// # use matcha_better_tree::app::{App, model::Model};
    /// # use matcha_window::adapter::Adapter;
    /// # #[cfg(all(feature = "winit", not(all(target_arch = "wasm32", target_os = "unknown"))))]
    /// # async fn start<M: Model + utils::MaybeSendSync + 'static>(model: M) -> Result<(), Box<dyn std::error::Error>> {
    /// let gpu = Gpu::new(GpuDescriptor::standard()).await?;
    /// Adapter::new(App::new(model, gpu)).run()?;
    /// # Ok(())
    /// # }
    /// ```
    ///
    /// # Panics
    /// On native targets, panics if the Tokio runtime cannot be created.
    pub fn new(model: M, gpu: Gpu) -> Self {
        Self::with_renderer_config(model, gpu, PlainRendererConfig::default())
            .expect("the default renderer uses one sample per pixel")
    }

    /// Uses the supplied configuration for the renderer shared by all app windows.
    /// The configuration is validated against `gpu` before the app opens any windows.
    ///
    /// ```no_run
    /// # use gpu_utils::gpu::Gpu;
    /// # use matcha_better_tree::app::{App, PlainRendererConfig, UnsupportedSampleCount, model::Model};
    /// # fn start<M: Model + utils::MaybeSendSync + 'static>(model: M, gpu: Gpu) -> Result<App<M>, UnsupportedSampleCount> {
    /// let config = PlainRendererConfig { sample_count: 4 };
    /// App::with_renderer_config(model, gpu, config)
    /// # }
    /// ```
    pub fn with_renderer_config(
        model: M,
        gpu: Gpu,
        config: PlainRendererConfig,
    ) -> Result<Self, UnsupportedSampleCount> {
        Ok(Self {
            model,
            ui: WindowedUi::new(),
            request: None,
            presentation: Presentation::new(gpu, config)?,
            active_schedule: None,
            runtime: Runtime::new(),
        })
    }

    fn with_model_context(&mut self, callback: impl FnOnce(&mut M, &ModelContext<'_>)) {
        let ctx = ModelContext::new(&self.runtime, self.request.as_ref());
        self.runtime
            .with_context(|| callback(&mut self.model, &ctx));
    }

    fn update_view(&mut self, event_loop: &impl EventLoop, resuming: bool) -> bool {
        let Some(request) = &self.request else {
            return false;
        };
        // Consume before evaluating: a request from the view schedules another iteration.
        if !request.take_pending() && !resuming {
            return false;
        }
        let ctx = ModelContext::new(&self.runtime, Some(request));
        let view = self.runtime.with_context(|| self.model.view(&ctx));
        let surface_config = self.presentation.surface_config();
        let mut open = |declaration: &WindowConfig| {
            let config = declaration.to_inner_config(surface_config.clone());
            OsWindow::new(&config, event_loop)
        };
        if let Err(error) = self.ui.try_update(&view, Instant::now(), &mut open) {
            log::error!("Mounting window: {error}");
        }
        if let Some(schedule) = &mut self.active_schedule {
            schedule.retain_live(|id| self.ui.window(id).is_some());
        }
        // A declaration can start an animation even if the OS has not delivered a redraw yet.
        // Re-evaluating every live window also discards requests from replaced widgets.
        let poll_time = Instant::now();
        for id in self.ui.window_ids() {
            let _ = self.poll_window(id, poll_time);
        }
        true
    }

    fn poll_window(&mut self, id: WindowId, now: Instant) -> Dirty {
        let result = self.ui.poll_window(id, now).unwrap_or_default();
        if let Some(schedule) = &mut self.active_schedule {
            schedule.record(id, result.next_poll);
        }
        result.dirty
    }

    fn poll_ready(&mut self, event_loop: &impl EventLoop, now: Instant) {
        let Some(schedule) = &self.active_schedule else {
            return;
        };
        // Consume at most one full traversal per window in this callback. Requests returned
        // during it, including already-due times, belong to the next event-loop iteration.
        let ready = schedule.ready_windows(now);
        for id in ready {
            let update = self.poll_window(id, now);
            self.ui.finish_window_update(id, now, update);
        }
        self.set_poll_control_flow(event_loop);
    }

    fn set_poll_control_flow(&self, event_loop: &impl EventLoop) {
        let flow = self
            .active_schedule
            .as_ref()
            .map_or(ControlFlow::Wait, PollSchedule::control_flow);
        event_loop.set_control_flow(flow);
    }

    fn attach_surfaces(&mut self, view_updated: bool) {
        let presentation = &self.presentation;
        self.ui.for_each_window_mut(|window| {
            let needs_redraw = presentation.attach(window).unwrap_or_else(|error| {
                log::error!("Attaching surface for {:?}: {error}", window.id());
                false
            });
            // Reconciliation can change paint order without invalidating any local draw.
            if view_updated || needs_redraw {
                window.request_redraw();
            }
        });
        self.ui.sync_all_platforms();
    }
}

impl<M: Model + utils::MaybeSendSync + 'static> Application for App<M> {
    type Command = ();

    fn init(&mut self, proxy: Box<dyn EventLoopProxy<Self>>, _: &impl EventLoop) {
        self.request = Some(ViewRequest::new(proxy));
        self.with_model_context(M::init);
    }

    fn resumed(&mut self, _: &impl EventLoop) {
        self.with_model_context(M::resumed);
    }

    fn create_surface(&mut self, event_loop: &impl EventLoop) {
        let resuming = self.active_schedule.is_none();
        self.active_schedule.get_or_insert_default();
        // On resume the OS can accept mounts again, including ones that failed on an earlier pass.
        let view_updated = self.update_view(event_loop, resuming);
        self.attach_surfaces(view_updated);
    }

    fn destroy_surface(&mut self, event_loop: &impl EventLoop) {
        self.active_schedule = None;
        self.set_poll_control_flow(event_loop);
        self.ui.for_each_window_mut(OsWindow::destroy_surface);
    }

    fn suspended(&mut self, _: &impl EventLoop) {
        self.with_model_context(M::suspended);
    }

    fn exiting(&mut self, event_loop: &impl EventLoop) {
        self.request = None;
        self.active_schedule = None;
        self.set_poll_control_flow(event_loop);
        self.with_model_context(M::exiting);
        self.ui.clear();
    }

    fn render(&mut self, id: WindowId) {
        if self.active_schedule.is_none() {
            return;
        }
        let now = Instant::now();
        let _ = self.poll_window(id, now);
        self.ui.layout_window(id, now);
        let sync_update = self.ui.sync_input_state_window(id, now);
        if sync_update.contains(Dirty::LAYOUT) {
            self.ui.layout_window(id, now);
        }
        match self.ui.render_window(id, now) {
            Ok(Some(scene)) => {
                if let Some(window) = self.ui.window(id)
                    && let Err(error) = self.presentation.present(window, &scene)
                {
                    log::error!("Rendering window {id:?}: {error}");
                }
            }
            Ok(None) => {}
            Err(error) => log::error!("Rendering window {id:?}: {error}"),
        }
        self.ui.sync_window_platform(id);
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
        // Re-read the model before reopening an externally destroyed window:
        // it may already have received a message asking to remove the declaration.
        if was_declared
            && !event_loop.exiting()
            && let Some(request) = &self.request
        {
            request.request();
        }
        self.set_poll_control_flow(event_loop);
    }

    fn device_event(&mut self, _: &impl EventLoop, id: WindowId, event: DeviceEvent) {
        if self.active_schedule.is_none() {
            return;
        }
        let now = Instant::now();
        let polled_update = self.poll_window(id, now);
        // The hit path depends on the latest reconciliation and native viewport.
        self.ui.layout_window(id, now);
        let result = self.ui.input_window(id, &event, now);
        // Input may start a delayed animation before it changes any layout or drawing.
        let update = polled_update | result.dirty | self.poll_window(id, now);
        self.ui.finish_window_update(id, now, update);
    }

    fn ui_command(&mut self, event_loop: &impl EventLoop, (): ()) {
        // During suspension the pending request is consumed by the next create_surface.
        if self.active_schedule.is_some() && self.update_view(event_loop, false) {
            self.attach_surfaces(true);
        }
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
