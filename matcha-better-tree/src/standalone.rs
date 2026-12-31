//! Caller-driven UI for a single host.

use matcha_window::window::{CursorIcon, Window};
use render_interface::{DepthRange, Scene};

use crate::app::redraw::RedrawQueue;
use crate::env::{EnvMask, FrameEnv};
use crate::layer::{DepthLoad, Layer};
use crate::metrics::{Bounds, ScreenRect};
use crate::pass::poll::PollSummary;
use crate::pass::render::{RenderError, RenderedFrame};
use crate::pass::{input, layout, poll, render};
use crate::services::{Services, SharedServices};
use crate::shared::Shared;
use crate::tree::Tree;
use crate::tree::reconcile::host::ReconcileHost;
use crate::widget::{AppLifecycle, DeviceEvent, Dirty, InputEffect, View};

/// A retained UI with its own input state, clipboard, and typed resources.
///
/// Keep one instance per host across frames. Use [App](crate::app::App) for
/// declarations that open native windows. The caller chooses when to update,
/// poll, lay out, render, and synchronize input state.
/// The host invalidates affected caches with [clear_caches](Self::clear_caches)
/// when the viewport changes or a cached result depends on a new frame time.
///
/// ```
/// use matcha_better_tree::{StandaloneUi, env::FrameEnv, metrics::Bounds, widget::View};
/// use matcha_better_tree::pass::render::RenderError;
///
/// fn frame(ui: &mut StandaloneUi, view: &impl View, env: FrameEnv) -> Result<(), RenderError> {
///     ui.update(view, env);
///     let work = ui.poll(env);
///     let [width, height] = env.viewport_size;
///     ui.layout(Bounds::xy(width, height), env);
///     let frame = ui.render_frame(env)?;
///     // Submit `scene`, then refresh hover/focus/cursor/IME for the presented frame.
///     let sync_dirty = ui.sync_input_state(env);
///     let needs_another_frame = !sync_dirty.is_empty() || ui.take_redraw_requested();
///     let next = work.next_poll.merge(frame.next_animation);
///     let _ = (frame.scene, next, needs_another_frame);
///     Ok(())
/// }
/// ```
///
/// A panic in a widget callback can leave reconciliation incomplete. Discard
/// the UI if the host catches such a panic.
pub struct StandaloneUi {
    cameras: Option<Box<StandaloneCameras>>,
    // FrameEnv can omit the viewport. Even a portal root has layout bounds.
    layout_size: [f32; 2],
    depth: crate::layer::DepthSettings,
    pub(crate) tree: Tree,
    pub(crate) services: Services,
    redraw: Shared<RedrawQueue>,
}

#[derive(Default)]
struct StandaloneCameras {
    settings: crate::layer::CameraSettings,
    prepared: Option<std::sync::Arc<crate::layer::Cameras>>,
}

impl Default for StandaloneUi {
    fn default() -> Self {
        Self::new()
    }
}

impl StandaloneUi {
    pub fn new() -> Self {
        let redraw = RedrawQueue::detached();
        let mut services = Services::default();
        services
            .shared
            .set_redraw_queue(Some(Shared::downgrade(&redraw)));
        Self {
            tree: Tree::new(),
            cameras: None,
            layout_size: [0.; 2],
            depth: Default::default(),
            services,
            redraw,
        }
    }

    /// Match the host renderer's depth test setting (off by default).
    pub fn with_depth_test(mut self, enabled: bool) -> Self {
        self.depth_settings().test = enabled;
        self
    }

    fn depth_settings(&mut self) -> &mut crate::layer::DepthSettings {
        if let Some(cameras) = &mut self.cameras {
            cameras.prepared = None;
        }
        &mut self.depth
    }

    fn camera_settings(&mut self) -> &mut crate::layer::CameraSettings {
        let cameras = self.cameras.get_or_insert_with(Default::default);
        cameras.prepared = None;
        &mut cameras.settings
    }

    fn viewport(&self, frame: FrameEnv) -> [f32; 2] {
        if frame.viewport_size == [0.; 2] {
            self.layout_size
        } else {
            frame.viewport_size
        }
    }

    fn window_env(&mut self, frame: FrameEnv) -> crate::pass::WindowEnv {
        let viewport = self.viewport(frame);
        let cameras = self.cameras.as_mut().and_then(|state| {
            if state
                .prepared
                .as_ref()
                .is_none_or(|c| c.get(Layer::Default).transform.viewport() != viewport)
            {
                state.prepared =
                    crate::layer::Cameras::resolve(Some(&state.settings), viewport, self.depth);
            }
            state.prepared.clone()
        });
        crate::pass::WindowEnv {
            depth: self.depth,
            cameras,
            ..frame.into()
        }
    }

    /// Common camera for the window and all layers without an override.
    /// Perspective requires a strictly positive depth range.
    pub fn with_camera(mut self, camera: render_interface::Camera) -> Self {
        self.camera_settings().default = crate::layer::WindowCamera::Fixed(camera);
        self
    }

    /// Override a layer's camera and its camera-space clipping interval.
    /// Default sets the common camera. Different adjacent cameras or ranges
    /// require DepthLoad::Clear. Invalid combinations panic at frame setup.
    pub fn with_layer_camera(
        mut self,
        layer: Layer,
        camera: render_interface::Camera,
        range: DepthRange,
    ) -> Self {
        let cameras = self.camera_settings();
        match layer {
            Layer::Default => {
                cameras.default = crate::layer::WindowCamera::Fixed(camera);
                self.depth.range = range;
            }
            Layer::Background => cameras.background = Some((camera, range)),
            Layer::Overlay => cameras.overlay = Some((camera, range)),
        }
        self
    }

    /// Request a camera-space scene range and use it for input unless overridden.
    /// Defaults to -10000..=10000 logical pixels. Requires finite near < far
    /// and finite extent. PlainRenderer clips even with depth testing off.
    pub fn with_depth_range(mut self, near: f32, far: f32) -> Self {
        self.depth_settings().range = DepthRange::new(near, far);
        self
    }

    /// Override the pointer interval independently of rendering, in either
    /// depth mode. Requires finite near < far and finite extent.
    pub fn with_hit_test_depth_range(mut self, near: f32, far: f32) -> Self {
        self.depth_settings().hit_range = Some(DepthRange::new(near, far));
        self
    }

    /// Select whether this layer inherits depth. Defaults to clear. Background
    /// always starts clear.
    pub fn with_layer_depth(mut self, layer: Layer, load: DepthLoad) -> Self {
        self.depth_settings().set_load(layer, load);
        self
    }

    /// Returns whether any widget or component requested a redraw since the last check,
    /// clearing the pending flag.
    pub fn take_redraw_requested(&self) -> bool {
        self.redraw.take_pending().is_some()
    }

    /// Deliver an application lifecycle transition to all live widgets in the tree.
    /// Focus requests are queued for the next input pass or [`Self::sync_input_state`].
    pub fn lifecycle(&mut self, event: AppLifecycle, env: FrameEnv) {
        self.tree.lifecycle(event, &mut self.services, |host, _| {
            host.widget_context(env)
        });
    }

    /// Reconcile the root and its descendants, retaining matching widgets.
    /// [Poll](Self::poll) before the next layout or input pass to resolve entry and exit.
    pub fn update(&mut self, view: &impl View, env: FrameEnv) {
        self.tree
            .reconcile_with(view, env, true, &mut self.services);
    }

    /// Drop all widgets and their input state. Keep the host's window focus,
    /// clipboard, and resources.
    /// Call [sync_to_window](Self::sync_to_window) to apply the cursor and IME reset.
    pub fn clear(&mut self) {
        self.tree.clear();
        self.layout_size = [0.; 2];
        self.services.input.clear();
        self.redraw = RedrawQueue::detached();
        self.services
            .shared
            .set_redraw_queue(Some(Shared::downgrade(&self.redraw)));
        // Preserve the last values sent to the OS so the next sync can undo them.
        self.services.platform.set_cursor_icon(CursorIcon::Default);
        self.services.platform.set_ime(None);
    }

    /// Invalidate selected CPU caches without changing placement. Previously
    /// returned scenes keep their resources.
    pub fn clear_caches(&mut self, flags: Dirty) {
        self.tree.clear_caches(flags);
    }

    /// Poll parents before children, even when caches are valid. Use the same
    /// frame time for layout and rendering. The returned timing replaces the
    /// previous full-pass request.
    pub fn poll(&mut self, env: FrameEnv) -> PollSummary {
        let Some(root) = self.tree.root() else {
            return PollSummary::default();
        };
        poll::poll_subtree(
            &mut self.tree,
            root,
            &env.into(),
            EnvMask::empty(),
            true,
            &mut self.services,
        )
    }

    /// Assign the root's logical bounds and lay out the tree.
    pub fn layout(&mut self, bounds: Bounds, env: FrameEnv) {
        let Some(root) = self.tree.root() else {
            return;
        };
        self.layout_size = [bounds.x, bounds.y];
        let env = self.window_env(env);
        let (platform, shared) = self.services.parts();
        layout::layout_subtree(&mut self.tree, root, bounds, &env, platform, shared);
    }

    /// Build an owned scene from current layout without scheduling GPU work.
    ///
    /// Backdrop readers open a new phase when needed. Per-object textures keep
    /// their managed IDs, while shared snapshot readers get fresh texture IDs
    /// in each scene. Rebuild after external background or target changes,
    /// since replaying a scene preserves its immutable resource IDs.
    pub fn render(&mut self, env: FrameEnv) -> Result<Scene, RenderError> {
        Ok(self.render_frame(env)?.scene)
    }

    /// Render and collect deadlines from visible animations. Merge next_animation
    /// with the latest PollSummary::next_poll when scheduling a caller-driven UI.
    pub fn render_frame(&mut self, env: FrameEnv) -> Result<RenderedFrame, RenderError> {
        let Some(root) = self.tree.root() else {
            return Ok(RenderedFrame {
                next_animation: crate::widget::NextPoll::Wait,
                scene: Scene {
                    camera: self
                        .cameras
                        .as_ref()
                        .map(|c| c.settings.default.resolve(env.viewport_size))
                        .unwrap_or_default(),
                    depth_range: Some(self.depth.range),
                    ..Scene::default()
                },
            });
        };
        let viewport = self.viewport(env);
        let env = self.window_env(env);
        let (platform, shared) = self.services.parts();
        render::render_subtree(&mut self.tree, root, &env, viewport, platform, shared)
    }

    fn input_pass(&mut self, env: FrameEnv) -> input::InputPass<'_> {
        let env = self.window_env(env);
        input::InputPass {
            root: self.tree.root(),
            tree: &mut self.tree,
            env,
            platform: &mut self.services.platform,
            services: &mut self.services.shared,
            state: &mut self.services.input,
        }
    }

    /// Dispatch a device event through the tree. Layout must be current.
    pub fn input(&mut self, event: &DeviceEvent, env: FrameEnv) -> InputEffect {
        self.input_pass(env).dispatch(event)
    }

    /// Refresh hover, press, capture, focus, cursor and IME after layout or tree changes.
    pub fn sync_input_state(&mut self, env: FrameEnv) -> Dirty {
        self.input_pass(env).sync()
    }

    /// Notify the UI when its host gains or loses focus. Losing focus releases
    /// pointer captures and retains logical focus for restoration.
    pub fn window_focus(&mut self, focused: bool, env: FrameEnv) -> Dirty {
        self.input_pass(env).window_focus(focused)
    }

    /// Access the clipboard and typed resources available to this UI's widgets.
    pub fn resources(&self) -> &SharedServices {
        &self.services.shared
    }

    /// Register or replace resources. Invalidate any caches that depend on the
    /// changed data with [clear_caches](Self::clear_caches).
    pub fn resources_mut(&mut self) -> &mut SharedServices {
        &mut self.services.shared
    }

    pub fn cursor_icon(&self) -> CursorIcon {
        self.services.platform.cursor_icon()
    }

    pub fn is_ime_allowed(&self) -> bool {
        self.services.platform.is_ime_allowed()
    }

    pub fn ime_cursor_area(&self) -> Option<ScreenRect> {
        self.services.platform.ime_cursor_area()
    }

    /// Flush cursor and IME changes to the externally managed window.
    pub fn sync_to_window(&mut self, window: &Window) {
        self.services.platform.sync_to_window(window);
    }
}
