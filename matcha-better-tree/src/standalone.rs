//! Caller-driven UI for a single host.

use matcha_window::window::{CursorIcon, Window};
use render_interface::{DepthRange, Scene};

use crate::app::redraw::RedrawQueue;
use crate::env::{EnvMask, FrameEnv};
use crate::layer::{DepthLoad, Layer};
use crate::metrics::{Bounds, ScreenRect};
use crate::pass::poll::PollSummary;
use crate::pass::render::RenderError;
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
///     let scene = ui.render(env)?;
///     // Submit `scene`, then refresh hover/focus/cursor/IME for the presented frame.
///     let sync_dirty = ui.sync_input_state(env);
///     let needs_another_frame = !sync_dirty.is_empty() || ui.take_redraw_requested();
///     let _ = (scene, work.next_poll, needs_another_frame);
///     Ok(())
/// }
/// ```
///
/// A panic in a widget callback can leave reconciliation incomplete. Discard
/// the UI if the host catches such a panic.
pub struct StandaloneUi {
    cameras: Option<Box<crate::layer::CameraSettings>>,
    depth: crate::layer::DepthSettings,
    pub(crate) tree: Tree,
    pub(crate) services: Services,
    redraw: Shared<RedrawQueue>,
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
            depth: Default::default(),
            services,
            redraw,
        }
    }

    /// Match the host renderer's depth test setting (off by default).
    pub fn with_depth_test(mut self, enabled: bool) -> Self {
        self.depth.test = enabled;
        self
    }

    /// Common camera for the window and all layers without an override.
    /// Perspective requires a strictly positive depth range.
    pub fn with_camera(mut self, camera: render_interface::Camera) -> Self {
        self.cameras.get_or_insert_with(Default::default).default = camera;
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
        let cameras = self.cameras.get_or_insert_with(Default::default);
        match layer {
            Layer::Default => {
                cameras.default = camera;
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
        self.depth.range = DepthRange::new(near, far);
        self
    }

    /// Override the pointer interval independently of rendering, in either
    /// depth mode. Requires finite near < far and finite extent.
    pub fn with_hit_test_depth_range(mut self, near: f32, far: f32) -> Self {
        self.depth.hit_range = Some(DepthRange::new(near, far));
        self
    }

    /// Select whether this layer inherits depth. Defaults to clear. Background
    /// always starts clear.
    pub fn with_layer_depth(mut self, layer: Layer, load: DepthLoad) -> Self {
        self.depth.set_load(layer, load);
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
        let (platform, shared) = self.services.parts();
        let env = crate::pass::WindowEnv::standalone(env, self.depth, self.cameras.as_deref());
        layout::layout_subtree(&mut self.tree, root, bounds, &env, platform, shared);
    }

    /// Build an owned scene from current layout without scheduling GPU work.
    ///
    /// Backdrop readers open a new phase when needed. Per-object textures keep
    /// their managed IDs, while shared snapshot readers get fresh texture IDs
    /// in each scene. Rebuild after external background or target changes,
    /// since replaying a scene preserves its immutable resource IDs.
    pub fn render(&mut self, env: FrameEnv) -> Result<Scene, RenderError> {
        let Some(root) = self.tree.root() else {
            return Ok(Scene {
                camera: self.cameras.as_ref().map(|c| c.default).unwrap_or_default(),
                depth_range: Some(self.depth.range),
                ..Scene::default()
            });
        };
        let (platform, shared) = self.services.parts();
        let env = crate::pass::WindowEnv::standalone(env, self.depth, self.cameras.as_deref());
        render::render_subtree(&mut self.tree, root, &env, platform, shared)
    }

    fn input_pass(&mut self, env: FrameEnv) -> input::InputPass<'_> {
        input::InputPass {
            root: self.tree.root(),
            tree: &mut self.tree,
            env: crate::pass::WindowEnv::standalone(env, self.depth, self.cameras.as_deref()),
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
