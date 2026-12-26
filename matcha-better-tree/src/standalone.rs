//! Caller-driven UI for a single host.

use matcha_window::window::{CursorIcon, Window};
use render_interface::Scene;

use crate::app::redraw::RedrawQueue;
use crate::context::Context;
use crate::env::{EnvMask, FrameEnv};
use crate::metrics::Bounds;
use crate::pass::poll::PollSummary;
use crate::pass::render::RenderError;
use crate::pass::{input, layout, poll, render};
use crate::services::{Services, SharedServices};
use crate::shared::Shared;
use crate::tree::Tree;
use crate::widget::{AppLifecycle, DeviceEvent, Dirty, ImeConfig, InputEffect, View};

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
            services,
            redraw,
        }
    }

    /// Returns whether any widget or component requested a redraw since the last check,
    /// clearing the pending flag.
    pub fn take_redraw_requested(&self) -> bool {
        self.redraw.take_requested()
    }

    /// Deliver an application lifecycle transition to all live widgets in the tree.
    pub fn lifecycle(&mut self, event: AppLifecycle, env: FrameEnv) {
        let (platform, shared) = self.services.parts();
        self.tree.visit_all_widgets_mut(|widget, id, _, inherited| {
            let mut ctx = Context::new(env, Some(platform), shared)
                .with_focus_node(id)
                .with_inherited(inherited.clone());
            widget.lifecycle(event, &mut ctx);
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
            env,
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
        layout::layout_subtree(&mut self.tree, root, bounds, env, platform, shared);
    }

    /// Build an owned scene from current layout without scheduling GPU work.
    ///
    /// Backdrop readers open a new phase when needed. Per-object textures keep
    /// their managed IDs, while shared snapshot readers get fresh texture IDs
    /// in each scene. Rebuild after external background or target changes,
    /// since replaying a scene preserves its immutable resource IDs.
    pub fn render(&mut self, env: FrameEnv) -> Result<Scene, RenderError> {
        let Some(root) = self.tree.root() else {
            return Ok(Scene::default());
        };
        let (platform, shared) = self.services.parts();
        render::render_subtree(&mut self.tree, root, env, platform, shared)
    }

    /// Dispatch a device event through the tree. Layout must be current.
    pub fn input(&mut self, event: &DeviceEvent, env: FrameEnv) -> InputEffect {
        let Some(root) = self.tree.root() else {
            return InputEffect::default();
        };
        let (platform, shared, input) = self.services.input_parts_mut();
        input::input_subtree(&mut self.tree, root, event, env, platform, shared, input)
    }

    /// Refresh hover, capture, focus, cursor and IME after layout or tree changes.
    pub fn sync_input_state(&mut self, env: FrameEnv) -> Dirty {
        let Some(root) = self.tree.root() else {
            return Dirty::empty();
        };
        let (platform, shared, input) = self.services.input_parts_mut();
        input::sync_input_state_subtree(&mut self.tree, root, env, platform, shared, input)
    }

    /// Notify the UI when its host gains or loses focus. Losing focus releases
    /// pointer captures and retains logical focus for restoration.
    pub fn window_focus(&mut self, focused: bool, env: FrameEnv) -> Dirty {
        let Some(root) = self.tree.root() else {
            self.services.input.set_empty_window_focus(focused);
            return Dirty::empty();
        };
        let (platform, shared, input) = self.services.input_parts_mut();
        input::window_focus_changed_subtree(
            &mut self.tree,
            root,
            focused,
            env,
            platform,
            shared,
            input,
        )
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

    pub fn ime_cursor_area(&self) -> Option<ImeConfig> {
        self.services.platform.ime_cursor_area()
    }

    /// Flush cursor and IME changes to the externally managed window.
    pub fn sync_to_window(&mut self, window: &Window) {
        self.services.platform.sync_to_window(window);
    }
}
