use std::any::{Any, TypeId};
use std::future::Future;
use std::sync::Arc;

use matcha_window::clipboard::Clipboard;
use matcha_window::window::CursorIcon;
use web_time::Instant;

use crate::arena::Id as NodeId;
use crate::env::{EnvMask, FrameEnv, GeometryEnvironment, PositionBits, ReadRecorder};
use crate::metrics::{Position, ScreenRect};
use crate::provide::{InheritedScope, ProvidedValue};
use crate::services::{PlatformState, SharedServices};
use crate::widget::{FocusHandle, UiId};

/// Programmatic focus request recorded via [`Context`] focus methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PendingFocusRequest {
    /// Focus `node` directly, or if `Delegate`, its first focusable descendant.
    Request(NodeId),
    /// Focus the first focusable descendant of `container`, falling back to `container` if focusable.
    RequestWithin(NodeId),
    /// Focus the active node bound to `handle` (directly if focusable, else its first focusable descendant).
    RequestHandle(FocusHandle),
    /// Release focus if `caller` holds direct or descendant focus.
    Release { caller: NodeId },
    /// Transfer focus to `target` (direct or `Delegate`) if `caller` holds direct or descendant focus.
    Transfer { caller: NodeId, target: NodeId },
    /// Transfer focus to `handle` (direct or first focusable descendant) if `caller` holds direct or descendant focus.
    TransferHandle { caller: NodeId, handle: FocusHandle },
}

/// Environment and service context supplied to widget callbacks.
///
/// Environment getters take exclusive access to record the current callback's reads.
///
/// In an [`App`](crate::app::App), cursor and IME state belong to the enclosing window.
/// Widgets outside all windows read [`CursorIcon::Default`], disabled IME, and no IME cursor
/// area. A [standalone UI](crate::StandaloneUi) keeps its own cursor and IME state.
/// Cursor icons and IME settings are chosen declaratively via
/// [`WidgetInput::cursor`](crate::widget::WidgetInput::cursor)
/// and [`WidgetInput::ime`](crate::widget::WidgetInput::ime).
pub struct Context<'a> {
    env: FrameEnv,
    pub(crate) cameras: Option<&'a crate::layer::Cameras>,
    pub(crate) depth_range: render_interface::DepthRange,
    pub(crate) layer: crate::layer::Layer,
    source: crate::layer::Layer,
    camera_key: Option<std::sync::Arc<[u32; 34]>>,
    anchor: Option<Position>,
    overrides: EnvMask,
    reads: Option<&'a mut ReadRecorder>,
    inherited: InheritedScope,
    platform: Option<&'a PlatformState>,
    services: &'a mut SharedServices,
    focus_slot: Option<&'a mut Option<PendingFocusRequest>>,
    focus_node: Option<NodeId>,
    focused_node: Option<NodeId>,
}

impl<'a> Context<'a> {
    pub(crate) fn new(
        env: FrameEnv,
        platform: Option<&'a PlatformState>,
        services: &'a mut SharedServices,
    ) -> Self {
        Self {
            env,
            cameras: None,
            depth_range: crate::layer::DepthSettings::default().range,
            layer: Default::default(),
            source: Default::default(),
            camera_key: None,
            anchor: None,
            overrides: EnvMask::empty(),
            reads: None,
            inherited: InheritedScope::empty(),
            platform,
            services,
            focus_slot: None,
            focus_node: None,
            focused_node: None,
        }
    }

    /// Schedule the enclosing window (or the app root) without invalidating a cache.
    /// Capture this in `apply`, `poll`, `input`, `notify`, or `lifecycle`. A standalone host
    /// observes requests via [`StandaloneUi::take_redraw_requested`](crate::StandaloneUi::take_redraw_requested).
    /// Passes without node identity return an inert handle.
    pub fn redraw_handle(&self) -> crate::app::RedrawHandle {
        match self.focus_node {
            Some(node) => crate::app::RedrawHandle::for_node(self.services.redraw_queue(), node),
            None => crate::app::RedrawHandle::default(),
        }
    }

    pub fn request_redraw(&self) {
        self.redraw_handle().request();
    }

    /// Spawn a detached task on the app's Tokio runtime (native) or the browser's
    /// microtask queue (Web). Native futures must be `Send`. Dropping the app
    /// shuts down its native runtime. Browser tasks may outlive the app.
    pub fn spawn(&self, future: impl Future<Output = ()> + utils::MaybeSend + 'static) {
        self.services.runtime().spawn(future);
    }

    pub(crate) fn with_inherited(mut self, inherited: InheritedScope) -> Self {
        self.inherited = inherited;
        self
    }

    pub(crate) fn with_provided(mut self, provided: ProvidedValue) -> Self {
        self.inherited = self.inherited.push(provided);
        self
    }

    pub(crate) fn with_child_scope<R>(
        &mut self,
        provided: Option<ProvidedValue>,
        visit: impl FnOnce(&mut Context<'_>) -> R,
    ) -> R {
        match provided {
            Some(value) => visit(&mut self.reborrow().with_provided(value)),
            None => visit(self),
        }
    }

    pub(crate) fn inherited_scope(&self) -> &InheritedScope {
        &self.inherited
    }

    pub(crate) fn with_focus_slot(mut self, slot: &'a mut Option<PendingFocusRequest>) -> Self {
        self.focus_slot = Some(slot);
        self
    }

    pub(crate) fn with_focus_node(mut self, node: NodeId) -> Self {
        self.focus_node = Some(node);
        self
    }

    pub(crate) fn with_focused_node(mut self, node: Option<NodeId>) -> Self {
        self.focused_node = node;
        self
    }

    pub(crate) fn set_focused_node(&mut self, node: Option<NodeId>) {
        self.focused_node = node;
    }

    pub(crate) fn for_focus_node(&mut self, node: NodeId) -> Context<'_> {
        self.reborrow().with_focus_node(node)
    }

    pub(crate) fn take_pending_focus(&mut self) -> Option<PendingFocusRequest> {
        self.focus_slot.as_deref_mut()?.take()
    }

    /// Reborrow services for one node. Metrics are scoped; resource changes persist across
    /// reborrows. Environment reads remain attributed to the current callback across reborrows.
    /// The scoped context cannot escape the parent borrow.
    /// ```compile_fail
    /// use matcha_better_tree::context::Context;
    /// fn escape<'a>(parent: &mut Context<'a>) -> Context<'a> {
    ///     parent.reborrow()
    /// }
    /// ```
    pub fn reborrow(&mut self) -> Context<'_> {
        Context {
            env: self.env,
            cameras: self.cameras,
            depth_range: self.depth_range,
            layer: self.layer,
            source: self.source,
            camera_key: self.camera_key.clone(),
            anchor: self.anchor,
            overrides: self.overrides,
            reads: self.reads.as_deref_mut(),
            inherited: self.inherited.clone(),
            platform: self.platform,
            services: self.services,
            focus_slot: self.focus_slot.as_deref_mut(),
            focus_node: self.focus_node,
            focused_node: self.focused_node,
        }
    }

    /// Run one callback with a fresh recorder and return its result and direct reads together.
    /// Nested observations are isolated; ordinary reborrows retain the current recorder.
    /// The parent's recorder is never replaced, including when the callback unwinds.
    #[must_use]
    pub(crate) fn observe_reads<R>(
        &mut self,
        callback: impl FnOnce(&mut Context<'_>) -> R,
    ) -> (R, ReadRecorder) {
        let mut reads = ReadRecorder::default();
        let result = {
            let mut scoped = self.reborrow();
            scoped.reads = Some(&mut reads);
            callback(&mut scoped)
        };
        (result, reads)
    }

    /// Tree bookkeeping and unobserved callbacks must not add reads to their caller's record.
    pub(crate) fn unobserved(&mut self) -> Context<'_> {
        let mut context = self.reborrow();
        context.reads = None;
        context.focus_node = None;
        context
    }

    fn record_env_read(&mut self, read: EnvMask) {
        if let Some(reads) = self.reads.as_deref_mut() {
            reads.record_env(read);
        }
    }

    fn record_inherited_read(&mut self, ty: TypeId) {
        if let Some(reads) = self.reads.as_deref_mut() {
            reads.record_inherited(ty);
        }
    }

    pub(crate) fn geometry_environment(&self) -> GeometryEnvironment {
        GeometryEnvironment::from_env(self.env, self.overrides)
    }

    pub(crate) fn with_cameras(
        mut self,
        cameras: Option<&'a crate::layer::Cameras>,
        range: render_interface::DepthRange,
    ) -> Self {
        self.cameras = cameras;
        self.depth_range = range;
        self
    }
    pub(crate) fn with_anchor(
        mut self,
        anchor: Option<Position>,
        source: crate::layer::Layer,
        layer: crate::layer::Layer,
    ) -> Self {
        self.layer = layer;
        self.source = source;
        self.camera_key = self.cameras.filter(|_| anchor.is_some()).map(|c| {
            let from = &c.get(source).transform;
            let to = &c.get(layer).transform;
            let mut key = [0; 34];
            for (dst, v) in key.iter_mut().zip(
                from.world_to_clip()
                    .iter()
                    .chain(to.world_to_clip().iter())
                    .copied()
                    .chain(from.viewport()),
            ) {
                *dst = v.to_bits();
            }
            std::sync::Arc::new(key)
        });
        self.anchor = anchor;
        self
    }

    pub(crate) fn anchor_bits(&self) -> Option<PositionBits> {
        self.anchor.map(|pos| {
            let mut bits = PositionBits::from_position(pos);
            bits.cameras = self.camera_key.clone();
            bits.depth_range = [
                self.depth_range.near().to_bits(),
                self.depth_range.far().to_bits(),
            ];
            bits
        })
    }

    pub fn with_viewport_size(mut self, viewport_size: [f32; 2]) -> Self {
        self.env.viewport_size = viewport_size;
        self.overrides.insert(EnvMask::VIEWPORT_SIZE);
        self
    }

    pub fn with_frame_time(mut self, frame_time: Instant) -> Self {
        self.env.frame_time = frame_time;
        self.overrides.insert(EnvMask::FRAME_TIME);
        self
    }
}

impl Context<'_> {
    // --- Window & Metrics ---

    pub fn viewport_size(&mut self) -> [f32; 2] {
        self.record_env_read(EnvMask::VIEWPORT_SIZE);
        self.env.viewport_size
    }

    /// Time supplied by the host for the current frame.
    ///
    /// Measurement and layout compare the time they read when checking cached
    /// results. Reading the time in render does not schedule work or invalidate
    /// a cached draw as time passes.
    ///
    /// For animation, advance state in [Widget::poll](crate::widget::Widget::poll).
    /// Request another poll with [NextPoll](crate::widget::NextPoll) and return
    /// [Dirty::RENDER](crate::widget::Dirty::RENDER) when the drawing changes.
    pub fn frame_time(&mut self) -> Instant {
        self.record_env_read(EnvMask::FRAME_TIME);
        self.env.frame_time
    }

    /// Composed window-space [`Position`] of the enclosing detached layer portal's
    /// logical parent, or `None` outside a portal or when the logical parent has no layout.
    pub fn anchor(&mut self) -> Option<Position> {
        self.record_env_read(EnvMask::ANCHOR);
        self.anchor
    }

    /// Project a portal anchor onto the destination layer's Z=0 layout plane.
    pub fn project_anchor(&mut self, area: crate::metrics::Rect3) -> Option<ScreenRect> {
        let anchor = self.anchor()?;
        let Some(cameras) = self.cameras else {
            return area.project_in_range(&anchor.affine, self.depth_range);
        };
        let source = &cameras.get(self.source).transform;
        let target = cameras.get(self.layer);
        area.project_camera(&anchor.affine, source, |xy| target.layout_xy(xy))
    }

    // --- Inherited Values ---

    /// Borrow the nearest enclosing [`Provide`](crate::provide::Provide) value of type `T`,
    /// or `None` if no logical ancestor provides `T`.
    ///
    /// Copy or clone the value if it must outlive the borrow of this context.
    /// Records a dependency on `T` for the active callback (`measure`, `layout`, or `render`)
    /// so future updates to the enclosing `Provide<T, _>` selectively invalidate this cache.
    #[must_use]
    pub fn inherited<T: utils::MaybeSendSync + 'static>(&mut self) -> Option<&T> {
        self.record_inherited_read(TypeId::of::<T>());
        self.inherited.get::<T>()
    }

    // --- Cursor ---

    pub fn cursor_icon(&self) -> CursorIcon {
        self.platform
            .map_or(CursorIcon::Default, PlatformState::cursor_icon)
    }

    // --- Focus ---

    /// Opaque identifier of the currently executing widget node, or `None` outside callbacks
    /// that carry node identity (e.g. `measure`, `layout`, `render`, `hit_test`, `cursor`).
    #[must_use]
    pub fn node_id(&self) -> Option<UiId> {
        self.focus_node.map(UiId::from_node_id)
    }

    /// Opaque identifier of the widget currently holding logical keyboard focus in the
    /// enclosing window (or standalone tree), or `None` when no widget is focused or outside
    /// focus-tracked callbacks.
    #[must_use]
    pub fn focused_id(&self) -> Option<UiId> {
        self.focused_node.map(UiId::from_node_id)
    }

    /// Request keyboard focus for the currently executing widget.
    ///
    /// If this widget has [`FocusPolicy::Delegate`](crate::widget::FocusPolicy::Delegate),
    /// focus is delegated to its first focusable descendant.
    /// Requests from `apply`, `poll`, `input`, `preview_input` and `notify` are queued
    /// for the owning window or standalone tree. This includes
    /// [`WidgetEvent::AppLifecycle`](crate::widget::WidgetEvent::AppLifecycle).
    /// The last pending request wins when focus is synchronized.
    /// Calls during `measure`, `layout`, `render` or outside a live input scope are ignored.
    pub fn request_focus(&mut self) {
        self.queue_focus(PendingFocusRequest::Request);
    }

    /// Request keyboard focus for the first focusable descendant of the currently executing
    /// widget, falling back to this widget itself if it is directly focusable.
    ///
    /// Takes effect in the same passes as [`Self::request_focus`]. Last request wins within a pass.
    pub fn request_focus_within(&mut self) {
        self.queue_focus(PendingFocusRequest::RequestWithin);
    }

    /// Request keyboard focus for the active widget bound to `handle` in the enclosing window.
    ///
    /// If the bound widget is directly focusable, it receives focus; otherwise its first
    /// focusable descendant receives focus.
    /// Takes effect in the same passes as [`Self::request_focus`]. Last request wins within a pass.
    pub fn request_focus_for(&mut self, handle: FocusHandle) {
        self.queue_focus(|_| PendingFocusRequest::RequestHandle(handle));
    }

    /// Request keyboard focus for the widget identified by `id` in the enclosing window.
    ///
    /// If the target widget is directly focusable, it receives focus; if it has
    /// [`FocusPolicy::Delegate`](crate::widget::FocusPolicy::Delegate), its first focusable
    /// descendant receives focus.
    /// Takes effect in the same passes as [`Self::request_focus`]. Last request wins within a pass.
    pub fn request_focus_id(&mut self, id: UiId) {
        self.queue_focus(|_| PendingFocusRequest::Request(id.node_id()));
    }

    /// Release keyboard focus if the currently executing widget holds direct or descendant focus.
    ///
    /// Silent no-op if focus is held outside this widget's subtree.
    /// Uses the same queue and callback scopes as [`Self::request_focus`].
    pub fn release_focus(&mut self) {
        self.queue_focus(|caller| PendingFocusRequest::Release { caller });
    }

    /// Transfer keyboard focus to `id` if the currently executing widget holds direct or
    /// descendant focus.
    ///
    /// Silent no-op if focus is held outside this widget's subtree, or if `id` does not
    /// resolve to an active focusable (or delegating) widget in the enclosing window.
    /// Takes effect in the same passes as [`Self::request_focus`]. Last request wins within a pass.
    pub fn transfer_focus_id(&mut self, id: UiId) {
        self.queue_focus(|caller| PendingFocusRequest::Transfer {
            caller,
            target: id.node_id(),
        });
    }

    /// Transfer keyboard focus to the active widget bound to `handle` if the currently
    /// executing widget holds direct or descendant focus.
    ///
    /// Silent no-op if focus is held outside this widget's subtree, or if `handle` does not
    /// resolve to an active focusable widget (or container with a focusable descendant) in
    /// the enclosing window.
    /// Takes effect in the same passes as [`Self::request_focus`]. Last request wins within a pass.
    pub fn transfer_focus_for(&mut self, handle: FocusHandle) {
        self.queue_focus(|caller| PendingFocusRequest::TransferHandle { caller, handle });
    }

    fn queue_focus(&mut self, request: impl FnOnce(NodeId) -> PendingFocusRequest) {
        if let (Some(node), Some(slot)) = (self.focus_node, self.focus_slot.as_deref_mut()) {
            *slot = Some(request(node));
        }
    }

    // --- IME ---

    pub fn is_ime_allowed(&self) -> bool {
        self.platform.is_some_and(PlatformState::is_ime_allowed)
    }

    pub fn ime_cursor_area(&self) -> Option<ScreenRect> {
        self.platform.and_then(PlatformState::ime_cursor_area)
    }

    // --- Clipboard ---

    /// Lazily initializes and returns the system clipboard handle.
    pub fn clipboard(&self) -> &Clipboard {
        self.services.clipboard()
    }

    // --- Shared Resources ---

    pub fn insert_resource<R: Any + Send + Sync>(&mut self, resource: R) -> Arc<R> {
        self.services.insert_resource(resource)
    }

    pub fn resource<R: Any + Send + Sync>(&self) -> Option<Arc<R>> {
        self.services.resource()
    }

    pub fn get_or_init_resource<R: Any + Send + Sync>(
        &mut self,
        init: impl FnOnce() -> R,
    ) -> Arc<R> {
        self.services.get_or_init_resource(init)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::services::Services;
    use matcha_window::headless_interface::HeadlessEventLoop;
    use matcha_window::window::{Window, WindowConfig as OsWindowConfig};

    #[test]
    fn child_geometry_inputs_follow_widget_overrides_across_reborrows() {
        let mut services = Services::default();
        let time = Instant::now();
        let env = FrameEnv::default()
            .with_viewport_size([80.0, 60.0])
            .with_frame_time(time);
        let (platform, shared) = services.parts();
        let mut root = Context::new(env, Some(platform), shared);
        let inherited = root.geometry_environment();

        let ((), reads) = root.observe_reads(|ctx| {
            let mut child = ctx.reborrow().with_viewport_size([80.0, 60.0]);
            let viewport = child.geometry_environment();
            assert!(viewport.matches(&inherited, EnvMask::all()));
            assert_eq!(child.unobserved().geometry_environment(), viewport);
            assert_ne!(
                child
                    .reborrow()
                    .with_viewport_size([120.0, 60.0])
                    .geometry_environment(),
                viewport
            );
            assert_ne!(
                child
                    .reborrow()
                    .with_frame_time(time)
                    .geometry_environment(),
                viewport
            );
            assert_eq!(child.geometry_environment(), viewport);
        });
        assert!(reads.is_empty());
        assert_eq!(root.geometry_environment(), inherited);
    }

    #[test]
    fn scopes_borrow_services_and_preserve_resource_updates_after_returning() {
        let mut services = Services::default();
        let original = services.shared.insert_resource(String::from("original"));
        {
            let env = FrameEnv::default().with_viewport_size([80.0, 60.0]);
            services.platform.set_cursor_icon(CursorIcon::Text);
            services.platform.set_ime(Some(ScreenRect {
                position: [0.0, 0.0],
                size: [10.0, 10.0],
            }));
            let (platform, shared) = services.parts();
            let mut parent = Context::new(env, Some(platform), shared);
            {
                let mut child = parent.reborrow().with_viewport_size([120.0, 90.0]);
                assert_eq!(Arc::strong_count(&original), 2);
                assert!(Arc::ptr_eq(&child.resource::<String>().unwrap(), &original));
                child.insert_resource(String::from("replacement"));
                let initialized = child.get_or_init_resource(|| vec![1_u32, 2]);
                let mut nested = child.reborrow();
                assert!(Arc::ptr_eq(
                    &nested.get_or_init_resource::<Vec<u32>>(|| panic!("already initialized")),
                    &initialized,
                ));
                assert!(nested.is_ime_allowed());
            }
            assert_eq!(parent.viewport_size(), [80.0, 60.0]);
            assert_eq!(parent.cursor_icon(), CursorIcon::Text);
            assert!(parent.is_ime_allowed());
        }
        assert_eq!(
            &*services.shared.resource::<String>().unwrap(),
            "replacement"
        );
        assert_eq!(&*original, "original");
        assert_eq!(Arc::strong_count(&original), 1);
        assert_eq!(&*services.shared.resource::<Vec<u32>>().unwrap(), &[1, 2]);
    }

    #[test]
    fn platform_state_persists_across_contexts_and_flushes_pending_changes() {
        let event_loop = HeadlessEventLoop::new();
        let window = Window::new(&OsWindowConfig::default(), &event_loop).unwrap();
        let mut services = Services::default();
        let area = ScreenRect {
            position: [10.0, 20.0],
            size: [30.0, 40.0],
        };
        {
            let platform = &mut services.platform;
            platform.set_cursor_icon(CursorIcon::Text);
            platform.set_ime(Some(area));
            let (platform, shared) = services.parts();
            let ctx = Context::new(FrameEnv::default(), Some(platform), shared);
            assert_eq!(ctx.cursor_icon(), CursorIcon::Text);
            assert!(ctx.is_ime_allowed());
            assert_eq!(ctx.ime_cursor_area(), Some(area));
        }

        assert!(!services.platform.pushed_ime_allowed());
        services.platform.sync_to_window(&window);
        assert_eq!(services.platform.pushed_cursor_icon(), CursorIcon::Text);
        assert!(services.platform.pushed_ime_allowed());
        assert_eq!(services.platform.pushed_ime_cursor_area(), Some(area));
        {
            let (platform, shared) = services.parts();
            let ctx = Context::new(FrameEnv::default(), Some(platform), shared);
            assert!(ctx.is_ime_allowed());
            assert_eq!(ctx.ime_cursor_area(), Some(area));
        }
    }
}
