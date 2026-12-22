use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::window::Window;

fn read(flags: EnvMask, ctx: &mut Context) {
    // Helpers may freely reborrow the callback's context without losing attribution.
    let mut nested = ctx.reborrow();
    if flags.contains(EnvMask::VIEWPORT_SIZE) {
        let _ = nested.viewport_size();
    }
    if flags.contains(EnvMask::FRAME_TIME) {
        let _ = nested.frame_time();
    }
    if flags.contains(EnvMask::ANCHOR) {
        let _ = nested.anchor();
    }
}

#[derive(Clone)]
struct ReadView {
    key: u64,
    // [measure, layout, render]
    reads: [EnvMask; 3],
    children: Vec<ReadView>,
    draw: Draw,
    update_result: Dirty,
}

impl ReadView {
    fn new(key: u64, reads: [EnvMask; 3], children: Vec<Self>) -> Self {
        Self {
            key,
            reads,
            children,
            draw: Draw::default(),
            update_result: Dirty::empty(),
        }
    }
}

struct ReadWidget {
    reads: [EnvMask; 3],
    draw: Draw,
}

impl View for ReadView {
    type ChildData = ();
    fn key(&self) -> Option<u64> {
        Some(self.key)
    }
    fn children<'a>(&'a self, ctx: &mut DeclContext<'a>) {
        for child in &self.children {
            ctx.child(child);
        }
    }

    fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
        ReadWidget {
            reads: self.reads,
            draw: self.draw.clone(),
        }
    }
}

impl Widget for ReadWidget {
    type V = ReadView;
    fn update(&mut self, view: &ReadView, _: &mut Context) -> Dirty {
        self.reads = view.reads;
        self.draw = view.draw.clone();
        // Changing which getters this fixture reads must not change cache policy.
        view.update_result
    }
    fn input(&mut self, _: Bounds, _: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        read(EnvMask::all(), ctx);
        InputEffect::default()
    }
    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }
    fn hit_test(&self, _: Bounds, _: MouseRay, ctx: &mut Context) -> bool {
        read(EnvMask::all(), ctx);
        true
    }
    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        read(self.reads[0] & !EnvMask::FRAME_TIME, ctx);
        children.for_each(|_, mut child| {
            child.measure(constraints, ctx);
        });
        read(self.reads[0] & EnvMask::FRAME_TIME, ctx);
        Measured::exact(bounds())
    }
    fn layout(&mut self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        read(self.reads[1] & !EnvMask::FRAME_TIME, ctx);
        children.for_each(|_, mut child| {
            child.measure(Constraints::default(), ctx);
            child.layout(position(Matrix4::identity()), ctx);
        });
        read(self.reads[1] & EnvMask::FRAME_TIME, ctx);
        LayoutEffect::Unchanged
    }
    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        read(self.reads[2], ctx);
        self.draw.clone()
    }
}

fn find(tree: &Tree, key: u64) -> NodeId {
    tree.nodes()
        .iter()
        .find_map(|(id, node)| node.has_key(key).then_some(id))
        .unwrap()
}

#[test]
fn getters_share_the_callback_recorder_across_reborrows_and_isolate_nested_scopes() {
    let mut services = Services::new();
    let time = Instant::now();
    let env = FrameEnv::default()
        .with_viewport_size([120.0, 80.0])
        .with_frame_time(time);
    let (platform, shared) = services.parts();
    let mut parent = Context::new(env, Some(platform), shared);
    let (viewport, reads) = parent.observe_reads(|ctx| ctx.viewport_size());
    assert_eq!(viewport, [120.0, 80.0]);
    assert_eq!(reads.env(), EnvMask::VIEWPORT_SIZE);
    let (child_reads, reads) = parent.observe_reads(|ctx| {
        assert_eq!(ctx.viewport_size(), [120.0, 80.0]);
        let (frame_time, child_reads) = ctx.observe_reads(|child| {
            let frame_time = child.reborrow().frame_time();
            read(EnvMask::all(), &mut child.unobserved());
            frame_time
        });
        assert_eq!(frame_time, time);
        // Reading through the parent again resumes its exclusive recorder borrow.
        assert_eq!(ctx.reborrow().frame_time(), time);
        child_reads
    });
    assert_eq!(reads.env(), EnvMask::VIEWPORT_SIZE | EnvMask::FRAME_TIME);
    assert_eq!(child_reads.env(), EnvMask::FRAME_TIME);
    let (resource, reads) = parent.observe_reads(|ctx| {
        ctx.insert_resource(42_u32);
        let resource = ctx.resource::<u32>();
        let _ = ctx.cursor_icon();
        let _ = ctx.is_ime_allowed();
        let _ = ctx.ime_cursor_area();
        resource
    });
    assert_eq!(reads.env(), EnvMask::empty());
    assert_eq!(*resource.unwrap(), 42);
    assert_eq!(*parent.resource::<u32>().unwrap(), 42);
    read(EnvMask::all(), &mut parent);
    let ((), reads) = parent.observe_reads(|_| ());
    assert_eq!(reads.env(), EnvMask::empty());
}

#[test]
fn observation_keeps_parent_state_after_unwind_and_returns_reads_with_error_results() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let mut services = Services::new();
    let (platform, shared) = services.parts();
    let mut context = Context::new(FrameEnv::default(), Some(platform), shared);
    let ((), reads) = context.observe_reads(|parent| {
        let failure = catch_unwind(AssertUnwindSafe(|| {
            let _ = parent.observe_reads(|child| {
                let _ = child.frame_time();
                child.insert_resource(17_u32);
                panic!("callback failed");
            });
        }));
        assert!(failure.is_err());
        let _ = parent.reborrow().viewport_size();
    });
    assert_eq!(reads.env(), EnvMask::VIEWPORT_SIZE);
    // Observation isolates the recorder, not service side effects or the rest of the UI tree.
    assert_eq!(*context.resource::<u32>().unwrap(), 17);
    let (result, reads) = context.observe_reads(|ctx| {
        let _ = ctx.frame_time();
        Err::<(), _>("domain error")
    });
    assert_eq!(result, Err("domain error"));
    assert_eq!(reads.env(), EnvMask::FRAME_TIME);
    let ((), reads) = context.observe_reads(|_| ());
    assert_eq!(reads.env(), EnvMask::empty());
}

#[test]
fn caches_record_direct_reads_and_propagate_child_geometry_dependencies() {
    use EnvMask as E;
    let view = ReadView::new(
        1,
        [E::FRAME_TIME, E::empty(), E::FRAME_TIME],
        vec![
            ReadView::new(
                2,
                [E::empty(), E::VIEWPORT_SIZE, E::FRAME_TIME],
                vec![ReadView::new(
                    3,
                    [E::VIEWPORT_SIZE, E::FRAME_TIME, E::VIEWPORT_SIZE],
                    vec![],
                )],
            ),
            ReadView::new(4, [E::empty(); 3], vec![]),
        ],
    );
    let wrapper = ContainerView {
        child: view,
        child_position: position(Matrix4::identity()),
    };
    let mut services = Services::new();
    let env = FrameEnv::default();
    let mut tree = Tree::new();
    tree.update(&wrapper, env, &mut services);
    let id4 = find(&tree, 4);
    assert_eq!(tree.node_ref(id4).unwrap().caches().measure_deps(), None);
    assert_eq!(tree.node_ref(id4).unwrap().caches().layout_deps(), None);
    assert_eq!(tree.node_ref(id4).unwrap().caches().render_deps(), None);

    tree.update(&wrapper, env, &mut services);
    let root = tree.root().unwrap();
    let child = child_at(&tree, root, 0);
    measure_test(&mut tree, child, Constraints::default(), env, &mut services);
    // Layout encounters already-cached child measurements; their deps flow into layout_deps.
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let _ = input::input(&mut tree, &mouse_event(5.0, 5.0), env, &mut services);

    let caches = |key| tree.node_ref(find(&tree, key)).unwrap().caches();
    assert_eq!(caches(3).measure_deps(), Some(E::VIEWPORT_SIZE));
    assert_eq!(caches(3).layout_deps(), Some(E::FRAME_TIME));
    assert_eq!(caches(3).render_deps(), Some(E::VIEWPORT_SIZE));

    assert_eq!(caches(2).measure_deps(), Some(E::VIEWPORT_SIZE));
    assert_eq!(
        caches(2).layout_deps(),
        Some(E::VIEWPORT_SIZE | E::FRAME_TIME)
    );
    assert_eq!(caches(2).render_deps(), Some(E::FRAME_TIME));

    assert_eq!(
        caches(1).measure_deps(),
        Some(E::VIEWPORT_SIZE | E::FRAME_TIME)
    );
    assert_eq!(
        caches(1).layout_deps(),
        Some(E::VIEWPORT_SIZE | E::FRAME_TIME)
    );
    assert_eq!(caches(1).render_deps(), Some(E::FRAME_TIME));

    assert_eq!(caches(4).measure_deps(), Some(E::empty()));
    assert_eq!(caches(4).layout_deps(), Some(E::empty()));
    assert_eq!(caches(4).render_deps(), Some(E::empty()));
}

#[test]
fn skipped_callbacks_keep_dependencies_and_executed_callbacks_replace_them() {
    let mut wrapper = ContainerView {
        child: ReadView::new(1, [EnvMask::all(); 3], vec![]),
        child_position: position(Matrix4::identity()),
    };
    let mut services = Services::new();
    let env = FrameEnv::default();
    let mut tree = Tree::new();
    tree.update(&wrapper, env, &mut services);
    let root = tree.root().unwrap();
    let child = child_at(&tree, root, 0);
    let id = find(&tree, 1);
    measure_test(&mut tree, child, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    wrapper.child.reads = [EnvMask::empty(); 3];
    tree.update(&wrapper, env, &mut services);
    measure_test(&mut tree, child, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let caches = tree.node_ref(id).unwrap().caches();
    assert_eq!(caches.measure_deps(), Some(EnvMask::all()));
    assert_eq!(caches.layout_deps(), Some(EnvMask::all()));
    assert_eq!(caches.render_deps(), Some(EnvMask::all()));

    tree.clear_caches(Dirty::LAYOUT | Dirty::RENDER);
    measure_test(&mut tree, child, Constraints::default(), env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let caches = tree.node_ref(id).unwrap().caches();
    assert_eq!(caches.measure_deps(), Some(EnvMask::empty()));
    assert_eq!(caches.layout_deps(), Some(EnvMask::empty()));
    assert_eq!(caches.render_deps(), Some(EnvMask::empty()));
}

#[test]
fn child_shape_queries_contribute_to_the_callers_cached_result() {
    let (mut tree, _, leaf) = setup(ReadView::new(1, [EnvMask::empty(); 3], vec![]));
    let mut services = Services::new();
    let env = FrameEnv::default();
    let mut geometry = ChildGeometry::default();
    let query = |tree: &mut Tree, services: &mut Services, geometry: &mut ChildGeometry| {
        with_ctx(env, services, |ctx| {
            MeasureChild::new(tree, leaf, geometry).hit_test(MouseRay::from_screen([0.0, 0.0]), ctx)
        })
    };
    // The query can depend on the child's previous placement even when it has none yet.
    assert_eq!(query(&mut tree, &mut services, &mut geometry), None);
    assert_eq!(geometry.dependencies.env(), EnvMask::VIEWPORT_SIZE);
    layout::layout(&mut tree, bounds(), env, &mut services);
    assert_eq!(query(&mut tree, &mut services, &mut geometry), Some(true));
    // ReadWidget::hit_test also reads frame_time; both affect the caller's result.
    assert_eq!(geometry.dependencies.env(), EnvMask::all());

    tree.node_ref_mut(leaf).unwrap().mark_exiting();
    let mut geometry = ChildGeometry::default();
    assert_eq!(query(&mut tree, &mut services, &mut geometry), Some(false));
    assert_eq!(geometry.dependencies.env(), EnvMask::VIEWPORT_SIZE);
}

#[test]
fn reordering_keeps_node_caches_and_replacement_starts_fresh() {
    let mut view = ReadView::new(
        1,
        [EnvMask::VIEWPORT_SIZE; 3],
        vec![
            ReadView::new(2, [EnvMask::VIEWPORT_SIZE; 3], vec![]),
            ReadView::new(3, [EnvMask::FRAME_TIME; 3], vec![]),
        ],
    );
    let mut services = Services::new();
    let env = FrameEnv::default();
    let mut tree = Tree::new();
    tree.update(&view, env, &mut services);
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let a = find(&tree, 2);
    let b = find(&tree, 3);
    assert_eq!(
        tree.node_ref(a).unwrap().caches().layout_deps(),
        Some(EnvMask::VIEWPORT_SIZE)
    );
    assert_eq!(
        tree.node_ref(b).unwrap().caches().layout_deps(),
        Some(EnvMask::FRAME_TIME)
    );
    view.children.reverse();
    tree.update(&view, env, &mut services);
    assert_eq!((find(&tree, 2), find(&tree, 3)), (a, b));
    assert_eq!(
        tree.node_ref(a).unwrap().caches().layout_deps(),
        Some(EnvMask::VIEWPORT_SIZE)
    );
    assert_eq!(
        tree.node_ref(b).unwrap().caches().layout_deps(),
        Some(EnvMask::FRAME_TIME)
    );

    let root = tree.root().unwrap();
    tree.update(&ProbeView(Arc::default()), env, &mut services);
    let replaced_root = tree.root().unwrap();
    assert_ne!(replaced_root, root);
    assert!(tree.node_ref(root).is_none());
    assert_eq!(replaced_root.index(), root.index());
    assert_eq!(replaced_root.generation(), root.generation() + 1);
    let caches = tree.node_ref(replaced_root).unwrap().caches();
    assert_eq!(caches.measure_deps(), None);
    assert_eq!(caches.layout_deps(), None);
    assert_eq!(caches.render_deps(), None);
}

#[test]
fn window_setup_and_tree_bookkeeping_do_not_add_widget_reads() {
    use matcha_window::headless_interface::HeadlessEventLoop;
    let event_loop = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    let view = Window::new(ContainerView {
        child: Window::new(ReadView::new(1, [EnvMask::VIEWPORT_SIZE; 3], vec![])),
        child_position: position(Matrix4::identity()),
    });
    ui.try_update(&view, now, &mut open).unwrap();
    ui.try_update(&view, now, &mut open).unwrap();
    let outer = ui.tree().root().unwrap();
    let container = child_at(ui.tree(), outer, 0);
    let inner = child_at(ui.tree(), container, 0);
    for node in [outer, inner] {
        let id = super::windows::native_id(&ui, node);
        ui.layout_window(id, now);
        ui.render_window(id, now).unwrap();
    }
    for node in [outer, inner, container] {
        let caches = ui.tree().node_ref(node).unwrap().caches();
        assert!(caches.measure_deps().is_none_or(|d| d.is_empty()));
        assert!(caches.layout_deps().is_none_or(|d| d.is_empty()));
        assert!(caches.render_deps().is_none_or(|d| d.is_empty()));
    }
    let leaf = ui.tree().node_ref(find(ui.tree(), 1)).unwrap().caches();
    assert_eq!(leaf.layout_deps(), Some(EnvMask::VIEWPORT_SIZE));
    assert_eq!(leaf.render_deps(), Some(EnvMask::VIEWPORT_SIZE));
}

#[test]
fn window_poll_invalidates_only_the_results_that_used_the_notified_metric() {
    use matcha_window::event::window_event::WindowEvent;
    use matcha_window::headless_interface::HeadlessEventLoop;

    let empty = EnvMask::empty();
    let measured = ReadView::new(2, [EnvMask::VIEWPORT_SIZE, empty, empty], vec![]);
    let drawn = ReadView::new(3, [empty, empty, EnvMask::VIEWPORT_SIZE], vec![]);
    let idle = ReadView::new(4, [empty, empty, EnvMask::FRAME_TIME], vec![]);
    let window = Window::new(ReadView::new(1, [empty; 3], vec![measured, drawn, idle]));
    let event_loop = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    ui.try_update(&window, now, &mut open).unwrap();
    let id = ui.window_ids()[0];
    let parent = find(ui.tree(), 1);
    ui.measure_window_node(id, parent, Constraints::default(), now);
    ui.layout_window(id, now);
    ui.render_window(id, now).unwrap();

    let warm = |ui: &WindowedUi, key| {
        let caches = ui.tree().node_ref(find(ui.tree(), key)).unwrap().caches();
        (
            caches.has_measure(),
            caches.has_layout(),
            caches.has_render(),
        )
    };
    let dpi = WindowEvent::ScaleFactorChanged { scale_factor: 2.0 };
    ui.window_event(id, &dpi);
    ui.window_event(id, &dpi);
    assert!(
        ui.poll_window(id, now).unwrap().dirty.is_empty(),
        "ScaleFactorChanged with unchanged logical viewport must preserve tree caches"
    );
    assert_eq!(warm(&ui, 1), (true, true, true));
    assert_eq!(warm(&ui, 2), (true, true, true));
    assert_eq!(warm(&ui, 3), (true, true, true));
    assert_eq!(warm(&ui, 4), (true, true, true));

    // Notify a resize without changing physical bounds, to isolate the getter dependency.
    let size = ui.window(id).unwrap().inner_size().map(|n| n as f32);
    ui.window_event(
        id,
        &WindowEvent::Resized {
            inner_size: size,
            outer_size: size,
        },
    );
    assert_eq!(
        ui.poll_window(id, now).unwrap().dirty,
        Dirty::LAYOUT | Dirty::RENDER
    );
    assert_eq!(warm(&ui, 1), (false, false, true)); // Parent consumed child 2's measure in both callbacks.
    assert_eq!(warm(&ui, 2), (false, true, true));
    assert_eq!(warm(&ui, 3), (true, true, false));
    assert_eq!(warm(&ui, 4), (true, true, true));
    assert!(matches!(
        ui.render_window(id, now),
        Err(RenderError::LayoutRequired)
    ));
    ui.measure_window_node(id, parent, Constraints::default(), now);
    ui.layout_window(id, now);
    ui.render_window(id, now).unwrap();
    assert!(ui.poll_window(id, now).unwrap().dirty.is_empty());
}

#[test]
fn direct_window_render_requires_layout_at_the_live_viewport_even_without_readers() {
    use matcha_window::headless_interface::HeadlessEventLoop;

    let event_loop = HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let now = Instant::now();
    let mut ui = WindowedUi::new();
    ui.try_update(
        &Window::new(ReadView::new(1, [EnvMask::empty(); 3], vec![])),
        now,
        &mut open,
    )
    .unwrap();
    let id = ui.window_ids()[0];
    ui.layout_window(id, now);
    ui.render_window(id, now).unwrap();
    // A direct caller can see new OS dimensions before its queued WindowEvent.
    let window = ui.window(id).unwrap();
    let [w, h] = window.inner_size();
    window.request_inner_size(w + 1, h + 1);
    assert!(matches!(
        ui.render_window(id, now),
        Err(RenderError::LayoutRequired)
    ));
    ui.layout_window(id, now);
    ui.render_window(id, now).unwrap();
}

#[test]
fn failed_resource_preparation_does_not_publish_cache_or_dependencies() {
    use crate::widget::Paint;
    use render_interface::{MeshDescriptor, MeshSource, TextureDescriptor, TextureSource};

    let mesh = MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()));
    let texture = TextureSource::new(
        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
        |_| Ok(()),
    );
    let mut view = ReadView::new(1, [EnvMask::FRAME_TIME; 3], vec![]);
    view.draw.color.push(Paint {
        mesh: mesh.clone(),
        texture,
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    });
    let mut services = Services::new();
    let env = FrameEnv::default();
    let mut tree = Tree::new();
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    let root = tree.root().unwrap();
    {
        let caches = tree.node_ref(root).unwrap().caches();
        assert_eq!(caches.render_deps(), Some(EnvMask::FRAME_TIME));
    }

    let mut conflicting = view.draw.color[0].clone();
    conflicting.mesh = MeshSource::with_id(mesh.id(), MeshDescriptor::triangles(6, 0), |_| Ok(()));
    view.draw.color.push(conflicting);
    view.reads[2] = EnvMask::VIEWPORT_SIZE;
    view.update_result = Dirty::RENDER;
    tree.update(&view, env, &mut services);
    for _ in 0..2 {
        assert!(matches!(
            render::render(&mut tree, env, &mut services),
            Err(RenderError::Resource(_))
        ));
        let caches = tree.node_ref(root).unwrap().caches();
        assert_eq!(caches.render_deps(), None);
    }
    view.draw.color.pop();
    view.reads[2] = EnvMask::empty();
    view.update_result = Dirty::empty(); // Failed preparation must leave the draw retryable.
    tree.update(&view, env, &mut services);
    render::render(&mut tree, env, &mut services).unwrap();
    assert_eq!(
        tree.node_ref(root).unwrap().caches().render_deps(),
        Some(EnvMask::empty())
    );
}

#[test]
fn clearing_draws_releases_resources_after_the_last_scene_is_dropped() {
    use render_interface::{MeshDescriptor, MeshSource, TextureDescriptor, TextureSource};

    let owner = Arc::new(());
    let lifetime = Arc::downgrade(&owner);
    let mut view = ReadView::new(1, [EnvMask::empty(); 3], vec![]);
    view.draw.color.push(Paint {
        mesh: MeshSource::new(MeshDescriptor::triangles(3, 0), move |_| {
            let _keep_alive = &owner;
            Ok(())
        }),
        texture: TextureSource::new(
            TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
            |_| Ok(()),
        ),
        transform: Matrix4::identity(),
        opacity: 1.0,
        mask: None,
        reads_backdrop: false,
    });
    let mut tree = Tree::new();
    let mut services = Services::new();
    let env = FrameEnv::default();
    tree.update(&view, env, &mut services);
    layout::layout(&mut tree, bounds(), env, &mut services);
    drop(render::render(&mut tree, env, &mut services).unwrap());

    // The declaration and widget release their copies. Only the cached draw owns the mesh.
    view.draw.color.clear();
    tree.update(&view, env, &mut services);
    assert!(lifetime.upgrade().is_some());
    let scene = render::render(&mut tree, env, &mut services).unwrap();
    tree.clear_caches(Dirty::RENDER);
    assert!(lifetime.upgrade().is_some());
    drop(scene);
    assert!(lifetime.upgrade().is_none());
}
