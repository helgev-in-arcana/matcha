use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use matcha_window::event::device_event::{
    Code, DeviceEvent, DeviceEventData, ElementState, Key, KeyInput, KeyboardState, Location,
    NamedKey, mouse_input::PhysicalMouseButton,
};
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::HeadlessEventLoop;
use matcha_window::window::CursorIcon;
use render_interface::{
    MaskDescriptor, MaskSource, MeshDescriptor, MeshSource, TextureDescriptor, TextureSource,
};
use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::layer::{Background, Layer, Overlay};
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

fn dummy_mesh() -> MeshSource {
    MeshSource::new(MeshDescriptor::triangles(3, 0), |_| Ok(()))
}

fn dummy_texture() -> TextureSource {
    TextureSource::new(
        TextureDescriptor::fixed([1, 1], wgpu::TextureFormat::Rgba8Unorm),
        |_| Ok(()),
    )
}

fn dummy_mask() -> MaskSource {
    MaskSource::new(
        MaskDescriptor::fixed([4, 4], wgpu::TextureFormat::R8Unorm),
        |_| Ok(()),
    )
}

/// Tag a Draw with a distinguishable opacity value (for asserting exact Scene paint order).
fn tagged_draw(tag: f32, reads_backdrop: bool, with_mask: bool) -> Draw {
    Draw {
        mask: with_mask.then(|| Mask {
            mesh: dummy_mesh(),
            mask: dummy_mask(),
            transform: Matrix4::identity(),
        }),
        color: vec![Paint {
            mesh: dummy_mesh(),
            texture: dummy_texture(),
            transform: Matrix4::identity(),
            opacity: tag,
            mask: None,
            render_mode: Default::default(),
            reads_backdrop,
        }]
        .into(),
        ..Draw::default()
    }
}

fn key_press(key: Key) -> DeviceEvent {
    DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
        logical_key: key,
        physical_key: Code::Unidentified,
        state: ElementState::Pressed(0),
        location: Location::Standard,
        text: None,
        repeat: false,
        snapshot: KeyboardState::default(),
    }))
}

/// Wrapper that owns its `Overlay` / `Background` children for `View::apply` to borrow.
struct LayeredHostView {
    bounded: bool,
    key: u64,
    pos: Position,
    draw: Draw,
    hit_policy: HitPolicy,
    focus_policy: FocusPolicy,
    cursor: Option<CursorIcon>,
    ime: Option<Rect3>,
    read_anchor_in_layout: bool,
    read_anchor_in_render: bool,
    place_child_at_anchor: bool,
    retain_on_exit: bool,
    exit_duration: Duration,
    normal_children: Vec<(LayeredHostView, i32)>,
    overlays: Vec<Overlay<LayeredHostView>>,
    backgrounds: Vec<Background<LayeredHostView>>,
    /// Order in which to declare children: (kind, index) where kind: 0=normal, 1=overlay, 2=background.
    order: Vec<(u8, usize)>,
    on_input: Option<Arc<dyn Fn(&DeviceEvent, &mut Context) -> InputEffect + Send + Sync>>,
    log: Arc<Mutex<Vec<(u64, &'static str, Option<[f32; 2]>)>>>,
    seen_anchors: Arc<Mutex<Vec<Option<Position>>>>,
    seen_child_counts: Arc<Mutex<Vec<(usize, usize)>>>,
    layout_calls: Arc<AtomicUsize>,
    render_calls: Arc<AtomicUsize>,
    poll_events: Arc<Mutex<Vec<WidgetState>>>,
    notifications: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
}

impl LayeredHostView {
    fn new(key: u64) -> Self {
        Self {
            bounded: false,
            key,
            pos: Position {
                bounds: Bounds::xy(100.0, 100.0),
                affine: Matrix4::identity(),
            },
            draw: Draw::default(),
            hit_policy: HitPolicy::PASSTHROUGH,
            focus_policy: FocusPolicy::None,
            cursor: None,
            ime: None,
            read_anchor_in_layout: false,
            read_anchor_in_render: false,
            place_child_at_anchor: false,
            retain_on_exit: false,
            exit_duration: Duration::from_millis(50),
            normal_children: Vec::new(),
            overlays: Vec::new(),
            backgrounds: Vec::new(),
            order: Vec::new(),
            on_input: None,
            log: Arc::default(),
            seen_anchors: Arc::default(),
            seen_child_counts: Arc::default(),
            layout_calls: Arc::new(AtomicUsize::new(0)),
            render_calls: Arc::new(AtomicUsize::new(0)),
            poll_events: Arc::default(),
            notifications: Arc::default(),
        }
    }

    fn with_bounds(mut self, x: f32, y: f32) -> Self {
        self.pos.bounds = Bounds::xy(x, y);
        self
    }

    fn with_offset(mut self, x: f32, y: f32) -> Self {
        self.pos.affine = translation(x, y, 0.0);
        self
    }

    fn with_draw(mut self, draw: Draw) -> Self {
        self.draw = draw;
        self
    }

    fn with_hit_policy(mut self, policy: HitPolicy) -> Self {
        self.hit_policy = policy;
        self
    }

    fn with_focus_policy(mut self, policy: FocusPolicy) -> Self {
        self.focus_policy = policy;
        self
    }

    fn with_cursor(mut self, cursor: CursorIcon) -> Self {
        self.cursor = Some(cursor);
        self
    }

    fn with_ime(mut self, ime: Rect3) -> Self {
        self.ime = Some(ime);
        self
    }

    fn with_log(mut self, log: &Arc<Mutex<Vec<(u64, &'static str, Option<[f32; 2]>)>>>) -> Self {
        self.log = Arc::clone(log);
        self
    }

    fn with_notifications(mut self, notifications: &Arc<Mutex<Vec<(u64, WidgetEvent)>>>) -> Self {
        self.notifications = Arc::clone(notifications);
        self
    }

    fn with_on_input(
        mut self,
        f: impl Fn(&DeviceEvent, &mut Context) -> InputEffect + Send + Sync + 'static,
    ) -> Self {
        self.on_input = Some(Arc::new(f));
        self
    }

    fn with_child(self, child: LayeredHostView) -> Self {
        self.with_child_z(child, 0)
    }

    fn with_child_z(mut self, child: LayeredHostView, z_index: i32) -> Self {
        let idx = self.normal_children.len();
        self.normal_children.push((child, z_index));
        self.order.push((0, idx));
        self
    }

    fn with_overlay(mut self, child: LayeredHostView) -> Self {
        let idx = self.overlays.len();
        self.overlays.push(Overlay::new(child));
        self.order.push((1, idx));
        self
    }

    fn with_keyed_overlay(mut self, key: u64, child: LayeredHostView) -> Self {
        let idx = self.overlays.len();
        self.overlays.push(Overlay::new(child).with_key(key));
        self.order.push((1, idx));
        self
    }

    fn with_background(mut self, child: LayeredHostView) -> Self {
        let idx = self.backgrounds.len();
        self.backgrounds.push(Background::new(child));
        self.order.push((2, idx));
        self
    }

    fn with_keyed_background(mut self, key: u64, child: LayeredHostView) -> Self {
        let idx = self.backgrounds.len();
        self.backgrounds.push(Background::new(child).with_key(key));
        self.order.push((2, idx));
        self
    }
}

struct LayeredHostWidget {
    bounded: bool,
    key: u64,
    draw: Draw,
    hit_policy: HitPolicy,
    focus_policy: FocusPolicy,
    cursor: Option<CursorIcon>,
    ime: Option<Rect3>,
    read_anchor_in_layout: bool,
    read_anchor_in_render: bool,
    place_child_at_anchor: bool,
    retain_on_exit: bool,
    exit_duration: Duration,
    exit_deadline: Option<Instant>,
    on_input: Option<Arc<dyn Fn(&DeviceEvent, &mut Context) -> InputEffect + Send + Sync>>,
    log: Arc<Mutex<Vec<(u64, &'static str, Option<[f32; 2]>)>>>,
    seen_anchors: Arc<Mutex<Vec<Option<Position>>>>,
    seen_child_counts: Arc<Mutex<Vec<(usize, usize)>>>,
    layout_calls: Arc<AtomicUsize>,
    render_calls: Arc<AtomicUsize>,
    poll_events: Arc<Mutex<Vec<WidgetState>>>,
    notifications: Arc<Mutex<Vec<(u64, WidgetEvent)>>>,
}

impl View for LayeredHostView {
    type W = LayeredHostWidget;
    type ChildData = Position;

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Position>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            widget.exit_deadline = None;
            widget.hit_policy = self.hit_policy;
            widget.focus_policy = self.focus_policy;
            widget.cursor = self.cursor;
            widget.ime = self.ime;
            widget.read_anchor_in_layout = self.read_anchor_in_layout;
            widget.read_anchor_in_render = self.read_anchor_in_render;
            widget.place_child_at_anchor = self.place_child_at_anchor;
            widget.retain_on_exit = self.retain_on_exit;
            widget.exit_duration = self.exit_duration;
            widget.on_input = self.on_input.clone();
            widget.log = Arc::clone(&self.log);
            widget.seen_anchors = Arc::clone(&self.seen_anchors);
            widget.seen_child_counts = Arc::clone(&self.seen_child_counts);
            widget.layout_calls = Arc::clone(&self.layout_calls);
            widget.render_calls = Arc::clone(&self.render_calls);
            widget.poll_events = Arc::clone(&self.poll_events);
            widget.notifications = Arc::clone(&self.notifications);
            widget
        } else {
            Box::new(LayeredHostWidget {
                bounded: self.bounded,
                key: self.key,
                draw: self.draw.clone(),
                hit_policy: self.hit_policy,
                focus_policy: self.focus_policy,
                cursor: self.cursor,
                ime: self.ime,
                read_anchor_in_layout: self.read_anchor_in_layout,
                read_anchor_in_render: self.read_anchor_in_render,
                place_child_at_anchor: self.place_child_at_anchor,
                retain_on_exit: self.retain_on_exit,
                exit_duration: self.exit_duration,
                exit_deadline: None,
                on_input: self.on_input.clone(),
                log: Arc::clone(&self.log),
                seen_anchors: Arc::clone(&self.seen_anchors),
                seen_child_counts: Arc::clone(&self.seen_child_counts),
                layout_calls: Arc::clone(&self.layout_calls),
                render_calls: Arc::clone(&self.render_calls),
                poll_events: Arc::clone(&self.poll_events),
                notifications: Arc::clone(&self.notifications),
            })
        };
        ctx.children(|ctx| {
            for &(kind, idx) in &self.order {
                match kind {
                    0 => {
                        let (child, z) = &self.normal_children[idx];
                        ctx.child_with_z_index(child, child.pos, *z);
                    }
                    1 => {
                        ctx.child_with(&self.overlays[idx], Position::default());
                    }
                    2 => {
                        ctx.child_with(&self.backgrounds[idx], Position::default());
                    }
                    _ => unreachable!(),
                }
            }
        });
        (widget, Dirty::empty())
    }
}

impl Widget for LayeredHostWidget {
    type V = LayeredHostView;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_, Position>) -> PollEffect {
        let ctx = &mut pass.context();
        self.poll_events.lock().unwrap().push(state);
        if !state.declared && self.retain_on_exit {
            let now = ctx.frame_time();
            let deadline = *self.exit_deadline.get_or_insert(now + self.exit_duration);
            if deadline <= now {
                return state.default_effect();
            }
            return PollEffect {
                active: true,
                dirty: Dirty::empty(),
                next_poll: NextPoll::WaitUntil(deadline),
            };
        }
        state.default_effect()
    }

    fn measure(
        &self,
        constraints: Constraints,
        mut children: MeasureChildren<'_, Position>,
        ctx: &mut Context,
    ) -> Measured {
        let len = children.len();
        let mut visited = 0;
        children.for_each(|_, mut child| {
            visited += 1;
            child.measure(constraints, ctx);
        });
        assert_eq!(len, visited);
        Measured::exact(bounds())
    }

    fn layout(
        &mut self,
        _: Bounds,
        mut children: Children<'_, Position>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        self.layout_calls.fetch_add(1, Ordering::Relaxed);
        let anchor = if self.read_anchor_in_layout || self.place_child_at_anchor {
            let anchor = ctx.anchor();
            self.seen_anchors.lock().unwrap().push(anchor);
            anchor
        } else {
            None
        };
        let len = children.len();
        let mut visited = 0;
        children.for_each(|pos, mut child| {
            visited += 1;
            let placed = if self.place_child_at_anchor {
                if let Some(a) = anchor {
                    Position {
                        bounds: pos.bounds,
                        affine: a.affine * translation(0.0, a.bounds.y, 0.0),
                    }
                } else {
                    *pos
                }
            } else {
                *pos
            };
            child.layout(placed, ctx);
        });
        assert_eq!(len, visited);
        self.seen_child_counts.lock().unwrap().push((len, visited));
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for LayeredHostWidget {
    fn preview_input(&mut self, _: Bounds, event: &DeviceEvent, _: &mut Context) -> InputEffect {
        self.log
            .lock()
            .unwrap()
            .push((self.key, "preview", event.mouse_position()));
        InputEffect::default()
    }

    fn input(&mut self, _: Bounds, event: &DeviceEvent, ctx: &mut Context) -> InputEffect {
        self.log
            .lock()
            .unwrap()
            .push((self.key, "input", event.mouse_position()));
        if let Some(handler) = &self.on_input {
            handler(event, ctx)
        } else {
            InputEffect::default()
        }
    }

    fn notify(&mut self, event: WidgetEvent, _: &mut Context) -> Dirty {
        self.notifications.lock().unwrap().push((self.key, event));
        Dirty::empty()
    }

    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: self.hit_policy,
            focus: self.focus_policy,
            ..Default::default()
        }
    }

    fn cursor(&self, _: Bounds, _: MouseRay, _: &mut Context) -> Option<CursorIcon> {
        self.cursor
    }

    fn ime(&self, _: Bounds, _: &mut Context) -> Option<Rect3> {
        self.ime
    }
}

impl WidgetRender for LayeredHostWidget {
    fn paint_bounds(&self, bounds: Bounds) -> crate::metrics::Extent {
        if self.bounded {
            crate::metrics::Extent::xy(bounds)
        } else {
            crate::metrics::Extent::Unbounded
        }
    }

    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        self.render_calls.fetch_add(1, Ordering::Relaxed);
        if self.read_anchor_in_render {
            let anchor = ctx.anchor();
            self.seen_anchors.lock().unwrap().push(anchor);
        }
        self.draw.clone()
    }
}

fn scene_opacities(scene: &render_interface::Scene) -> Vec<f32> {
    scene
        .phases
        .iter()
        .flat_map(|phase| phase.objects.iter().map(|obj| obj.opacity))
        .collect()
}

#[test]
fn three_layer_paint_order_declaration_order_and_sibling_local_z_index() {
    // Sibling A has z_index = 100 (declared first), Sibling B has z_index = -100 (declared second).
    // Across layers: Background (B1, B2 in declaration order) < Default (B z=-100, A z=100)
    // < Overlay (O1_back z=-10, O1_front z=10, O2).
    let o1_front = LayeredHostView::new(11).with_draw(tagged_draw(0.52, false, false));
    let o1_back = LayeredHostView::new(12).with_draw(tagged_draw(0.51, false, false));
    let o1 = LayeredHostView::new(10)
        .with_child_z(o1_front, 10)
        .with_child_z(o1_back, -10);
    let b1 = LayeredHostView::new(20).with_draw(tagged_draw(0.11, false, false));
    let sib_a = LayeredHostView::new(1)
        .with_draw(tagged_draw(0.32, false, false))
        .with_overlay(o1)
        .with_background(b1);

    let o2 = LayeredHostView::new(13).with_draw(tagged_draw(0.53, true, false));
    let b2 = LayeredHostView::new(21).with_draw(tagged_draw(0.12, false, false));
    let sib_b = LayeredHostView::new(2)
        .with_draw(tagged_draw(0.31, false, false))
        .with_overlay(o2)
        .with_background(b2);

    let root = LayeredHostView::new(0)
        .with_child_z(sib_a, 100)
        .with_child_z(sib_b, -100);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([400.0, 300.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(400.0, 300.0), env);

    let scene = ui.render(env).unwrap();
    assert_eq!(
        scene_opacities(&scene),
        vec![0.11, 0.12, 0.31, 0.32, 0.51, 0.52, 0.53]
    );
    // O2 marked reads_backdrop = true -> opens a second phase after all earlier layers.
    assert_eq!(scene.phases.len(), 2);
    assert_eq!(scene.phases[0].objects.len(), 6);
    assert_eq!(scene.phases[1].objects.len(), 1);
    assert_eq!(scene.phases[1].objects[0].opacity, 0.53);
    assert!(Layer::Background < Layer::Default && Layer::Default < Layer::Overlay);
}

#[test]
fn overlay_escapes_ancestor_draw_mask_transform_and_hit_policy_clip() {
    let log = Arc::default();
    let popup = LayeredHostView::new(2)
        .with_bounds(50.0, 40.0)
        .with_offset(100.0, 80.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.9, false, false))
        .with_log(&log);
    let overlay_root = LayeredHostView::new(3)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(popup)
        .with_log(&log);
    let clipped_parent = LayeredHostView::new(1)
        .with_bounds(20.0, 20.0)
        .with_offset(30.0, 40.0)
        .with_hit_policy(HitPolicy::CLIP_OPAQUE)
        .with_draw(tagged_draw(0.5, false, true))
        .with_overlay(overlay_root)
        .with_log(&log);
    let root = LayeredHostView::new(0)
        .with_bounds(400.0, 300.0)
        .with_child(clipped_parent)
        .with_log(&log);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([400.0, 300.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(400.0, 300.0), env);

    let scene = ui.render(env).unwrap();
    assert_eq!(scene.phases[0].objects.len(), 2);
    // Clipped Default parent carries the mask and offset (30, 40).
    let parent_obj = &scene.phases[0].objects[0];
    assert!(parent_obj.mask.is_some());
    assert_eq!(parent_obj.transform, translation(30.0, 40.0, 0.0));
    // Overlay popup escapes both mask and parent transform -> exact (100, 80).
    let overlay_obj = &scene.phases[0].objects[1];
    assert_eq!(overlay_obj.mask, None);
    assert_eq!(overlay_obj.transform, translation(100.0, 80.0, 0.0));

    // Clicking (115, 92) is outside clipped_parent (30..50, 40..60), yet hits popup!
    let _ = ui.input(&mouse_event(115.0, 92.0), env);
    let events = log.lock().unwrap().clone();
    // Preview: overlay_root(3) -> popup(2); Bubble: popup(2) -> overlay_root(3).
    // Does NOT bubble to clipped_parent(1) or root(0)!
    assert_eq!(
        events,
        vec![
            (3, "preview", Some([115.0, 92.0])),
            (2, "preview", Some([15.0, 12.0])),
            (2, "input", Some([15.0, 12.0])),
            (3, "input", Some([115.0, 92.0])),
        ]
    );
}

#[test]
fn detached_portals_are_excluded_from_parent_layout_children_and_cache_invalidation() {
    let child1 = LayeredHostView::new(1).with_bounds(20.0, 20.0);
    let child2 = LayeredHostView::new(2).with_bounds(20.0, 20.0);
    let overlay_content = LayeredHostView::new(10).with_bounds(50.0, 50.0);
    let bg_content = LayeredHostView::new(20).with_bounds(50.0, 50.0);

    let root = LayeredHostView::new(0)
        .with_child(child1)
        .with_keyed_overlay(100, overlay_content)
        .with_keyed_background(200, bg_content)
        .with_child(child2);
    let counts = Arc::clone(&root.seen_child_counts);
    let root_layouts = Arc::clone(&root.layout_calls);
    let root_polls = Arc::clone(&root.poll_events);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 200.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);

    // Before layout, render must fail with LayoutRequired (validating portal content too).
    assert!(matches!(ui.render(env), Err(RenderError::LayoutRequired)));

    ui.layout(Bounds::xy(200.0, 200.0), env);
    ui.render(env).unwrap();
    let _ = ui.poll(env);

    // Parent only saw the 2 normal children, never the Overlay or Background portals.
    assert_eq!(*counts.lock().unwrap(), vec![(2, 2)]);
    assert_eq!(root_layouts.load(Ordering::Relaxed), 1);

    // Add a second overlay: parent's layout cache stays valid.
    let extra_overlay = LayeredHostView::new(11).with_bounds(30.0, 30.0);
    let root_with_extra = LayeredHostView {
        seen_child_counts: Arc::clone(&counts),
        layout_calls: Arc::clone(&root_layouts),
        poll_events: Arc::clone(&root_polls),
        render_calls: Arc::clone(&root.render_calls),
        ..LayeredHostView::new(0)
            .with_child(LayeredHostView::new(1).with_bounds(20.0, 20.0))
            .with_keyed_overlay(100, LayeredHostView::new(10).with_bounds(50.0, 50.0))
            .with_keyed_overlay(101, extra_overlay)
            .with_keyed_background(200, LayeredHostView::new(20).with_bounds(50.0, 50.0))
            .with_child(LayeredHostView::new(2).with_bounds(20.0, 20.0))
    };
    ui.update(&root_with_extra, env);
    let _ = ui.poll(env);
    // An unplaced overlay must prevent even an uncached root from drawing.
    ui.clear_caches(Dirty::RENDER);
    assert!(matches!(ui.render(env), Err(RenderError::LayoutRequired)));
    assert_eq!(root.render_calls.load(Ordering::Relaxed), 1);
    let _ = ui.poll(env);
    assert_eq!(
        root_polls.lock().unwrap().last(),
        Some(&WidgetState {
            declared: true,
            active: true
        })
    );

    ui.layout(Bounds::xy(200.0, 200.0), env);
    ui.render(env).unwrap();
    assert_eq!(root.render_calls.load(Ordering::Relaxed), 2);
    // Parent's own layout remained cached despite adding a detached Overlay child!
    assert_eq!(root_layouts.load(Ordering::Relaxed), 1);
}

#[test]
fn dropping_the_last_portal_clears_the_cached_flag_without_relayout() {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let view = LayeredHostView::new(0)
        .with_child(LayeredHostView::new(1).with_overlay(LayeredHostView::new(2)));
    ui.update(&view, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let root = ui.tree.root().unwrap();
    let has_portals = |ui: &StandaloneUi| {
        ui.tree.node_ref(root).unwrap().caches().spatial.unwrap().has_portals
    };
    assert!(has_portals(&ui));

    let without = LayeredHostView::new(0).with_child(LayeredHostView::new(1));
    ui.update(&without, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    assert!(!has_portals(&ui));
    assert_eq!(without.layout_calls.load(Ordering::Relaxed), 0);
}

#[test]
fn zero_frame_lag_anchor_tracks_scroll_affine_while_caching_anchor_and_static_overlays() {
    let anchored_anchors = Arc::default();
    let anchored_layouts = Arc::new(AtomicUsize::new(0));
    let render_anchor_seen = Arc::default();
    let render_anchor_calls = Arc::new(AtomicUsize::new(0));
    let static_layouts = Arc::new(AtomicUsize::new(0));
    let static_renders = Arc::new(AtomicUsize::new(0));
    let anchor_layouts = Arc::new(AtomicUsize::new(0));
    let default_anchors = Arc::default();

    let build_tree = |scroll_y: f32| {
        let mut anchored_popup = LayeredHostView::new(10).with_bounds(40.0, 20.0);
        anchored_popup.read_anchor_in_layout = true;
        anchored_popup.seen_anchors = Arc::clone(&anchored_anchors);
        anchored_popup.layout_calls = Arc::clone(&anchored_layouts);

        let mut render_anchored = LayeredHostView::new(12).with_bounds(40.0, 20.0);
        render_anchored.read_anchor_in_render = true;
        render_anchored.seen_anchors = Arc::clone(&render_anchor_seen);
        render_anchored.render_calls = Arc::clone(&render_anchor_calls);

        let mut static_dialog = LayeredHostView::new(11).with_bounds(100.0, 100.0);
        static_dialog.layout_calls = Arc::clone(&static_layouts);
        static_dialog.render_calls = Arc::clone(&static_renders);

        let mut anchor = LayeredHostView::new(2)
            .with_bounds(60.0, 25.0)
            .with_offset(20.0, 30.0)
            .with_keyed_overlay(100, anchored_popup)
            .with_keyed_overlay(101, static_dialog)
            .with_keyed_overlay(102, render_anchored);
        anchor.layout_calls = Arc::clone(&anchor_layouts);

        let scroll_content = LayeredHostView::new(1)
            .with_bounds(200.0, 200.0)
            .with_offset(0.0, scroll_y)
            .with_child(anchor);

        let mut root = LayeredHostView::new(0)
            .with_bounds(400.0, 300.0)
            .with_child(scroll_content);
        root.read_anchor_in_layout = true;
        root.seen_anchors = Arc::clone(&default_anchors);
        root
    };

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([400.0, 300.0]);

    // Frame 1: scroll_y = 0
    ui.update(&build_tree(0.0), env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(400.0, 300.0), env);
    ui.render(env).unwrap();

    // Default tree sees anchor == None.
    assert_eq!(*default_anchors.lock().unwrap(), vec![None]);
    // Overlay sees anchor with 0-frame lag on the very first layout.
    let expected_f1 = Some(Position {
        bounds: Bounds::xy(60.0, 25.0),
        affine: translation(20.0, 30.0, 0.0),
    });
    assert_eq!(*anchored_anchors.lock().unwrap(), vec![expected_f1]);
    assert_eq!(*render_anchor_seen.lock().unwrap(), vec![expected_f1]);
    assert_eq!(anchor_layouts.load(Ordering::Relaxed), 1);
    assert_eq!(anchored_layouts.load(Ordering::Relaxed), 1);
    assert_eq!(static_layouts.load(Ordering::Relaxed), 1);
    assert_eq!(static_renders.load(Ordering::Relaxed), 1);
    assert_eq!(render_anchor_calls.load(Ordering::Relaxed), 1);

    // Frame 2: scroll_y = -15 -> ScrollView only changes scroll_content's placement affine.
    // Anchor widget's own layout stays CACHED!
    ui.update(&build_tree(-15.0), env);
    ui.layout(Bounds::xy(400.0, 300.0), env);
    ui.render(env).unwrap();

    let expected_f2 = Some(Position {
        bounds: Bounds::xy(60.0, 25.0),
        affine: translation(20.0, 15.0, 0.0),
    });
    assert_eq!(
        anchor_layouts.load(Ordering::Relaxed),
        1,
        "anchor layout must stay cached when only ancestor affine changes"
    );
    assert_eq!(
        anchored_layouts.load(Ordering::Relaxed),
        2,
        "anchored overlay must re-layout with 0-frame lag"
    );
    assert_eq!(anchored_anchors.lock().unwrap().last(), Some(&expected_f2));
    assert_eq!(
        render_anchor_calls.load(Ordering::Relaxed),
        2,
        "overlay reading ctx.anchor() in render must re-render when anchor moves"
    );
    assert_eq!(render_anchor_seen.lock().unwrap().last(), Some(&expected_f2));
    assert_eq!(
        static_layouts.load(Ordering::Relaxed),
        1,
        "non-anchored overlay layout must remain cached"
    );
    assert_eq!(
        static_renders.load(Ordering::Relaxed),
        1,
        "non-anchored overlay render must remain cached"
    );
}

#[test]
fn nested_overlays_resolve_anchors_with_zero_frame_lag_and_stack_in_declaration_order() {
    let log = Arc::default();
    let dropdown_anchors = Arc::default();

    let dropdown_item = LayeredHostView::new(30)
        .with_bounds(80.0, 20.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.9, false, false))
        .with_log(&log);
    let mut dropdown_root = LayeredHostView::new(29)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(dropdown_item)
        .with_log(&log);
    dropdown_root.place_child_at_anchor = true;
    dropdown_root.seen_anchors = Arc::clone(&dropdown_anchors);

    let select_btn = LayeredHostView::new(20)
        .with_bounds(80.0, 30.0)
        .with_offset(100.0, 50.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.6, false, false))
        .with_overlay(dropdown_root)
        .with_log(&log);
    let dialog_root = LayeredHostView::new(19)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.5, false, false))
        .with_child(select_btn)
        .with_log(&log);

    let trigger = LayeredHostView::new(1)
        .with_bounds(50.0, 20.0)
        .with_offset(10.0, 10.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.2, false, false))
        .with_overlay(dialog_root)
        .with_log(&log);
    let root = LayeredHostView::new(0)
        .with_bounds(400.0, 300.0)
        .with_child(trigger)
        .with_log(&log);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([400.0, 300.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(400.0, 300.0), env);

    // Dropdown received SelectBtn's exact window-space Position (100, 50) (not shifted by trigger's (10, 10)).
    assert_eq!(
        *dropdown_anchors.lock().unwrap(),
        vec![Some(Position {
            bounds: Bounds::xy(80.0, 30.0),
            affine: translation(100.0, 50.0, 0.0),
        })]
    );

    // Paint order: trigger(0.2) -> dialog(0.5) -> select_btn(0.6) -> dropdown_item(0.9).
    let scene = ui.render(env).unwrap();
    assert_eq!(scene_opacities(&scene), vec![0.2, 0.5, 0.6, 0.9]);

    // Dropdown item was placed right below select_btn at (100, 80), size (80, 20).
    // Clicking (110, 85) hits dropdown_item (above dialog_root) and bubbles only to dropdown_root(29)!
    let _ = ui.input(&mouse_event(110.0, 85.0), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (29, "preview", Some([110.0, 85.0])),
            (30, "preview", Some([10.0, 5.0])),
            (30, "input", Some([10.0, 5.0])),
            (29, "input", Some([110.0, 85.0])),
        ]
    );
}

#[test]
fn a_culled_first_layer_still_selects_the_initial_snapshot_camera() {
    use crate::layer::{Camera, DepthRange};
    let mut first = LayeredHostView::new(2)
        .with_offset(0., 300.)
        .with_draw(tagged_draw(0.4, false, false));
    first.bounded = true;
    let root = LayeredHostView::new(0)
        .with_draw(tagged_draw(0.8, true, false))
        .with_background(LayeredHostView::new(1).with_child(first));
    let background = Camera::perspective_ui([100.; 2], 100.);
    let mut ui = StandaloneUi::new().with_layer_camera(
        Layer::Background,
        background,
        DepthRange::new(1., 200.),
    );
    let env = FrameEnv::default();
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(100., 100.), env);
    let scene = ui.render(env).unwrap();
    assert_eq!(scene.camera, background);
    assert_eq!(scene.camera_changes.len(), 1);
    assert_eq!(scene.camera_changes[0].before, 1);
    assert_eq!(scene.phases.len(), 2);
    assert_eq!(scene_opacities(&scene), [0., 0.8]);
}

#[test]
fn offscreen_overlay_prefix_clears_depth_before_the_next_backdrop_snapshot() {
    let mut prefix = LayeredHostView::new(2)
        .with_offset(0., 200.)
        .with_draw(tagged_draw(0.4, false, false));
    prefix.bounded = true;
    let overlay = LayeredHostView::new(1)
        .with_child(prefix)
        .with_child(LayeredHostView::new(3).with_draw(tagged_draw(0.8, true, false)));
    let root = LayeredHostView::new(0)
        .with_draw(tagged_draw(0.2, false, false))
        .with_overlay(overlay);
    let env = FrameEnv::default().with_viewport_size([100.; 2]);
    let mut ui = StandaloneUi::new().with_depth_test(true);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(100., 100.), env);
    let scene = ui.render(env).unwrap();
    assert_eq!(scene.depth_clear_before, [1]);
    assert_eq!(scene.phases.len(), 2);
    assert_eq!(scene.phases[0].objects.len(), 2);
    assert_eq!(scene_opacities(&scene), [0.2, 0., 0.8]);
}

#[test]
fn layer_loads_control_depth_without_splitting_backdrop_phases() {
    use crate::layer::DepthLoad::{Clear, Load};
    let log = Arc::default();
    let target = |key, z| {
        let mut view = LayeredHostView::new(key)
            .with_log(&log)
            .with_draw(tagged_draw(0.5, key == 2, false))
            .with_hit_policy(HitPolicy::OPAQUE);
        view.pos.affine = translation(0., 0., z);
        view
    };
    let root = LayeredHostView::new(0)
        .with_background(LayeredHostView::new(10).with_child(target(1, -10.)))
        .with_child(target(2, 0.))
        .with_overlay(LayeredHostView::new(20).with_child(target(3, 10.)))
        .with_overlay(LayeredHostView::new(30).with_child(target(4, 20.)));
    let env = FrameEnv::default();
    for (enabled, default, overlay, winner, clears) in [
        (true, Clear, Clear, 3, vec![1, 2]),
        (true, Load, Clear, 3, vec![2]),
        (true, Clear, Load, 2, vec![1]),
        (true, Load, Load, 1, vec![]),
        (false, Clear, Clear, 4, vec![]),
    ] {
        let mut ui = StandaloneUi::new()
            .with_depth_test(enabled)
            .with_layer_depth(Layer::Default, default)
            .with_layer_depth(Layer::Overlay, overlay);
        ui.update(&root, env);
        let _ = ui.poll(env);
        ui.layout(bounds(), env);
        let scene = ui.render(env).unwrap();
        assert_eq!(scene.depth_clear_before, clears);
        assert_eq!(scene.phases.len(), 2);
        assert_eq!(scene.phases[1].objects[1].transform[(2, 3)], 10.);
        let _ = ui.input(&mouse_event(3., 4.), env);
        let mut log = log.lock().unwrap();
        assert_eq!(log[0].0, winner);
        log.clear();
    }
}

#[test]
fn infinite_far_camera_installed_after_layout_keeps_visible_hits() {
    use crate::layer::{Camera, Projection};
    let log = Arc::default();
    let mut child = LayeredHostView::new(1)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_log(&log);
    child.pos.affine = translation(0., 0., 2.);
    let view = Overlay::new(LayeredHostView::new(0).with_child(child));
    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default();
    ui.update(&view, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(100., 100.), env);
    // (x, -y, z - 1, z) maps the far endpoint at NDC Z=1 to infinity.
    let mut projection = Matrix4::identity();
    projection[(1, 1)] = -1.;
    projection[(2, 3)] = -1.;
    projection[(3, 2)] = 1.;
    projection[(3, 3)] = 0.;
    let camera = Camera {
        projection: Projection::Custom(projection),
        ..Camera::default()
    };
    ui = ui.with_camera(camera);
    assert_eq!(ui.render(env).unwrap().camera, camera);
    // World (1, 1, 2) projects to NDC (0.5, -0.5), or pixel (75, 75).
    let _ = ui.input(&mouse_event(75., 75.), env);
    let [x, y] = log.lock().unwrap()[0].2.unwrap();
    assert!((x - 1.).abs() < 0.001 && (y - 1.).abs() < 0.001);
}

#[test]
fn custom_camera_keeps_projected_parent_clips_on_the_near_plane() {
    use crate::layer::{Camera, Projection};
    let log = Arc::default();
    let mut child = LayeredHostView::new(1)
        .with_log(&log)
        .with_hit_policy(HitPolicy::OPAQUE);
    child.pos.affine = translation(0., 0., 0.5);
    let view = LayeredHostView::new(0)
        .with_hit_policy(HitPolicy::CLIP_OPAQUE)
        .with_child(child);
    let camera = Camera {
        projection: Projection::Custom(Matrix4::identity()),
        ..Camera::default()
    };
    let mut ui = StandaloneUi::new().with_camera(camera);
    let env = FrameEnv::default().with_viewport_size([100.; 2]);
    ui.update(&view, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(100., 100.), env);
    let _ = ui.input(&mouse_event(75., 25.), env);
    assert_eq!(log.lock().unwrap()[0].2, Some([0.5, 0.5]));
}

#[test]
fn layer_cameras_route_hover_capture_and_ime_in_the_receivers_space() {
    use crate::layer::{Camera, DepthRange};
    let log = Arc::default();
    let mut target = LayeredHostView::new(1)
        .with_draw(tagged_draw(1., false, false))
        .with_bounds(40., 40.)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_ime(Rect3::xy([4., 8.], [16., 8.]))
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_on_input(|_, _| InputEffect {
            capture: PointerCapture::Shared,
            ..Default::default()
        })
        .with_log(&log);
    target.pos.affine = translation(0., 0., 100.);
    let overlay = LayeredHostView::new(2)
        .with_draw(tagged_draw(1., false, false))
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_bounds(20., 20.)
        .with_log(&log);
    let root = LayeredHostView::new(0)
        .with_child(target)
        .with_overlay(LayeredHostView::new(3).with_child(overlay));
    // Standalone hosts may supply only the root bounds.
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new()
        .with_camera(Camera::perspective_ui([200.; 2], 100.))
        .with_depth_range(1., 400.)
        .with_layer_camera(
            Layer::Overlay,
            Camera::default(),
            DepthRange::new(-10., 10.),
        );
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200., 200.), env);
    let scene = ui.render(env).unwrap();
    assert_eq!(scene.camera_changes.len(), 1);
    assert_eq!(scene.camera_changes[0].before, 1);
    let _ = ui.input(
        &mouse_click_event(
            60.,
            60.,
            PhysicalMouseButton::Left,
            ElementState::Pressed(0),
        ),
        env,
    );
    let area = ui.ime_cursor_area().unwrap();
    for (v, expected) in area
        .position
        .into_iter()
        .chain(area.size)
        .zip([52., 54., 8., 4.])
    {
        assert!((v - expected).abs() < 0.001);
    }
    log.lock().unwrap().clear();
    let _ = ui.input(&mouse_event(10., 10.), env);
    let log = log.lock().unwrap();
    for (key, x) in [(1, -80.), (2, 10.)] {
        let xy = log
            .iter()
            .find(|e| e.0 == key && e.1 == "input")
            .unwrap()
            .2
            .unwrap();
        assert!((xy[0] - x).abs() < 0.001 && (xy[1] - x).abs() < 0.001);
    }
}

#[test]
#[should_panic(expected = "cannot load depth into a different Overlay camera")]
fn different_cameras_reject_shared_depth() {
    use crate::layer::{Camera, DepthLoad, DepthRange};
    let mut ui = StandaloneUi::new()
        .with_layer_camera(Layer::Overlay, Camera::default(), DepthRange::new(-1., 1.))
        .with_layer_depth(Layer::Overlay, DepthLoad::Load);
    let env = FrameEnv::default().with_viewport_size([100.; 2]);
    ui.update(&LayeredHostView::new(0), env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
}

#[test]
fn empty_default_layer_preserves_a_clear_for_the_next_loaded_layer() {
    let root = LayeredHostView::new(0)
        .with_background(LayeredHostView::new(1).with_draw(tagged_draw(0.1, false, false)))
        .with_overlay(LayeredHostView::new(2).with_draw(tagged_draw(0.2, false, false)));
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new()
        .with_depth_test(true)
        .with_layer_depth(Layer::Overlay, crate::layer::DepthLoad::Load);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let scene = ui.render(env).unwrap();
    assert_eq!(scene.phases.len(), 1);
    assert_eq!(scene.depth_clear_before, [1]);
}

#[test]
fn hit_test_reverse_order_opaque_blocking_and_passthrough_fallthrough() {
    let log = Arc::default();

    let bg = LayeredHostView::new(30)
        .with_bounds(200.0, 200.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_log(&log);
    let default_btn = LayeredHostView::new(10)
        .with_bounds(100.0, 100.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_log(&log);
    let overlay_panel = LayeredHostView::new(21)
        .with_bounds(50.0, 50.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_log(&log);
    let overlay_1 = LayeredHostView::new(20)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(overlay_panel)
        .with_log(&log);
    let overlay_2_btn = LayeredHostView::new(23)
        .with_bounds(25.0, 25.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_log(&log);
    let overlay_2 = LayeredHostView::new(22)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(overlay_2_btn)
        .with_log(&log);

    let root = LayeredHostView::new(0)
        .with_bounds(200.0, 200.0)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_background(bg)
        .with_child(default_btn)
        .with_overlay(overlay_1)
        .with_overlay(overlay_2)
        .with_log(&log);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([200.0, 200.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 200.0), env);

    // (10, 10): hits Overlay 2 (topmost) and stops at overlay_2(22).
    let _ = ui.input(&mouse_event(10.0, 10.0), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (22, "preview", Some([10.0, 10.0])),
            (23, "preview", Some([10.0, 10.0])),
            (23, "input", Some([10.0, 10.0])),
            (22, "input", Some([10.0, 10.0])),
        ]
    );
    log.lock().unwrap().clear();

    // (35, 35): falls through Overlay 2 (PASSTHROUGH) -> hits Overlay 1 panel (21).
    let _ = ui.input(&mouse_event(35.0, 35.0), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (20, "preview", Some([35.0, 35.0])),
            (21, "preview", Some([35.0, 35.0])),
            (21, "input", Some([35.0, 35.0])),
            (20, "input", Some([35.0, 35.0])),
        ]
    );
    log.lock().unwrap().clear();

    // (75, 75): falls through both Overlays -> hits Default btn (10) -> bubbles to root (0).
    let _ = ui.input(&mouse_event(75.0, 75.0), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (0, "preview", Some([75.0, 75.0])),
            (10, "preview", Some([75.0, 75.0])),
            (10, "input", Some([75.0, 75.0])),
            (0, "input", Some([75.0, 75.0])),
        ]
    );
    log.lock().unwrap().clear();

    // (150, 150): falls through Overlays & Default -> hits Background (30), stops at bg root.
    let _ = ui.input(&mouse_event(150.0, 150.0), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (30, "preview", Some([150.0, 150.0])),
            (30, "input", Some([150.0, 150.0])),
        ]
    );
}

#[test]
fn focus_keyboard_tab_ime_cursor_and_programmatic_focus_in_overlay_without_double_transform() {
    let log = Arc::default();
    let notifications = Arc::default();

    let default_tab = LayeredHostView::new(1)
        .with_bounds(40.0, 20.0)
        .with_offset(300.0, 400.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_log(&log)
        .with_notifications(&notifications);

    let overlay_input = LayeredHostView::new(20)
        .with_bounds(80.0, 30.0)
        .with_offset(20.0, 30.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_cursor(CursorIcon::Text)
        .with_ime(Rect3::xy([5.0, 7.0], [12.0, 16.0]))
        .with_on_input(|ev, ctx| {
            if let DeviceEventData::Keyboard(key) = ev.event()
                && key.logical_key == Key::Named(NamedKey::Escape)
            {
                ctx.release_focus();
            }
            InputEffect::default()
        })
        .with_log(&log)
        .with_notifications(&notifications);

    let overlay_requester = LayeredHostView::new(21)
        .with_bounds(40.0, 20.0)
        .with_offset(120.0, 30.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_focus_policy(FocusPolicy::Focusable)
        .with_on_input(|_, ctx| {
            ctx.request_focus();
            InputEffect::default()
        })
        .with_log(&log)
        .with_notifications(&notifications);

    let dialog = LayeredHostView::new(19)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(overlay_input)
        .with_child(overlay_requester)
        .with_log(&log)
        .with_notifications(&notifications);

    let bg_tab = LayeredHostView::new(30)
        .with_bounds(40.0, 20.0)
        .with_offset(10.0, 200.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_focus_policy(FocusPolicy::TabStop)
        .with_log(&log)
        .with_notifications(&notifications);

    // Put the Overlay under a heavily translated logical parent (300, 400)!
    let shifted_parent = LayeredHostView::new(2)
        .with_bounds(100.0, 100.0)
        .with_offset(300.0, 400.0)
        .with_overlay(dialog)
        .with_log(&log)
        .with_notifications(&notifications);

    let root = LayeredHostView::new(0)
        .with_bounds(600.0, 600.0)
        .with_child(default_tab)
        .with_child(shifted_parent)
        .with_background(bg_tab)
        .with_log(&log)
        .with_notifications(&notifications);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([600.0, 600.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(600.0, 600.0), env);

    // 1. Click overlay_input at (25, 35) -> focuses it, resolves cursor & IME without (300, 400) shift!
    let click = mouse_click_event(
        25.0,
        35.0,
        PhysicalMouseButton::Left,
        ElementState::Pressed(0),
    );
    let _ = ui.input(&click, env);
    assert_eq!(ui.cursor_icon(), CursorIcon::Text);
    assert_eq!(
        ui.ime_cursor_area(),
        Some(ScreenRect {
            position: [25.0, 37.0],
            size: [12.0, 16.0],
        }),
        "IME rect must compose from portal visual root without logical parent (300, 400) offset"
    );

    // 2. Keyboard event dispatches to overlay_input(20) and bubbles only to dialog(19).
    // (Notice local mouse position is [-20, -30], NOT [-320, -430] — no logical parent transform!)
    log.lock().unwrap().clear();
    let _ = ui.input(&key_press(Key::Named(NamedKey::Enter)), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (19, "preview", Some([0.0, 0.0])),
            (20, "preview", Some([-20.0, -30.0])),
            (20, "input", Some([-20.0, -30.0])),
            (19, "input", Some([0.0, 0.0])),
        ]
    );

    // 3. Escape triggers ctx.release_focus() -> IME disabled.
    let _ = ui.input(&key_press(Key::Named(NamedKey::Escape)), env);
    assert_eq!(ui.ime_cursor_area(), None);

    // 4. Tab traversal cycles through default_tab(1) -> overlay_input(20) -> bg_tab(30) -> default_tab(1).
    notifications.lock().unwrap().clear();
    let tab = key_press(Key::Named(NamedKey::Tab));
    let _ = ui.input(&tab, env); // -> default_tab(1)
    let _ = ui.input(&tab, env); // -> overlay_input(20)
    assert!(ui.is_ime_allowed());
    let _ = ui.input(&tab, env); // -> bg_tab(30)
    assert!(!ui.is_ime_allowed());
    let _ = ui.input(&tab, env); // -> wraps to default_tab(1)

    let focused_keys: Vec<u64> = notifications
        .lock()
        .unwrap()
        .iter()
        .filter_map(|(k, ev)| match ev {
            WidgetEvent::FocusChanged {
                presence: Presence::Direct,
                reason: FocusReason::Keyboard,
            } => Some(*k),
            _ => None,
        })
        .collect();
    assert_eq!(focused_keys, vec![1, 20, 30, 1]);

    // 5. Programmatic request_focus() inside overlay works cleanly.
    notifications.lock().unwrap().clear();
    let _ = ui.input(&mouse_event(130.0, 35.0), env);
    let direct_focus: Vec<u64> = notifications
        .lock()
        .unwrap()
        .iter()
        .filter_map(|(k, ev)| match ev {
            WidgetEvent::FocusChanged {
                presence: Presence::Direct,
                reason: FocusReason::Programmatic,
            } => Some(*k),
            _ => None,
        })
        .collect();
    assert_eq!(direct_focus, vec![21]);
}

#[test]
fn pointer_capture_exclusive_and_shared_respect_visual_transforms_and_three_layer_order() {
    let log = Arc::default();

    // Exclusive capture inside an Overlay under a shifted logical parent (500, 500).
    let cap_widget = LayeredHostView::new(10)
        .with_bounds(40.0, 40.0)
        .with_offset(20.0, 30.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_cursor(CursorIcon::Grabbing)
        .with_on_input(|ev, _| {
            let capture = match ev.event() {
                DeviceEventData::MouseInput {
                    event:
                        Some(matcha_window::event::device_event::MouseInput::Click {
                            click_state: ElementState::Released(_),
                            ..
                        }),
                    ..
                } => PointerCapture::None,
                _ => PointerCapture::Exclusive,
            };
            InputEffect {
                capture,
                ..InputEffect::default()
            }
        })
        .with_log(&log);
    let dialog = LayeredHostView::new(9).with_child(cap_widget);
    let shifted = LayeredHostView::new(1)
        .with_offset(500.0, 500.0)
        .with_overlay(dialog);
    let root = LayeredHostView::new(0)
        .with_bounds(800.0, 800.0)
        .with_child(shifted);

    let mut ui = StandaloneUi::new();
    let env = FrameEnv::default().with_viewport_size([800.0, 800.0]);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(800.0, 800.0), env);

    let press = mouse_click_event(25.0, 35.0, PhysicalMouseButton::Left, ElementState::Pressed(0));
    let _ = ui.input(&press, env);
    log.lock().unwrap().clear();

    // Move far outside (100, 150) -> delivered directly to cap_widget with local (80, 120)!
    let _ = ui.input(&mouse_event(100.0, 150.0), env);
    assert_eq!(
        *log.lock().unwrap(),
        vec![(10, "input", Some([80.0, 120.0]))]
    );
    assert_eq!(ui.cursor_icon(), CursorIcon::Grabbing);

    // Now test Shared capture reverse paint order across Overlay_2 > Overlay_1 > Default > Background!
    let shared_log = Arc::default();
    let make_shared = |key: u64, x: f32, cursor: CursorIcon| {
        LayeredHostView::new(key)
            .with_bounds(20.0, 20.0)
            .with_offset(x, 0.0)
            .with_hit_policy(HitPolicy::OPAQUE)
            .with_cursor(cursor)
            .with_on_input(|_, _| InputEffect {
                capture: PointerCapture::Shared,
                ..InputEffect::default()
            })
            .with_log(&shared_log)
    };

    let root_shared = LayeredHostView::new(0)
        .with_bounds(400.0, 200.0)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_background(
            LayeredHostView::new(100).with_child(make_shared(1, 0.0, CursorIcon::Move)),
        )
        .with_child(make_shared(2, 40.0, CursorIcon::Pointer))
        .with_overlay(
            LayeredHostView::new(101).with_child(make_shared(3, 80.0, CursorIcon::Text)),
        )
        .with_overlay(
            LayeredHostView::new(102).with_child(make_shared(4, 120.0, CursorIcon::Crosshair)),
        );

    let mut ui2 = StandaloneUi::new();
    ui2.update(&root_shared, env);
    let _ = ui2.poll(env);
    ui2.layout(Bounds::xy(400.0, 200.0), env);

    // Acquire shared capture on all 4 in arbitrary order (Background, Default, Overlay1, Overlay2).
    for x in [5.0, 45.0, 85.0, 125.0] {
        let _ = ui2.input(&mouse_event(x, 5.0), env);
    }
    shared_log.lock().unwrap().clear();

    // Move to empty area (300, 100): all 4 receive direct input in strict reverse paint order:
    // Overlay2(4) -> Overlay1(3) -> Default(2) -> Background(1).
    let _ = ui2.input(&mouse_event(300.0, 100.0), env);
    let order: Vec<u64> = shared_log
        .lock()
        .unwrap()
        .iter()
        .map(|(k, _, _)| *k)
        .collect();
    assert_eq!(order, vec![4, 3, 2, 1]);
    // Cursor falls back to highest-priority shared holder -> Overlay2's Crosshair!
    assert_eq!(ui2.cursor_icon(), CursorIcon::Crosshair);
}

#[test]
fn exiting_portal_content_and_exiting_logical_ancestor_render_without_input() {
    let now = Instant::now();
    let delay = Duration::from_millis(40);
    let env = FrameEnv::default()
        .with_viewport_size([200.0, 200.0])
        .with_frame_time(now);

    let log = Arc::default();
    let notifications = Arc::default();

    let overlay_btn = LayeredHostView::new(20)
        .with_bounds(50.0, 50.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_focus_policy(FocusPolicy::Focusable)
        .with_draw(tagged_draw(0.8, false, false))
        .with_log(&log)
        .with_notifications(&notifications);

    let mut ancestor = LayeredHostView::new(1)
        .with_bounds(50.0, 50.0)
        .with_draw(tagged_draw(0.3, false, false))
        .with_keyed_overlay(100, overlay_btn);
    ancestor.retain_on_exit = true;
    ancestor.exit_duration = delay;

    let root = LayeredHostView::new(0)
        .with_bounds(200.0, 200.0)
        .with_child(ancestor);

    let mut ui = StandaloneUi::new();
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 200.0), env);

    // Click overlay_btn while active -> hits & focuses it.
    let click = mouse_click_event(10.0, 10.0, PhysicalMouseButton::Left, ElementState::Pressed(0));
    let _ = ui.input(&click, env);
    assert!(log.lock().unwrap().iter().any(|(k, _, _)| *k == 20));

    // Now omit the logical ancestor! Ancestor enters Exiting (retaining for `delay`).
    let empty_root = LayeredHostView::new(0).with_bounds(200.0, 200.0);
    ui.update(&empty_root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + delay));
    let mid = env.with_frame_time(now + delay / 2);
    assert_eq!(ui.poll(mid).next_poll, NextPoll::WaitUntil(now + delay));
    ui.layout(Bounds::xy(200.0, 200.0), mid);

    // Overlay still renders while its logical ancestor is animating out!
    let scene = ui.render(mid).unwrap();
    assert_eq!(scene_opacities(&scene), vec![0.3, 0.8]);

    // Sync & input: exiting logical ancestor deactivates portal -> focus cleared, no hit!
    log.lock().unwrap().clear();
    let _ = ui.sync_input_state(mid);
    let _ = ui.input(&mouse_event(10.0, 10.0), mid);
    assert!(log.lock().unwrap().is_empty());

    // Once exit animation completes, ancestor and its overlay are dropped.
    let due = env.with_frame_time(now + delay);
    let summary = ui.poll(due);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    ui.layout(Bounds::xy(200.0, 200.0), due);
    let scene = ui.render(due).unwrap();
    assert!(scene_opacities(&scene).is_empty());
}

#[test]
fn exiting_content_inside_overlay_continues_rendering_without_receiving_input() {
    let now = Instant::now();
    let delay = Duration::from_millis(40);
    let env = FrameEnv::default()
        .with_viewport_size([200.0, 200.0])
        .with_frame_time(now);
    let log = Arc::default();

    let mut popup_child = LayeredHostView::new(50)
        .with_bounds(40.0, 40.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.75, false, false))
        .with_log(&log);
    popup_child.retain_on_exit = true;
    popup_child.exit_duration = delay;

    let overlay_host_open = LayeredHostView::new(10)
        .with_hit_policy(HitPolicy::PASSTHROUGH)
        .with_child(popup_child);
    let root_open = LayeredHostView::new(0)
        .with_bounds(200.0, 200.0)
        .with_keyed_overlay(100, overlay_host_open);

    let mut ui = StandaloneUi::new();
    ui.update(&root_open, env);
    let _ = ui.poll(env);
    ui.layout(Bounds::xy(200.0, 200.0), env);
    let _ = ui.input(&mouse_event(10.0, 10.0), env);
    assert!(log.lock().unwrap().iter().any(|(k, _, _)| *k == 50));

    // Close popup_child inside Overlay -> popup_child enters Exiting and animates out.
    let overlay_host_closed = LayeredHostView::new(10).with_hit_policy(HitPolicy::PASSTHROUGH);
    let root_closed = LayeredHostView::new(0)
        .with_bounds(200.0, 200.0)
        .with_keyed_overlay(100, overlay_host_closed);
    ui.update(&root_closed, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + delay));

    let mid = env.with_frame_time(now + delay / 2);
    assert_eq!(ui.poll(mid).next_poll, NextPoll::WaitUntil(now + delay));
    ui.layout(Bounds::xy(200.0, 200.0), mid);
    let scene = ui.render(mid).unwrap();
    assert_eq!(scene_opacities(&scene), vec![0.75]);

    log.lock().unwrap().clear();
    let _ = ui.input(&mouse_event(10.0, 10.0), mid);
    assert!(log.lock().unwrap().is_empty());

    let due = env.with_frame_time(now + delay);
    let summary = ui.poll(due);
    assert_eq!(summary.next_poll, NextPoll::Wait);
    assert!(summary.dirty.contains(Dirty::LAYOUT));
    ui.layout(Bounds::xy(200.0, 200.0), due);
    let scene = ui.render(due).unwrap();
    assert!(scene_opacities(&scene).is_empty());
}

#[test]
fn windowed_ui_supports_three_layers_anchors_and_resize() {
    let event_loop = HeadlessEventLoop::new();
    let mut open = windows::headless_factory(&event_loop);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let log = Arc::default();
    let anchors = Arc::default();

    let mut overlay_content = LayeredHostView::new(20)
        .with_bounds(60.0, 30.0)
        .with_hit_policy(HitPolicy::OPAQUE)
        .with_draw(tagged_draw(0.9, false, false))
        .with_log(&log);
    overlay_content.read_anchor_in_layout = true;
    overlay_content.seen_anchors = Arc::clone(&anchors);

    let anchor = LayeredHostView::new(1)
        .with_bounds(40.0, 20.0)
        .with_offset(15.0, 25.0)
        .with_draw(tagged_draw(0.5, false, false))
        .with_overlay(overlay_content);

    let bg = LayeredHostView::new(30)
        .with_bounds(100.0, 80.0)
        .with_draw(tagged_draw(0.1, false, false));

    let view = Window::new(
        LayeredHostView::new(0)
            .with_background(bg)
            .with_child(anchor),
    )
    .with_config(WindowConfig {
        inner_size: Apply::Init([200, 150].into()),
        ..WindowConfig::default()
    });

    ui.try_update(&view, now, &mut open).unwrap();
    let id = ui.window_ids()[0];
    let _ = ui.poll_window(id, now);
    assert!(ui.layout_window(id, now));
    let scene = ui.render_window(id, now).unwrap().unwrap();
    assert_eq!(scene_opacities(&scene), vec![0.1, 0.5, 0.9]);
    assert_eq!(
        *anchors.lock().unwrap(),
        vec![Some(Position {
            bounds: Bounds::xy(40.0, 20.0),
            affine: translation(15.0, 25.0, 0.0),
        })]
    );

    let _ = ui.input_window(id, &mouse_event(10.0, 10.0), now);
    assert_eq!(
        *log.lock().unwrap(),
        vec![
            (20, "preview", Some([10.0, 10.0])),
            (20, "input", Some([10.0, 10.0])),
        ]
    );

    // Resizing window triggers LayoutRequired until relaid out, then succeeds.
    ui.window(id).unwrap().request_inner_size(320, 240);
    let resize = WindowEvent::Resized {
        inner_size: [320.0, 240.0],
        outer_size: [320.0, 240.0],
    };
    assert!(ui.window_event(id, &resize).is_some());
    assert!(matches!(
        ui.render_window(id, now),
        Err(RenderError::LayoutRequired)
    ));
    assert!(ui.layout_window(id, now));
    let scene = ui.render_window(id, now).unwrap().unwrap();
    assert_eq!(scene_opacities(&scene), vec![0.1, 0.5, 0.9]);
}
