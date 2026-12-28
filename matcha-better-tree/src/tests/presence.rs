use std::time::Duration;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::widget::{NextPoll, PollEffect, WidgetState};
use crate::window::Window;
use web_time::Instant;

const INACTIVE: WidgetState = WidgetState {
    declared: true,
    active: false,
};
const ACTIVE: WidgetState = WidgetState {
    declared: true,
    active: true,
};
const EXITING: WidgetState = WidgetState {
    declared: false,
    active: true,
};

const DELAY: Duration = Duration::from_millis(30);

// A row uses its child's slot for placement. The slot deliberately isn't Clone.
#[derive(PartialEq)]
struct Slot(u16);

#[derive(Default)]
struct Trace {
    builds: usize,
    drops: usize,
    polls: Vec<WidgetState>,
    layouts: Vec<Vec<u16>>,
    measure_states: Vec<WidgetState>,
    layout_states: Vec<WidgetState>,
    measures: usize,
    renders: usize,
    inputs: usize,
}

struct Item {
    key: u64,
    size: Measured,
    enter_at: Option<Instant>,
    retain: bool,
    wake: NextPoll,
    trace: Arc<Mutex<Trace>>,
    children: Vec<(u16, Item)>,
}

impl Item {
    fn new(key: u64) -> Self {
        Self {
            key,
            size: Measured::exact(bounds()),
            enter_at: None,
            retain: false,
            wake: NextPoll::Wait,
            trace: Arc::default(),
            children: vec![],
        }
    }
}

struct ItemWidget {
    trace: Arc<Mutex<Trace>>,
    size: Measured,
    enter_at: Option<Instant>,
    exit_at: Option<Instant>,
    retain: bool,
    wake: NextPoll,
}

impl View for Item {
    type W = ItemWidget;
    type ChildData = Slot;

    fn key(&self) -> Option<u64> {
        Some(self.key)
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Slot>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            // A declaration revives an exiting item even if no Active poll runs before its next exit.
            widget.exit_at = None;
            widget.enter_at = self.enter_at;
            widget
        } else {
            self.trace.lock().unwrap().builds += 1;
            Box::new(ItemWidget {
                trace: self.trace.clone(),
                size: self.size,
                enter_at: self.enter_at,
                exit_at: None,
                retain: self.retain,
                wake: self.wake,
            })
        };
        ctx.children(|ctx| {
            for (offset, child) in &self.children {
                ctx.child_with(child, Slot(*offset));
            }
        });
        (widget, Dirty::empty())
    }
}

impl Drop for ItemWidget {
    fn drop(&mut self) {
        self.trace.lock().unwrap().drops += 1;
    }
}

impl Widget for ItemWidget {
    type V = Item;

    fn poll(&mut self, state: WidgetState, mut pass: TreeContext<'_, Slot>) -> PollEffect {
        let ctx = &mut pass.context();
        self.trace.lock().unwrap().polls.push(state);
        let now = ctx.frame_time();
        if !state.declared && self.retain {
            let deadline = *self.exit_at.get_or_insert(now + DELAY);
            if now < deadline {
                return PollEffect {
                    active: true,
                    next_poll: NextPoll::WaitUntil(deadline),
                    dirty: Dirty::empty(),
                };
            }
        }
        if let Some(deadline) = self.enter_at
            && now < deadline
        {
            return state
                .effect(Dirty::empty(), NextPoll::WaitUntil(deadline))
                .active_if(false);
        }
        state.effect(Dirty::empty(), self.wake)
    }

    fn measure(
        &self,
        _: Constraints,
        mut children: MeasureChildren<'_, Slot>,
        _: &mut Context,
    ) -> Measured {
        let mut trace = self.trace.lock().unwrap();
        trace.measures += 1;
        children.for_each(|_, child| trace.measure_states.push(child.state()));
        self.size
    }

    fn layout(
        &mut self,
        _: Bounds,
        mut children: Children<'_, Slot>,
        ctx: &mut Context,
    ) -> LayoutEffect {
        let len = children.len();
        assert_eq!(children.is_empty(), len == 0);
        let mut slots = Vec::new();
        children.for_each(|slot, mut child| {
            slots.push(slot.0);
            self.trace.lock().unwrap().layout_states.push(child.state());
            child.measure(Constraints::default(), ctx);
            child.layout(position(translation(f32::from(slot.0), 0., 0.)), ctx);
        });
        assert_eq!(slots.len(), len);
        self.trace.lock().unwrap().layouts.push(slots);
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for ItemWidget {
    fn input_policy(&self) -> InputPolicy {
        InputPolicy {
            hit: HitPolicy::OPAQUE,
            ..Default::default()
        }
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        self.trace.lock().unwrap().inputs += 1;
        InputEffect::default()
    }
}

impl WidgetRender for ItemWidget {
    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.trace.lock().unwrap().renders += 1;
        Draw::default()
    }
}

#[test]
fn parent_observes_exit_and_revival_even_when_child_id_order_and_slot_do_not_change() {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut child = Item::new(1);
    child.retain = true;
    root.children.push((10, child));

    let mut frame = |view: &Item| {
        ui.update(view, env);
        let _ = ui.poll(env);
        let id = ui.tree.root().unwrap();
        measure_test(&mut ui, id, Constraints::default(), env);
        ui.layout(bounds(), env);
    };
    frame(&root);
    let link = root.children.pop().unwrap();
    frame(&root);
    frame(&root); // Repeating the same omission should hit both caches.
    root.children.push(link);
    frame(&root);
    let trace = root.trace.lock().unwrap();
    assert_eq!(trace.measure_states, [ACTIVE, EXITING, ACTIVE]);
    assert_eq!(trace.layout_states, [ACTIVE, EXITING, ACTIVE]);
}

#[test]
fn default_wrapper_overlays_all_participating_children_during_replacement_and_revival() {
    use crate::provide::Provide;

    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let mut a = Item::new(1);
    a.retain = true;
    a.size = Measured::new(
        Bounds::new(10., 2., 1.),
        Bounds::new(20., 4., 3.),
        Bounds::new(30., 6., 9.),
    );
    let mut b = Item::new(2);
    b.retain = true;
    b.size = Measured::new(
        Bounds::new(1., 8., 2.),
        Bounds::new(12., 16., 2.),
        Bounds::new(40., 24., 5.),
    );
    let combined = Measured::new(
        Bounds::new(10., 8., 2.),
        Bounds::new(20., 16., 3.),
        Bounds::new(40., 24., 9.),
    );
    let mut c = Item::new(3);
    c.size = Measured::exact(Bounds::new(2., 30., 1.));
    let all = Measured::new(
        Bounds::new(10., 30., 2.),
        Bounds::new(20., 30., 3.),
        Bounds::new(40., 30., 9.),
    );
    let size_a = a.size;
    let size_b = b.size;
    let a = Provide::new((), a);
    let b = Provide::new((), b);
    let c = Provide::new((), c);
    let mut frame = |view: &Provide<(), Item>, env: FrameEnv, expected: Measured, count| {
        ui.update(view, env);
        let _ = ui.poll(env);
        let id = ui.tree.root().unwrap();
        assert_eq!(
            measure_full_test(&mut ui, id, Constraints::unbounded(), env),
            expected
        );
        ui.layout(bounds(), env);
        let branch = ui.tree.node_ref(id).unwrap().body().branch();
        assert_eq!(branch.child_count(), count);
        for child in branch.child_ids() {
            let placed = ui.tree.node_ref(child).unwrap().placement().unwrap();
            assert_eq!(placed.bounds(), bounds());
            assert_eq!(placed.affine(), Matrix4::identity());
        }
    };
    frame(&a, env, size_a, 1);
    frame(&b, env, combined, 2); // B, A exiting
    frame(&c, env, all, 3); // C, B exiting, A exiting
    frame(&a, env, combined, 2); // B exiting, A revived
    let due = env.with_frame_time(env.frame_time + DELAY);
    frame(&a, due, size_a, 1);
    frame(&b, due, combined, 2);
    let later = env.with_frame_time(due.frame_time + DELAY);
    frame(&b, later, size_b, 1);
    frame(&a, later, combined, 2); // A, B exiting

    let mut pending = Item::new(4);
    pending.enter_at = Some(later.frame_time + DELAY * 3);
    let pending = Provide::new((), pending);
    ui.update(&pending, later);
    let after_exit = later.with_frame_time(later.frame_time + DELAY);
    let _ = ui.poll(later);
    let _ = ui.poll(after_exit);
    let id = ui.tree.root().unwrap();
    assert_eq!(
        measure_full_test(&mut ui, id, Constraints::unbounded(), after_exit),
        Measured::default()
    );
}

#[test]
fn pending_subtree_polls_but_only_participates_after_entry() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut child = Item::new(1);
    child.enter_at = Some(now + DELAY);
    let grandchild = Item::new(2);
    let leaf = grandchild.trace.clone();
    child.children.push((0, grandchild));
    root.children.push((20, child));
    ui.update(&root, env);
    for elapsed in [Duration::ZERO, DELAY / 2] {
        let early = env.with_frame_time(now + elapsed);
        assert_eq!(ui.poll(early).next_poll, NextPoll::WaitUntil(now + DELAY));
        ui.layout(bounds(), early);
        ui.render(early).unwrap();
        let _ = ui.input(&mouse_event(25., 5.), early);
    }
    let leaf_trace = leaf.lock().unwrap();
    assert_eq!(
        leaf_trace.polls.len(),
        2,
        "active descendant still polls below pending ancestor"
    );
    assert_eq!(
        (leaf_trace.measures, leaf_trace.renders, leaf_trace.inputs),
        (0, 0, 0)
    );
    drop(leaf_trace);
    assert_eq!(root.trace.lock().unwrap().layouts, [vec![]]);

    let due = env.with_frame_time(now + DELAY);
    let result = ui.poll(due);
    assert!(result.dirty.contains(Dirty::LAYOUT));
    assert_eq!(result.next_poll, NextPoll::Wait);
    assert_eq!(root.trace.lock().unwrap().polls.last(), Some(&ACTIVE));
    ui.layout(bounds(), due);
    ui.render(due).unwrap();
    let _ = ui.input(&mouse_event(25., 5.), due);
    let leaf_trace = leaf.lock().unwrap();
    assert_eq!(
        (leaf_trace.measures, leaf_trace.renders, leaf_trace.inputs),
        (1, 1, 1)
    );
    drop(leaf_trace);
    assert_eq!(root.trace.lock().unwrap().layouts, [vec![], vec![20]]);
    assert_eq!(ui.poll(due), PollSummary::default());
    assert_eq!(root.trace.lock().unwrap().polls.last(), Some(&ACTIVE));
}

#[test]
fn omission_before_first_poll_drops_even_a_keyed_child_immediately() {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut child = Item::new(1);
    child.retain = true;
    let trace = child.trace.clone();
    root.children.push((0, child));
    ui.update(&root, env);
    let child = root.children.pop().unwrap();
    ui.update(&root, env);
    assert_eq!(trace.lock().unwrap().drops, 1);
    root.children.push(child);
    ui.update(&root, env);
    let _ = ui.poll(env);
    let trace = trace.lock().unwrap();
    assert_eq!(trace.builds, 2);
    assert_eq!(trace.polls, [INACTIVE]);
}

#[test]
fn hiding_and_reshowing_reflows_the_parent_and_keeps_descendants_polling() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut child = Item::new(1);
    let mut grandchild = Item::new(2);
    grandchild.wake = NextPoll::WaitUntil(now + DELAY / 2);
    let leaf = grandchild.trace.clone();
    let trace = child.trace.clone();
    child.children.push((0, grandchild));
    root.children.push((20, child));
    let mut frame = |root: &Item, env| {
        ui.update(root, env);
        let work = ui.poll(env);
        ui.layout(bounds(), env);
        ui.render(env).unwrap();
        let _ = ui.input(&mouse_event(25., 5.), env);
        work
    };
    assert!(frame(&root, env).dirty.contains(Dirty::LAYOUT));
    root.children[0].1.enter_at = Some(now + DELAY);
    let hidden = frame(&root, env);
    assert!(hidden.dirty.contains(Dirty::LAYOUT));
    assert_eq!(hidden.next_poll, NextPoll::WaitUntil(now + DELAY / 2));
    assert!(frame(&root, env).dirty.is_empty());
    assert_eq!(leaf.lock().unwrap().inputs, 1);
    assert!(
        frame(&root, env.with_frame_time(now + DELAY))
            .dirty
            .contains(Dirty::LAYOUT)
    );
    assert_eq!(
        root.trace.lock().unwrap().layouts,
        [vec![20], vec![], vec![20]]
    );
    assert_eq!(
        trace.lock().unwrap().polls,
        [INACTIVE, ACTIVE, INACTIVE, INACTIVE]
    );
    let leaf = leaf.lock().unwrap();
    assert_eq!(leaf.polls, [INACTIVE, ACTIVE, ACTIVE, ACTIVE]);
    assert_eq!((leaf.builds, leaf.drops, leaf.inputs), (1, 0, 2));
}

#[test]
fn retirement_keeps_slot_and_order_blocks_subtree_input_and_discards_subtree_wake() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut root = Item::new(0);
    let mut b = Item::new(2);
    b.retain = true;
    let departing = b.trace.clone();
    let mut grandchild = Item::new(4);
    grandchild.wake = NextPoll::WaitUntil(now + DELAY * 3);
    let leaf = grandchild.trace.clone();
    b.children.push((0, grandchild));
    root.children
        .extend([(0, Item::new(1)), (20, b), (40, Item::new(3))]);
    let mut ui = StandaloneUi::new();
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let _ = ui.input(&mouse_event(25., 5.), env);
    assert_eq!(leaf.lock().unwrap().inputs, 1);

    root.children.remove(1);
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));
    let early = env.with_frame_time(now + DELAY / 2);
    ui.update(&root, early);
    assert_eq!(ui.poll(early).next_poll, NextPoll::WaitUntil(now + DELAY));
    assert_eq!(root.trace.lock().unwrap().polls.last(), Some(&ACTIVE));
    let resized = Bounds { x: 80., ..bounds() };
    ui.layout(resized, early);
    ui.render(early).unwrap();
    let _ = ui.input(&mouse_event(25., 5.), early);
    assert_eq!(
        root.trace.lock().unwrap().layouts.last(),
        Some(&vec![0, 20, 40])
    );
    assert_eq!(leaf.lock().unwrap().renders, 1);
    assert_eq!(leaf.lock().unwrap().inputs, 1);

    let due = env.with_frame_time(now + DELAY);
    let result = ui.poll(due);
    assert_eq!(
        result.next_poll,
        NextPoll::Wait,
        "the removed grandchild's deadline must not survive"
    );
    assert!(result.dirty.contains(Dirty::LAYOUT));
    assert_eq!(departing.lock().unwrap().drops, 1);
    assert_eq!(leaf.lock().unwrap().drops, 1);
    assert_eq!(root.trace.lock().unwrap().polls.last(), Some(&ACTIVE));
    ui.layout(resized, due);
    assert_eq!(
        root.trace.lock().unwrap().layouts.last(),
        Some(&vec![0, 40])
    );
}

#[test]
fn redeclaring_same_key_revives_original_widget_and_cancels_its_old_deadline() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut child = Item::new(1);
    child.retain = true;
    let item = child.trace.clone();
    root.children.push((1, child));
    ui.update(&root, env);
    let _ = ui.poll(env);
    let (_, child) = root.children.pop().unwrap();
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));
    root.children.push((20, child));
    ui.update(&root, env);
    let past_exit = env.with_frame_time(now + DELAY * 2);
    assert_eq!(ui.poll(past_exit).next_poll, NextPoll::Wait);
    ui.layout(bounds(), past_exit);
    let _ = ui.input(&mouse_event(25., 5.), past_exit);
    let item = item.lock().unwrap();
    assert_eq!((item.builds, item.drops, item.inputs), (1, 0, 1));
    assert_eq!(*item.polls.last().unwrap(), ACTIVE);
    assert_eq!(root.trace.lock().unwrap().layouts.last(), Some(&vec![20]));
}

#[test]
fn redeclaration_before_first_exit_poll_keeps_the_keyed_instance() {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let item = Item::new(1);
    let trace = item.trace.clone();
    root.children.push((10, item));
    ui.update(&root, env);
    let _ = ui.poll(env);
    let (_, item) = root.children.pop().unwrap();
    ui.update(&root, env);
    root.children.push((20, item));
    ui.update(&root, env);
    let _ = ui.poll(env);
    let trace = trace.lock().unwrap();
    assert_eq!((trace.builds, trace.drops), (1, 0));
    assert_eq!(trace.polls, [INACTIVE, ACTIVE]);
}

#[test]
fn revival_then_second_omission_before_poll_restarts_the_exit_deadline() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut item = Item::new(1);
    item.retain = true;
    let trace = item.trace.clone();
    root.children.push((10, item));
    ui.update(&root, env);
    let _ = ui.poll(env);
    let (_, item) = root.children.pop().unwrap();
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));

    root.children.push((10, item));
    ui.update(&root, env);
    root.children.clear();
    ui.update(&root, env);
    let second = env.with_frame_time(now + DELAY);
    assert_eq!(
        ui.poll(second).next_poll,
        NextPoll::WaitUntil(now + DELAY * 2)
    );
    assert_eq!(trace.lock().unwrap().drops, 0);

    let due = env.with_frame_time(now + DELAY * 2);
    assert_eq!(ui.poll(due).next_poll, NextPoll::Wait);
    assert_eq!(trace.lock().unwrap().drops, 1);
}

#[test]
fn cancelling_pending_child_neither_requests_exit_nor_changes_active_children() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut child = Item::new(1);
    child.enter_at = Some(now + DELAY);
    child.retain = true;
    let item = child.trace.clone();
    root.children.push((0, child));
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));
    root.children.clear();
    ui.update(&root, env);
    assert_eq!(ui.poll(env), PollSummary::default());
    assert_eq!(root.trace.lock().unwrap().polls.last(), Some(&ACTIVE));
    let item = item.lock().unwrap();
    assert_eq!(item.drops, 1);
    assert_eq!(item.polls, [INACTIVE]);
}

#[test]
fn finishing_parent_discards_its_retained_descendants_and_their_wake() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut parent = Item::new(1);
    let mut child = Item::new(2);
    child.retain = true;
    let trace = child.trace.clone();
    parent.children.push((0, child));
    root.children.push((0, parent));
    ui.update(&root, env);
    let _ = ui.poll(env);

    root.children[0].1.children.clear();
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));
    root.children.clear();
    ui.update(&root, env);
    assert_eq!(trace.lock().unwrap().drops, 0);
    assert_eq!(ui.poll(env).next_poll, NextPoll::Wait);
    let trace = trace.lock().unwrap();
    assert_eq!(trace.drops, 1);
    // Once the parent finishes its exit, descendants are dropped without a final poll.
    assert_eq!(trace.polls, [INACTIVE, EXITING]);
}

#[test]
fn reordering_siblings_keeps_the_retiring_link_before_its_old_successor() {
    let env = FrameEnv::default();
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    let mut middle = Item::new(2);
    middle.retain = true;
    root.children = vec![(10, Item::new(1)), (20, middle), (30, Item::new(3))];
    ui.update(&root, env);
    let _ = ui.poll(env);

    root.children.remove(1);
    root.children.swap(0, 1);
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    {
        let trace = root.trace.lock().unwrap();
        assert_eq!(trace.polls.last(), Some(&ACTIVE));
        assert_eq!(trace.layouts.last(), Some(&vec![20, 30, 10]));
    }

    // Changing just the surviving sibling's properties requires layout, not a membership notice.
    root.children[0].0 = 31;
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let trace = root.trace.lock().unwrap();
    assert_eq!(trace.polls.last(), Some(&ACTIVE));
    assert_eq!(trace.layouts.last(), Some(&vec![20, 31, 10]));
}

#[test]
fn replacing_window_with_declaration_host_does_not_leave_reused_content_waiting_for_poll() {
    let event_loop = matcha_window::headless_interface::HeadlessEventLoop::new();
    let mut open = super::windows::headless_factory(&event_loop);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    let mut item = Item::new(1);
    item.enter_at = Some(now + DELAY);
    ui.try_update(&Window::new(item), now, &mut open).unwrap();
    let root = ui.tree().root().unwrap();
    let child = child_at(ui.tree(), root, 0);
    assert_eq!(ui.tree().node_ref(child).unwrap().state(), INACTIVE);

    let mut host = Item::new(0);
    host.children.push((0, Item::new(1)));
    ui.try_update(&host, now, &mut open).unwrap();
    let new_root = ui.tree().root().unwrap();
    assert!(ui.window_ids().is_empty());
    assert_ne!(new_root, root);
    assert!(ui.tree().node_ref(root).is_none());
    assert_eq!(child_at(ui.tree(), new_root, 0), child);
    assert_eq!(ui.tree().node_ref(child).unwrap().parent(), Some(new_root));
    assert_eq!(ui.tree().node_ref(child).unwrap().state(), ACTIVE);
}

#[test]
fn finishing_adjacent_exits_does_not_skip_the_next_sibling() {
    let now = Instant::now();
    let env = FrameEnv::default().with_frame_time(now);
    let mut ui = StandaloneUi::new();
    let mut root = Item::new(0);
    for key in 1..=3 {
        let mut child = Item::new(key);
        child.retain = true;
        root.children.push((key as u16, child));
    }
    let traces: Vec<_> = root.children.iter().map(|(_, i)| i.trace.clone()).collect();
    ui.update(&root, env);
    let _ = ui.poll(env);
    root.children.drain(..2);
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));

    let due = env.with_frame_time(now + DELAY);
    assert_eq!(ui.poll(due).next_poll, NextPoll::Wait);
    for trace in &traces[..2] {
        let trace = trace.lock().unwrap();
        assert_eq!((trace.drops, trace.polls.len()), (1, 3));
    }
    assert_eq!(traces[2].lock().unwrap().polls.len(), 3);
    ui.layout(bounds(), due);
    assert_eq!(root.trace.lock().unwrap().layouts.last(), Some(&vec![3]));
}
