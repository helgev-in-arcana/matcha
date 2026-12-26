use std::time::Duration;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::widget::{NextPoll, PollEffect, WidgetPhase};
use crate::window::Window;
use web_time::Instant;

const DELAY: Duration = Duration::from_millis(30);

// A row uses its child's slot for placement. The slot deliberately isn't Clone.
#[derive(PartialEq)]
struct Slot(u16);

#[derive(Default)]
struct Trace {
    builds: usize,
    drops: usize,
    polls: Vec<WidgetPhase>,
    layouts: Vec<Vec<u16>>,
    measures: usize,
    renders: usize,
    inputs: usize,
}

struct Item {
    key: u64,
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

    fn starts_inactive(&self) -> bool {
        self.enter_at.is_some()
    }

    fn apply(
        &self,
        widget: Option<Box<Self::W>>,
        ctx: TreeContext<'_, Slot>,
    ) -> (Box<Self::W>, Dirty) {
        let widget = if let Some(mut widget) = widget {
            // A declaration revives an exiting item even if no Active poll runs before its next exit.
            widget.exit_at = None;
            widget
        } else {
            self.trace.lock().unwrap().builds += 1;
            Box::new(ItemWidget {
                trace: self.trace.clone(),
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

    fn poll(&mut self, phase: WidgetPhase, mut pass: TreeContext<'_, Slot>) -> PollEffect {
        let ctx = &mut pass.context();
        self.trace.lock().unwrap().polls.push(phase);
        let wake = match phase {
            WidgetPhase::PendingEnter => {
                let deadline = self.enter_at.unwrap();
                if deadline <= ctx.frame_time() {
                    return PollEffect::Enter {
                        dirty: Dirty::empty(),
                        next_poll: NextPoll::Wait,
                    };
                }
                NextPoll::WaitUntil(deadline)
            }
            WidgetPhase::Active => self.wake,
            WidgetPhase::Exiting if self.retain => {
                let now = ctx.frame_time();
                let deadline = *self.exit_at.get_or_insert(now + DELAY);
                if deadline <= now {
                    return PollEffect::FinishExit;
                }
                NextPoll::WaitUntil(deadline)
            }
            phase => return phase.default_effect(),
        };
        PollEffect::Keep {
            next_poll: wake,
            dirty: Dirty::empty(),
        }
    }

    fn measure(&self, _: Constraints, _: MeasureChildren<'_, Slot>, _: &mut Context) -> Measured {
        self.trace.lock().unwrap().measures += 1;
        Measured::exact(bounds())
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
            child.measure(Constraints::default(), ctx);
            child.layout(position(translation(f32::from(slot.0), 0., 0.)), ctx);
        });
        assert_eq!(slots.len(), len);
        self.trace.lock().unwrap().layouts.push(slots);
        LayoutEffect::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        self.trace.lock().unwrap().renders += 1;
        Draw::default()
    }

    fn hit_policy(&self) -> HitPolicy {
        HitPolicy::OPAQUE
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputEffect {
        self.trace.lock().unwrap().inputs += 1;
        InputEffect::default()
    }
}

#[test]
fn pending_subtree_enters_before_parent_poll_and_only_then_participates() {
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
    assert_eq!(
        root.trace.lock().unwrap().polls.last(),
        Some(&WidgetPhase::Active)
    );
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
    assert_eq!(
        root.trace.lock().unwrap().polls.last(),
        Some(&WidgetPhase::Active)
    );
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
    assert_eq!(
        root.trace.lock().unwrap().polls.last(),
        Some(&WidgetPhase::Active)
    );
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
    assert_eq!(
        root.trace.lock().unwrap().polls.last(),
        Some(&WidgetPhase::Active)
    );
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
    assert_eq!(*item.polls.last().unwrap(), WidgetPhase::Active);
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
    let (_, item) = root.children.pop().unwrap();
    ui.update(&root, env);
    root.children.push((20, item));
    ui.update(&root, env);
    let _ = ui.poll(env);
    let trace = trace.lock().unwrap();
    assert_eq!((trace.builds, trace.drops), (1, 0));
    assert_eq!(trace.polls, [WidgetPhase::Active]);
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
    assert_eq!(
        root.trace.lock().unwrap().polls.last(),
        Some(&WidgetPhase::Active)
    );
    let item = item.lock().unwrap();
    assert_eq!(item.drops, 1);
    assert_eq!(item.polls, [WidgetPhase::PendingEnter]);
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
    assert_eq!(trace.polls, [WidgetPhase::Exiting]);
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
        assert_eq!(trace.polls.last(), Some(&WidgetPhase::Active));
        assert_eq!(trace.layouts.last(), Some(&vec![20, 30, 10]));
    }

    // Changing just the surviving sibling's properties requires layout, not a membership notice.
    root.children[0].0 = 31;
    ui.update(&root, env);
    let _ = ui.poll(env);
    ui.layout(bounds(), env);
    let trace = root.trace.lock().unwrap();
    assert_eq!(trace.polls.last(), Some(&WidgetPhase::Active));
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
    assert_eq!(
        ui.tree().node_ref(child).unwrap().phase(),
        WidgetPhase::PendingEnter
    );

    let mut host = Item::new(0);
    host.children.push((0, Item::new(1)));
    ui.try_update(&host, now, &mut open).unwrap();
    let new_root = ui.tree().root().unwrap();
    assert!(ui.window_ids().is_empty());
    assert_ne!(new_root, root);
    assert!(ui.tree().node_ref(root).is_none());
    assert_eq!(child_at(ui.tree(), new_root, 0), child);
    assert_eq!(ui.tree().node_ref(child).unwrap().parent(), Some(new_root));
    assert_eq!(
        ui.tree().node_ref(child).unwrap().phase(),
        WidgetPhase::Active
    );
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
    root.children.drain(..2);
    ui.update(&root, env);
    assert_eq!(ui.poll(env).next_poll, NextPoll::WaitUntil(now + DELAY));

    let due = env.with_frame_time(now + DELAY);
    assert_eq!(ui.poll(due).next_poll, NextPoll::Wait);
    for trace in &traces[..2] {
        let trace = trace.lock().unwrap();
        assert_eq!((trace.drops, trace.polls.len()), (1, 2));
    }
    assert_eq!(traces[2].lock().unwrap().polls.len(), 2);
    ui.layout(bounds(), due);
    assert_eq!(root.trace.lock().unwrap().layouts.last(), Some(&vec![3]));
}
