use super::*;
use crate::app::window_ui::WindowedUi;
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};
use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::HeadlessEventLoop;
use web_time::Instant;

const FIRST: Constraints = Constraints {
    x: [0.0, 1.0],
    y: [0.0, 0.0],
    z: [0.0, 0.0],
};

fn placed_width(ui: &WindowedUi, id: NodeId) -> f32 {
    ui.tree()
        .node_ref(id)
        .unwrap()
        .placement()
        .unwrap()
        .bounds()
        .x
}

#[derive(Clone)]
enum TwoPass {
    Parent(Box<Self>),
    Leaf(Arc<Mutex<Vec<Constraints>>>),
}

impl View for TwoPass {
    type W = Self;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let (widget, dirty) = if let Some(mut widget) = widget {
            (*widget).clone_from(self);
            (widget, Dirty::LAYOUT)
        } else {
            (Box::new(self.clone()), Dirty::empty())
        };
        ctx.children(|ctx| {
            if let Self::Parent(child) = self {
                ctx.child(child.as_ref());
            }
        });
        (widget, dirty)
    }
}

impl Widget for TwoPass {
    type V = Self;

    fn measure(
        &self,
        constraints: Constraints,
        _: MeasureChildren<'_>,
        ctx: &mut Context,
    ) -> Measured {
        let Self::Leaf(calls) = self else {
            return Measured::default();
        };
        calls.lock().unwrap().push(constraints);
        if constraints == FIRST {
            Measured::exact(Bounds {
                x: ctx.viewport_size()[0],
                ..Bounds::default()
            })
        } else {
            Measured::default()
        }
    }

    fn layout(&mut self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        children.for_each(|_, mut child| {
            let first = child.measure(FIRST, ctx).preferred;
            child.measure(Constraints::default(), ctx);
            child.layout(
                Position {
                    bounds: first,
                    ..Position::default()
                },
                ctx,
            );
        });
        LayoutEffect::Unchanged
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

#[test]
fn resize_refreshes_layout_using_an_earlier_measurement_including_a_cache_hit() {
    for preheat_first in [false, true] {
        let calls = Arc::new(Mutex::new(Vec::new()));
        let window = Window::new(ContainerView {
            child: TwoPass::Parent(Box::new(TwoPass::Leaf(Arc::clone(&calls)))),
            // Keep the two-pass parent's own Bounds unchanged across the resize.
            child_position: position(Matrix4::identity()),
        })
        .with_config(WindowConfig {
            inner_size: Some(Apply::Init([100, 80].into())),
            ..WindowConfig::default()
        });
        let mut ui = WindowedUi::new();
        let event_loop = HeadlessEventLoop::new();
        let mut open = super::windows::headless_factory(&event_loop);
        let now = Instant::now();
        ui.try_update(&window, now, &mut open).unwrap();
        let root = ui.tree().root().unwrap();
        let id = super::windows::native_id(&ui, root);
        let content = child_at(ui.tree(), root, 0);
        let parent = child_at(ui.tree(), content, 0);
        let leaf = child_at(ui.tree(), parent, 0);
        let _ = ui.poll_window(id, now);
        if preheat_first {
            ui.measure_window_node(id, leaf, FIRST, now);
        }
        ui.layout_window(id, now);
        assert_eq!(*calls.lock().unwrap(), [FIRST, Constraints::default()]);
        assert_eq!(placed_width(&ui, leaf), 100.0);
        assert_eq!(
            ui.tree().node_ref(leaf).unwrap().caches().measure_deps(),
            Some(EnvMask::empty())
        );

        ui.window(id).unwrap().request_inner_size(160, 80);
        let resize = WindowEvent::Resized {
            inner_size: [160.0, 80.0],
            outer_size: [160.0, 80.0],
        };
        ui.window_event(id, &resize);
        let update = ui.poll_window(id, now).unwrap().dirty;
        assert!(update.contains(Dirty::LAYOUT));
        ui.layout_window(id, now);
        assert_eq!(placed_width(&ui, leaf), 160.0);
        assert_eq!(
            *calls.lock().unwrap(),
            [FIRST, Constraints::default(), FIRST, Constraints::default()]
        );
    }
}
