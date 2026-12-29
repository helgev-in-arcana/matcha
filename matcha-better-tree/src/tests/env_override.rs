use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::HeadlessEventLoop;
use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

struct LocalViewportParent(ViewportWidthView);
struct LocalViewportParentWidget;

impl View for LocalViewportParent {
    type W = LocalViewportParentWidget;
    type ChildData = ();

    fn apply(&self, widget: Option<Box<Self::W>>, ctx: TreeContext<'_>) -> (Box<Self::W>, Dirty) {
        let widget = widget.unwrap_or_else(|| Box::new(LocalViewportParentWidget));
        ctx.children(|ctx| {
            ctx.child(&self.0);
        });
        (widget, Dirty::empty())
    }
}

impl Widget for LocalViewportParentWidget {
    type V = LocalViewportParent;

    fn measure(&self, _: Constraints, _: MeasureChildren<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&mut self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) -> LayoutEffect {
        let base_width = ctx.viewport_size()[0];
        children.for_each(|_, mut child| {
            // The same native viewport, constraints and assigned bounds throughout this pass.
            let mut check_widths = |ctx: &mut Context, widths: [f32; 3]| {
                for width in widths {
                    let mut child_ctx = ctx.reborrow().with_viewport_size([width, 80.0]);
                    let measured = child
                        .measure(Constraints::default(), &mut child_ctx)
                        .preferred;
                    assert_eq!(measured.x, width);
                    child.layout(position(Matrix4::identity()), &mut child_ctx);
                }
            };
            check_widths(ctx, [base_width, base_width, base_width * 2.0]);
            check_widths(ctx, [base_width * 3.0, base_width * 3.0, base_width * 4.0]);
        });
        LayoutEffect::Unchanged
    }
}

impl WidgetInput for LocalViewportParentWidget {}

impl WidgetRender for LocalViewportParentWidget {}

#[test]
fn local_viewport_keys_child_geometry_inside_a_resized_window() {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let view = Window::new(LocalViewportParent(ViewportWidthView(observed.clone()))).with_config(
        WindowConfig {
            inner_size: Some(Apply::Init([100, 80].into())),
            ..WindowConfig::default()
        },
    );
    let event_loop = HeadlessEventLoop::new();
    let mut open = windows::headless_factory(&event_loop);
    let mut ui = WindowedUi::new();
    let now = Instant::now();
    ui.try_update(&view, now, &mut open).unwrap();
    let id = ui.window_ids()[0];
    let _ = ui.poll_window(id, now).unwrap();
    assert!(ui.layout_window(id, now));
    let next_time = now + std::time::Duration::from_secs(1);
    assert!(ui.layout_window(id, next_time));
    ui.window(id).unwrap().request_inner_size(300, 80);
    let event = WindowEvent::Resized {
        inner_size: [300.0, 80.0],
        outer_size: [300.0, 80.0],
    };
    assert!(ui.window_event(id, &event).is_some());
    assert!(ui.layout_window(id, next_time));
    ui.render_window(id, next_time).unwrap();
    let observed = observed.lock().unwrap();
    for phase in ["measure", "layout"] {
        let samples: Vec<_> = observed
            .scopes
            .iter()
            .filter_map(|(stage, viewport)| (*stage == phase).then_some(viewport[0]))
            .collect();
        assert_eq!(
            samples,
            [100.0, 200.0, 300.0, 400.0, 300.0, 600.0, 900.0, 1200.0],
            "{phase}"
        );
    }
}
