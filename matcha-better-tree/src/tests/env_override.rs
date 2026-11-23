use matcha_window::event::window_event::WindowEvent;
use matcha_window::headless_interface::HeadlessEventLoop;
use web_time::Instant;

use super::*;
use crate::app::window_ui::WindowedUi;
use crate::window::Window;
use crate::window::config::{Apply, WindowConfig};

struct LocalViewportProbe(Arc<Mutex<Observations>>);
struct LocalViewportProbeWidget(Arc<Mutex<Observations>>);

impl View for LocalViewportProbe {
    type ChildData = ();

    fn build<'a>(&'a self, _: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        LocalViewportProbeWidget(Arc::clone(&self.0))
    }
}

impl Widget for LocalViewportProbeWidget {
    type V = LocalViewportProbe;

    fn update<'a>(&mut self, view: &'a Self::V, _: &mut DeclContext<'a, '_>) -> UpdateResult {
        self.0 = Arc::clone(&view.0);
        UpdateResult::empty()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn measure(&self, _: Constraints, _: Children<'_>, ctx: &mut Context) -> Measured {
        record_scope(&self.0, "measure", ctx);
        self.0.lock().unwrap().measure_calls += 1;
        Measured::exact(Bounds {
            x: ctx.viewport_size()[0],
            ..bounds()
        })
    }

    fn layout(&self, bounds: Bounds, _: Children<'_>, ctx: &mut Context) {
        record_scope(&self.0, "layout", ctx);
        let mut observations = self.0.lock().unwrap();
        observations.layout_calls += 1;
        observations.layout_bounds.push(bounds);
    }

    fn render(&self, _: Bounds, ctx: &mut Context) -> Draw {
        record_scope(&self.0, "render", ctx);
        self.0.lock().unwrap().render_calls += 1;
        Draw::default()
    }
}

struct LocalViewportParent(LocalViewportProbe);
struct LocalViewportParentWidget;

impl View for LocalViewportParent {
    type ChildData = ();

    fn build<'a>(&'a self, ctx: &mut DeclContext<'a, '_>) -> impl Widget<V = Self> {
        ctx.child(&self.0);
        LocalViewportParentWidget
    }
}

impl Widget for LocalViewportParentWidget {
    type V = LocalViewportParent;

    fn update<'a>(&mut self, view: &'a Self::V, ctx: &mut DeclContext<'a, '_>) -> UpdateResult {
        ctx.child(&view.0);
        UpdateResult::empty()
    }

    fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
        InputResult::default()
    }

    fn measure(&self, _: Constraints, _: Children<'_>, _: &mut Context) -> Measured {
        Measured::default()
    }

    fn layout(&self, _: Bounds, mut children: Children<'_>, ctx: &mut Context) {
        let base_width = ctx.viewport_size()[0];
        children.for_each(|_, mut child| {
            // The same native viewport, constraints and assigned bounds throughout this pass.
            let mut check_widths = |ctx: &mut Context, widths: [f32; 3]| {
                for width in widths {
                    let mut child_ctx = ctx.reborrow().with_viewport_size([width, 80.0]);
                    let measured = child.measure_size(Constraints::default(), &mut child_ctx);
                    assert_eq!(measured.x, width);
                    child.layout(position(Matrix4::identity()), &mut child_ctx);
                }
            };
            check_widths(ctx, [base_width, base_width, base_width * 2.0]);
            check_widths(ctx, [base_width * 3.0, base_width * 3.0, base_width * 4.0]);
        });
    }

    fn render(&self, _: Bounds, _: &mut Context) -> Draw {
        Draw::default()
    }
}

#[test]
fn local_viewport_keys_child_geometry_inside_a_resized_window() {
    let observed = Arc::new(Mutex::new(Observations::default()));
    let view =
        Window::new(LocalViewportParent(LocalViewportProbe(observed.clone()))).with_config(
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
