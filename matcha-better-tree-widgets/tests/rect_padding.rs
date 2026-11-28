use matcha_better_tree::env::FrameEnv;
use matcha_better_tree::metrics::Bounds;
use matcha_better_tree::pass::{layout::layout, poll::poll, render::render};
use matcha_better_tree::services::Services;
use matcha_better_tree::tree::Tree;
use matcha_better_tree::widget::View;
use matcha_better_tree_widgets::{Sides, color_rect::ColorRect, padding::Padding};
use render_interface::{Object, Scene};

#[derive(Default)]
struct Fixture {
    tree: Tree,
    env: FrameEnv,
    services: Services,
}

impl Fixture {
    fn scene(&mut self, view: &impl View, width: f32, height: f32) -> Scene {
        self.tree.update(view, self.env, &mut self.services);
        let _ = poll(&mut self.tree, self.env, &mut self.services);
        let bounds = Bounds {
            x: width,
            y: height,
            z: 0.0,
        };
        layout(&mut self.tree, bounds, self.env, &mut self.services);
        render(&mut self.tree, self.env, &mut self.services).expect("render laid-out tree")
    }
}

fn geometry(obj: &Object) -> [f32; 4] {
    let matrix = &obj.transform;
    [
        matrix[(0, 3)],
        matrix[(1, 3)],
        matrix[(0, 0)],
        matrix[(1, 1)],
    ]
}

#[test]
fn nested_padding_repositions_the_same_rect_and_constrains_its_size() {
    let mut fixture = Fixture::default();
    let scene = |left, color| {
        let rect = ColorRect::new(30.0, 22.0).color(color).with_key(7);
        Padding::new(
            Padding::new(
                rect,
                Sides {
                    left,
                    right: 1.0,
                    top: 3.0,
                    bottom: 5.0,
                },
            ),
            Sides::all(2.0),
        )
    };
    let white = [1.0; 4];
    let first = fixture.scene(&scene(4.0, white), 60.0, 80.0);
    let rect = &first.phases[0].objects[0];
    assert_eq!(geometry(rect), [6.0, 5.0, 30.0, 22.0]);
    let moved = fixture.scene(&scene(8.0, white), 60.0, 80.0);
    let moved_rect = &moved.phases[0].objects[0];
    assert_eq!(geometry(moved_rect), [10.0, 5.0, 30.0, 22.0]);
    assert_eq!(moved_rect.texture, rect.texture);
    let recolored = fixture.scene(&scene(8.0, [0.3, 0.4, 0.1, 0.5]), 60.0, 80.0);
    assert_ne!(recolored.phases[0].objects[0].texture, rect.texture);
    let narrow = fixture.scene(&scene(8.0, white), 18.0, 20.0);
    assert_eq!(
        geometry(&narrow.phases[0].objects[0]),
        [10.0, 5.0, 5.0, 8.0]
    );
    let empty = fixture.scene(&scene(8.0, white), 6.0, 20.0);
    assert!(empty.phases[0].objects.is_empty());
}

#[test]
fn border_quads_share_their_source_and_leave_the_middle_clear() {
    let mut fixture = Fixture::default();
    let widths = Sides {
        left: 2.0,
        top: 1.0,
        right: 4.0,
        bottom: 3.0,
    };
    let rect = ColorRect::new(2.0, 2.0).border(widths, [0.2, 0.4, 0.6, 0.5]);
    let scene = fixture.scene(&rect, 21.0, 17.0);
    let objects = &scene.phases[0].objects;
    assert_eq!(
        objects.iter().map(geometry).collect::<Vec<_>>(),
        [
            [0.0, 0.0, 21.0, 17.0],
            [0.0, 0.0, 21.0, 1.0],
            [0.0, 14.0, 21.0, 3.0],
            [0.0, 1.0, 2.0, 13.0],
            [17.0, 1.0, 4.0, 13.0],
        ]
    );
    assert_ne!(objects[0].texture, objects[1].texture);
    assert!(objects[1..].iter().all(|o| o.texture == objects[1].texture));
    assert!(scene.pixel_masks.is_empty());

    let bottom_only = Sides {
        bottom: 2.0,
        ..Sides::default()
    };
    let rect = ColorRect::new(21.0, 17.0)
        .color([0.0; 4])
        .border(bottom_only, [1.0; 4]);
    let scene = fixture.scene(&rect, 21.0, 17.0);
    assert_eq!(
        scene.phases[0]
            .objects
            .iter()
            .map(geometry)
            .collect::<Vec<_>>(),
        [[0.0, 15.0, 21.0, 2.0]]
    );
}

#[test]
fn oversized_translucent_borders_cover_each_point_once_inside_the_box() {
    let mut fixture = Fixture::default();
    let rect = ColorRect::new(12.0, 12.0)
        .color([0.0; 4])
        .border(Sides::all(3.0), [1.0, 0.0, 0.0, 0.5]);
    let side_quads = |scene: Scene| {
        scene.phases[0]
            .objects
            .iter()
            .map(geometry)
            .collect::<Vec<_>>()
    };
    assert_eq!(
        side_quads(fixture.scene(&rect, 3.25, 2.0)),
        [[0.0, 0.0, 3.25, 2.0]]
    );
    assert_eq!(
        side_quads(fixture.scene(&rect, 3.25, 4.0)),
        [[0.0, 0.0, 3.25, 3.0], [0.0, 3.0, 3.25, 1.0]]
    );
    assert_eq!(
        side_quads(fixture.scene(&rect, 3.25, 8.0)),
        [
            [0.0, 0.0, 3.25, 3.0],
            [0.0, 5.0, 3.25, 3.0],
            [0.0, 3.0, 3.0, 2.0],
            [3.0, 3.0, 0.25, 2.0],
        ]
    );
}

#[test]
fn a_replacement_and_its_exiting_predecessor_both_get_their_measured_space() {
    use matcha_better_tree::context::{BuildContext, Context};
    use matcha_better_tree::metrics::Constraints;
    use matcha_better_tree::widget::{
        Children, Draw, InputResult, LayoutResult, Lifecycle, MeasureChildren, PollInfo,
        UpdateResult, Widget,
    };
    use matcha_window::event::device_event::DeviceEvent;
    use std::sync::{Arc, Mutex};

    #[derive(Clone)]
    struct Retained {
        key: u64,
        width: f32,
        placements: Arc<Mutex<Vec<(u64, f32)>>>,
    }
    impl View for Retained {
        type ChildData = ();
        fn key(&self) -> Option<u64> {
            Some(self.key)
        }
        fn build(&self, _: &mut BuildContext) -> impl Widget<V = Self> {
            self.clone()
        }
    }
    impl Widget for Retained {
        type V = Self;
        fn update(&mut self, _: &Self, _: &mut Context) -> UpdateResult {
            UpdateResult::empty()
        }
        fn poll(&mut self, _: PollInfo, _: &mut Context) -> Lifecycle {
            Lifecycle::default() // Keep the old key alive during the replacement.
        }
        fn measure(
            &self,
            c: Constraints,
            _: MeasureChildren<'_>,
            _: &mut Context,
        ) -> matcha_better_tree::metrics::Measured {
            matcha_better_tree::metrics::Measured::exact(Bounds {
                x: self.width.min(c.x[1]),
                y: 1.0,
                z: 0.0,
            })
        }
        fn layout(&mut self, b: Bounds, _: Children<'_>, _: &mut Context) -> LayoutResult {
            self.placements
                .lock()
                .expect("record placements")
                .push((self.key, b.x));
            LayoutResult::Unchanged
        }
        fn input(&mut self, _: Bounds, _: &DeviceEvent, _: &mut Context) -> InputResult {
            InputResult::default()
        }
        fn render(&self, _: Bounds, _: &mut Context) -> Draw {
            Draw::default()
        }
    }
    let placements = Arc::new(Mutex::new(Vec::new()));
    let make = |key, width| {
        let leaf = Retained {
            key,
            width,
            placements: placements.clone(),
        };
        Padding::new(Padding::new(leaf, Sides::all(2.0)), Sides::all(1.0))
    };
    let mut fixture = Fixture::default();
    fixture.scene(&make(1, 28.0), 14.0, 100.0);
    placements.lock().expect("reset placements").clear();
    fixture.scene(&make(2, 12.0), 100.0, 100.0);
    let placed = placements.lock().expect("read placements");
    assert!(placed.contains(&(1, 28.0)) && placed.contains(&(2, 12.0)));
    // Losing the larger exiting child's measurement would squeeze it to the new width.
    assert!(!placed.contains(&(1, 12.0)));
}
