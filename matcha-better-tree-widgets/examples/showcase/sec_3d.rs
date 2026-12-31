//! Interactive depth checks built out of ordinary planar widgets.
use std::f32::consts::{FRAC_PI_2, PI};

use super::{Section, theme};
use matcha_better_tree::app::PlainRendererConfig;
use matcha_better_tree::component::EventSender;
use matcha_better_tree::widget::{CursorIcon, Presence, View};
use matcha_better_tree::window::Window;
use matcha_better_tree::window::config::{Apply, WindowConfig};
use matcha_better_tree_widgets::prelude::*;
use matcha_window::window::Size;

#[derive(Clone, Copy, PartialEq, Default)]
pub enum Layout {
    #[default]
    Wrap,
    Flex,
    Grid,
}

#[derive(Clone)]
pub enum Msg {
    Offset(f32),
    Reverse,
    Hover(&'static str, Option<[f32; 3]>),
    Leave(&'static str),
    Click(&'static str),
    Rotate([f32; 2]),
    ResetCube,
    Preview(bool),
    PreviewDepth(bool),
    PreviewMsaa(bool),
    Layout(Layout),
    Yaw(f32),
}

pub struct DepthSection {
    offset: f32,
    reverse: bool,
    hover: Option<(&'static str, [f32; 3])>,
    clicked: Option<&'static str>,
    angles: [f32; 2],
    preview: bool,
    preview_renderer: PlainRendererConfig,
    layout: Layout,
    yaw: f32,
}

const START: [f32; 2] = [24., 34.];
// Lift lettering off its plane to avoid depth ties between rasterized triangles.
const LETTERING_Z: f32 = -0.5;

impl Default for DepthSection {
    fn default() -> Self {
        Self {
            offset: 0.,
            reverse: false,
            hover: None,
            clicked: None,
            angles: START,
            preview: false,
            preview_renderer: PlainRendererConfig {
                sample_count: 1,
                depth_test: true,
            },
            layout: Layout::Wrap,
            yaw: 54.,
        }
    }
}

fn caption(label: impl Into<String>) -> impl View {
    Text::new(label.into()).style(theme::subtitle_style())
}

fn readout(label: impl Into<String>) -> impl View {
    Text::new(label.into())
        .style(theme::mono_style())
        .wrap(TextWrap::NoWrap)
}

fn well(view: impl View, height: f32) -> impl View {
    view.center()
        .sized(Length::FULL, Length::px(height))
        .clip_rect()
        .surface(ShapeStyle::rounded(10.).fill(theme::BG_WELL))
}

impl DepthSection {
    // Z=0 is occupied by the showcase chrome. Keep the entire moving scene
    // in front of it, including the far edges of the rotated cards.
    fn cards(&self, events: &EventSender<Msg>) -> impl View {
        const WIDTH: f32 = 340.;
        let mut cards = Stack::new().alignment(Alignment::CENTER);
        for (i, (name, color, sign)) in [
            ("A", Color::from_hex(0x097AAB), -1.),
            ("B", Color::from_hex(0x8341D5), 1.),
        ]
        .into_iter()
        .enumerate()
        {
            let alignment = if i == 0 {
                Alignment::CENTER_LEFT
            } else {
                Alignment::CENTER_RIGHT
            };
            let shape = ShapeStyle::rounded(16.);
            let angle = sign * PI / 6.;
            let center_z = -196. + if i == 0 { self.offset } else { 0. };
            let content = column()
                .gap(4.)
                .child(Text::new(name).style(theme::heading_style().font_size(42.)))
                .child(readout(if i == 0 { "Y  -30°" } else { "Y  +30°" }))
                .align(alignment)
                .padding_xy(26., 12.)
                .transform()
                .translate_z(LETTERING_Z);
            let card = ClickArea::with_hit_shape(content, shape.clone())
                .visual(move |state| {
                    let light = color.lerp(
                        Color::WHITE,
                        if state.pressed {
                            0.45
                        } else if state.hovered {
                            0.28
                        } else {
                            0.13
                        },
                    );
                    ShapeStyle::rounded(16.).fill(LinearGradient::horizontal(light, color))
                })
                .on_click(events.emit_any(Msg::Click(name)));
            let card = HoverArea::with_hit_shape(card, shape)
                .cursor(CursorIcon::Pointer)
                .on_hover_change(events.map(move |presence: Presence| {
                    if presence.is_within() {
                        Msg::Hover(name, None)
                    } else {
                        Msg::Leave(name)
                    }
                }))
                .on_pointer_move(events.map(move |e: HoverEvent| {
                    // Local Z is always zero on a flat card. Show the depth
                    // after rotation around the card's center instead.
                    let hit = e
                        .position_3d
                        .map(|[x, y, _]| [x, y, center_z - (x - WIDTH * 0.5) * angle.sin()]);
                    Msg::Hover(name, hit)
                }))
                .sized_px(WIDTH, 132.)
                .transform()
                .rotate_y(angle)
                .translate_xyz(sign * 74., sign * 21., center_z);
            let z_index = if self.reverse { 1 - i as i32 } else { i as i32 };
            cards = cards.child_with_z(card, StackItem::default(), z_index);
        }
        cards.sized_px(480., 210.)
    }

    fn picking(&self, events: &EventSender<Msg>) -> impl View {
        let hover = match self.hover {
            Some((name, [x, y, z])) => {
                format!("Hover {name}   local XY  {x:.0}  {y:.0}    scene Z  {z:.0}")
            }
            None => "Hover —   Move across the overlap".to_owned(),
        };
        let controls = row()
            .gap(12.)
            .cross_align(CrossAlign::Center)
            .child(readout(format!("A · ΔZ  {:+4.0}", self.offset)))
            .child(
                Slider::new(self.offset, -100.0..=100.0)
                    .step(1.)
                    .on_change(events.map(Msg::Offset))
                    .width(Length::px(180.)),
            )
            .child(theme::pill_button(
                "Center",
                false,
                events.emit_any(Msg::Offset(0.)),
            ))
            .child(theme::pill_button(
                if self.reverse {
                    "Draw B → A"
                } else {
                    "Draw A → B"
                },
                self.reverse,
                events.emit_any(Msg::Reverse),
            ));
        let status = row()
            .gap(18.)
            .cross_align(CrossAlign::Center)
            .child(readout(hover))
            .child(theme::badge(
                &format!("Last click  {}", self.clicked.unwrap_or("—")),
                theme::ACCENT,
            ));
        theme::sub_card("1. Intersecting planes · Depth testing & pointer picking",
            column().gap(12.).cross_align(CrossAlign::Stretch)
                .child(caption("Click either side of the seam. Move A in depth, then reverse the draw order. The visible card should still receive the click."))
                .child(well(self.cards(events), 286.))
                .child(status.main_align(MainAlign::Center))
                .child(controls.main_align(MainAlign::Center)))
    }

    fn cube(&self, events: &EventSender<Msg>) -> impl View {
        let mut faces = Stack::new()
            .alignment(Alignment::CENTER)
            .align_z(AxisAlign::CENTER);
        let h = 68.;
        // Each plane starts facing -Z. Rotate around its own center and
        // place that center half a side away from the common pivot.
        for (name, rgb, x, y, [dx, dy, dz]) in [
            ("FRONT", 0x2367D8, 0., 0., [0., 0., -h]),
            ("RIGHT", 0x6339AF, 0., -FRAC_PI_2, [h, 0., 0.]),
            ("TOP", 0x078E96, -FRAC_PI_2, 0., [0., -h, 0.]),
            ("BACK", 0xB43976, 0., PI, [0., 0., h]),
            ("LEFT", 0xB35A16, 0., FRAC_PI_2, [-h, 0., 0.]),
            ("BASE", 0x137A57, FRAC_PI_2, 0., [0., h, 0.]),
        ] {
            let color = Color::from_hex(rgb);
            let face = Text::new(name)
                .style(theme::heading_style().font_size(18.))
                .center()
                .transform()
                .translate_z(LETTERING_Z)
                .surface(ShapeStyle::rect().fill(LinearGradient::horizontal(
                    color.lerp(Color::WHITE, 0.14),
                    color,
                )))
                .sized_px(h * 2., h * 2.)
                .transform()
                .rotate_x(x)
                .rotate_y(y)
                .translate_xyz(dx, dy, dz)
                .depth(Length::px(0.));
            faces = faces.child(face);
        }
        // The capture surface stays fixed while its children move.
        AspectRatio::xyz(1., 1., 1., faces)
            .sized_px(h * 2., h * 2.)
            .depth(Length::px(h * 2.))
            .transform()
            .origin_z(AxisAlign::CENTER)
            .rotate_x(self.angles[0].to_radians())
            .rotate_y(self.angles[1].to_radians())
            .translate_z(-160. - h)
            .center()
            .drag_area()
            .threshold(0.)
            .cursor(Some(CursorIcon::Grab))
            .dragging_cursor(Some(CursorIcon::Grabbing))
            .on_drag_move(events.map(|e: DragEvent| Msg::Rotate(e.delta)))
    }

    fn rotation(&self, events: &EventSender<Msg>) -> impl View {
        let [x, y] = self.angles;
        let buttons = row()
            .gap(10.)
            .cross_align(CrossAlign::Center)
            .child(theme::pill_button(
                "Reset",
                false,
                events.emit_any(Msg::ResetCube),
            ))
            .child(theme::pill_button(
                if self.preview {
                    "Close orthographic"
                } else {
                    "Open orthographic"
                },
                self.preview,
                events.emit_any(Msg::Preview(!self.preview)),
            ));
        let mut body = column()
            .gap(12.)
            .cross_align(CrossAlign::Stretch)
            .child(caption(
                "Drag the cube. Compare the two projections side by side.",
            ))
            .child(well(self.cube(events), 302.))
            .child(
                row()
                    .main_align(MainAlign::Center)
                    .child(readout(format!("Perspective     X {x:+.0}°    Y {y:+.0}°")))
                    .height(Length::px(26.)),
            )
            .child(buttons.main_align(MainAlign::Center));
        if self.preview {
            let config = self.preview_renderer;
            let controls = row()
                .gap(24.)
                .main_align(MainAlign::Center)
                .child(
                    Switch::new(config.depth_test)
                        .text("Depth test")
                        .on_change(events.map(Msg::PreviewDepth)),
                )
                .child(
                    Switch::new(config.sample_count == 4)
                        .text("4× MSAA")
                        .on_change(events.map(Msg::PreviewMsaa)),
                )
                .padding_all(16.)
                .surface(ShapeStyle::rect().fill(theme::BG_HEADER));
            body = body.child(
                Window::new(
                    column()
                        .cross_align(CrossAlign::Stretch)
                        .expand(self.cube(events).clip_rect(), 1.)
                        .child(controls)
                        .surface(ShapeStyle::rect().fill(theme::BG_WELL)),
                )
                .with_renderer_config(config)
                .with_config(WindowConfig {
                    title: format!(
                        "Matcha · Orthographic · {}× · Depth {}",
                        config.sample_count,
                        if config.depth_test { "on" } else { "off" }
                    ),
                    inner_size: Some(Apply::OnChange(Size::Logical {
                        width: 520.,
                        height: 440.,
                    })),
                    ..Default::default()
                })
                .on_close_requested(events.emit(Msg::Preview(false))),
            );
        }
        theme::sub_card("2. Rotation · Transform & Camera", body)
    }

    fn tiles(&self) -> impl View {
        use Axis3::*;
        let mut wrap = Wrap::axes([X, Y, Z]).gap(8.).gap_z(132.);
        let mut flex = Flex::axes([Z, X, Y]).gap(8.).gap_z(132.);
        let mut grid = Grid::fixed_columns(2)
            .rows([TrackSize::px(42.); 2])
            .depths([TrackSize::px(16.); 3])
            .gap(8.)
            .depth_gap(132.);
        for i in 0..12 {
            let color = [0x1879AB, 0x5553C4, 0x9F3976][i / 4];
            let tile = Text::new(format!("{:02}", i + 1))
                .style(theme::heading_style())
                .center()
                .transform()
                .translate_z(LETTERING_Z)
                .surface(ShapeStyle::rounded(7.).fill(Color::from_hex(color)))
                .sized_px(68., 42.)
                .depth(Length::px(16.));
            match self.layout {
                Layout::Wrap => wrap = wrap.child(tile),
                Layout::Flex => flex = flex.child(tile),
                Layout::Grid => {
                    if i == 0 {
                        grid = grid.child_with(tile, GridItem::default().depth_span(2));
                    } else if i != 11 {
                        grid = grid.child(tile);
                    }
                }
            }
        }
        // Keep a common layout box and pivot across all three algorithms.
        let content = match self.layout {
            Layout::Wrap => Stack::new().child(wrap),
            Layout::Flex => Stack::new().child(flex),
            Layout::Grid => Stack::new().child(grid),
        };
        content
            .sized_px(144., 92.)
            .depth(Length::px(312.))
            .padding(EdgeInsets::ZERO.with_depth(8., 8.))
            .transform()
            .origin_z(AxisAlign::CENTER)
            .rotate_x(12_f32.to_radians())
            .rotate_y(self.yaw.to_radians())
            .translate_z(-348.)
    }

    fn placement(&self, events: &EventSender<Msg>) -> impl View {
        let mut modes = row().gap(6.);
        for (layout, label) in [
            (Layout::Wrap, "Wrap XYZ"),
            (Layout::Flex, "Flex ZXY"),
            (Layout::Grid, "Grid · span 2"),
        ] {
            modes = modes.child(theme::pill_button(
                label,
                self.layout == layout,
                events.emit_any(Msg::Layout(layout)),
            ));
        }
        let yaw = row()
            .gap(14.)
            .cross_align(CrossAlign::Center)
            .child(readout(format!("Y {:+.0}°", self.yaw)))
            .child(
                Slider::new(self.yaw, -75.0..=75.0)
                    .step(1.)
                    .on_change(events.map(Msg::Yaw))
                    .width(Length::px(220.)),
            );
        let hint = match self.layout {
            Layout::Wrap => {
                "Fill each row, then each plane. Turn the stack to see all three planes."
            }
            Layout::Flex => "Fill depth first. Tiles 01, 02 and 03 share the same XY slot.",
            Layout::Grid => {
                "Tile 01 spans two depth tracks. Its slot stays empty on the second plane."
            }
        };
        theme::sub_card(
            "3. Layout · Three planes",
            column()
                .gap(12.)
                .cross_align(CrossAlign::Stretch)
                .child(caption(hint))
                .child(well(self.tiles(), 302.))
                .child(yaw.main_align(MainAlign::Center))
                .child(modes.main_align(MainAlign::Center)),
        )
    }
}

impl Section for DepthSection {
    type Message = Msg;

    fn update(&mut self, message: Msg) {
        match message {
            Msg::Offset(v) => self.offset = v,
            Msg::Reverse => self.reverse = !self.reverse,
            Msg::Hover(name, point) => self.hover = point.map(|p| (name, p)),
            Msg::Leave(name) => {
                if self.hover.is_some_and(|(n, _)| n == name) {
                    self.hover = None;
                }
            }
            Msg::Click(name) => self.clicked = Some(name),
            Msg::Rotate([dx, dy]) => {
                self.angles[0] = (self.angles[0] + dy * 0.55).rem_euclid(360.);
                self.angles[1] = (self.angles[1] - dx * 0.55).rem_euclid(360.);
            }
            Msg::ResetCube => self.angles = START,
            Msg::Preview(open) => self.preview = open,
            Msg::PreviewDepth(enabled) => self.preview_renderer.depth_test = enabled,
            Msg::PreviewMsaa(enabled) => {
                self.preview_renderer.sample_count = if enabled { 4 } else { 1 };
            }
            Msg::Layout(mode) => self.layout = mode,
            Msg::Yaw(value) => self.yaw = value,
        }
    }

    fn view(&mut self, events: EventSender<Msg>) -> impl View {
        let panels = Wrap::horizontal()
            .spacing(16.)
            .run_spacing(16.)
            .child(self.rotation(&events).width(Length::px(538.)))
            .child(self.placement(&events).width(Length::px(538.)));
        theme::section_card(
            "3D · Layout, depth & input",
            "X points right, Y down and Z away from you. All examples use ordinary widgets with depth testing and 4× MSAA.",
            column()
                .gap(16.)
                .cross_align(CrossAlign::Stretch)
                .child(self.picking(&events))
                .child(panels.main_align(MainAlign::Center)),
        )
    }
}
