//! Interactive showcase for `matcha-better-tree-widgets`.
//!
//! Run with:
//! `cargo run -p matcha-showcase`
//! Append `-- --3d` to start on the 3D tab.
//!
//! WebGPU: run `trunk serve` in matcha-showcase/.
//!
//! Keyboard shortcuts:
//! - `Alt+0`: show all sections
//! - `Alt+1`..`Alt+6`: jump to Layout / Model / Interact / TextInput / Controls / 3D
//! - `Home` or `Alt+Home`: scroll back to the top

mod sec_3d;
mod sec_controls;
mod sec_interact;
mod sec_layout;
mod sec_model;
mod sec_text_input;
mod theme;

use matcha_better_tree::component::{Component, ComponentView, EventSender};
use matcha_better_tree::context::Context;
use matcha_better_tree::widget::{FocusPolicy, Propagation, View};
use matcha_better_tree::window::Window;
#[cfg(not(web))]
use matcha_better_tree::window::config::Apply;
use matcha_better_tree::window::config::WindowConfig;
use matcha_better_tree_widgets::prelude::*;
use matcha_window::event::device_event::{Code, Key, KeyInput, NamedKey};

/// Active view filter in the showcase shell.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
enum ShowcaseTab {
    #[default]
    All,
    Layout,
    Model,
    Interact,
    TextInput,
    Controls,
    ThreeD,
}

impl ShowcaseTab {
    const ALL: [Self; 7] = [
        Self::All,
        Self::Layout,
        Self::Model,
        Self::Interact,
        Self::TextInput,
        Self::Controls,
        Self::ThreeD,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Layout => "Layout",
            Self::Model => "Model",
            Self::Interact => "Interact",
            Self::TextInput => "TextInput",
            Self::Controls => "Controls",
            Self::ThreeD => "3D",
        }
    }

    const fn status_badge(self) -> (&'static str, Color) {
        match self {
            Self::All => ("ALL · 6 SECTIONS", theme::ACCENT),
            Self::Layout => ("LAYOUT", theme::CYAN),
            Self::Model => ("MODEL & VISUALS", theme::PURPLE),
            Self::Interact => ("INTERACTION", theme::SUCCESS),
            Self::TextInput => ("TEXT INPUT", theme::WARNING),
            Self::Controls => ("CONTROLS", theme::INFO),
            Self::ThreeD => ("3D", theme::CYAN),
        }
    }
}

/// Messages handled by [`ShowcaseRoot`].
#[derive(Debug, Clone)]
enum ShowcaseMsg {
    SelectTab(ShowcaseTab),
    ScrollToTop,
    Scrolled(ScrollMetrics),
}

const LAYOUT_DEPTH: f32 = 384.;
const NEAR: f32 = 300.;
const FAR: f32 = 12000.;

fn main_camera(viewport: [f32; 2]) -> render_interface::Camera {
    // Keep Z=0 in logical pixels. Leave room for the tilted panels on
    // small screens and limit parallax near the edges of tall windows.
    let distance = (viewport[1] * 2.4).clamp(2100., 7500.);
    render_interface::Camera::perspective_ui(viewport, distance)
}

fn showcase_window(tab: ShowcaseTab) -> impl View {
    Window::new(ComponentView::<ShowcaseRoot>::new(tab))
        .with_camera_for_viewport(main_camera)
        .with_depth_range(NEAR, FAR)
        .with_layout_depth(LAYOUT_DEPTH)
        .with_config(WindowConfig {
            title: "Matcha Widgets Showcase".into(),
            #[cfg(web)]
            canvas_id: Some("matcha-canvas".into()),
            #[cfg(not(web))]
            inner_size: Apply::Init([1280, 860].into()),
            #[cfg(not(web))]
            min_inner_size: Apply::Init(Some([720, 520].into())),
            ..Default::default()
        })
        .on_close_requested(|| {
            #[cfg(not(web))]
            std::process::exit(0);
        })
}

// Keep each section's state mounted when filtering tabs. Only visible sections
// declare their controls, so hidden widgets cannot hold focus or receive input.
trait Section: Default + utils::MaybeSendSync + 'static {
    type Message: utils::MaybeSend + 'static;
    fn update(&mut self, message: Self::Message);
    fn view(&mut self, events: EventSender<Self::Message>) -> impl View;
}

struct TabSection<S> {
    section: S,
    visible: bool,
}

impl<S: Section> Component for TabSection<S> {
    type Props = bool;
    type Message = S::Message;

    fn new(visible: &bool) -> Self {
        Self {
            section: S::default(),
            visible: *visible,
        }
    }

    fn update_props(&mut self, visible: &bool) -> bool {
        let changed = self.visible != *visible;
        self.visible = *visible;
        changed
    }

    fn update(&mut self, message: S::Message, _: &mut Context, _: &EventSender<S::Message>) {
        self.section.update(message);
    }

    fn view(&mut self, _: &mut Context, events: EventSender<S::Message>) -> impl View {
        if self.visible {
            column().child(self.section.view(events).width(Length::FULL))
        } else {
            column()
        }
    }
}

#[derive(Default)]
struct ShowcaseRoot {
    active_tab: ShowcaseTab,
    page_scroll: ScrollState,
    scroll_metrics: ScrollMetrics,
}

impl ShowcaseRoot {
    fn reset_scroll(&mut self) {
        self.page_scroll.set_offset(ScrollOffset::ZERO);
        self.scroll_metrics.offset = ScrollOffset::ZERO;
    }

    fn map_alt_shortcut(key: &KeyInput) -> Option<ShowcaseMsg> {
        if !key.alt_held() {
            return None;
        }
        match key.physical_key() {
            Code::Digit0 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::All)),
            Code::Digit1 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::Layout)),
            Code::Digit2 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::Model)),
            Code::Digit3 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::Interact)),
            Code::Digit4 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::TextInput)),
            Code::Digit5 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::Controls)),
            Code::Digit6 => return Some(ShowcaseMsg::SelectTab(ShowcaseTab::ThreeD)),
            _ => {}
        }
        match key.logical_key() {
            Key::Character(c) if c == "0" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::All)),
            Key::Character(c) if c == "1" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Layout)),
            Key::Character(c) if c == "2" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Model)),
            Key::Character(c) if c == "3" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Interact)),
            Key::Character(c) if c == "4" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::TextInput)),
            Key::Character(c) if c == "5" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Controls)),
            Key::Character(c) if c == "6" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::ThreeD)),
            Key::Named(NamedKey::Home) => Some(ShowcaseMsg::ScrollToTop),
            _ => None,
        }
    }

    fn build_header(&self, events: &EventSender<ShowcaseMsg>, metrics: ScrollMetrics) -> impl View {
        let (badge_text, badge_color) = self.active_tab.status_badge();
        let max_y = metrics.max_offset().y;
        let scroll_readout = format!("Y: {:.0} / {:.0} px", metrics.offset.y, max_y);

        let brand = row()
            .gap(12.0)
            .cross_align(CrossAlign::Center)
            .child(
                Graphic::new(
                    ShapeStyle::rounded(8.0)
                        .fill(LinearGradient::horizontal(theme::ACCENT, theme::CYAN)),
                )
                .sized_px(26.0, 26.0),
            )
            .child(
                Text::new("Matcha Widgets Showcase")
                    .style(theme::heading_style().font_size(18.0))
                    .wrap(TextWrap::NoWrap),
            )
            .child(theme::badge(badge_text, badge_color));

        let right_controls = row()
            .gap(10.0)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new("Alt+0..6 Tabs · Home Top")
                    .style(theme::caption_style())
                    .wrap(TextWrap::NoWrap),
            )
            .child(theme::badge(&scroll_readout, theme::BG_SURFACE_ALT))
            .child(theme::pill_button(
                "↑ Top",
                false,
                events.emit_any(ShowcaseMsg::ScrollToTop),
            ));

        let top_bar = row()
            .gap(16.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(brand)
            .child(right_controls);

        let mut tab_strip = row().gap(8.0).cross_align(CrossAlign::Center);
        for tab in ShowcaseTab::ALL {
            tab_strip = tab_strip.child(theme::pill_button(
                tab.label(),
                self.active_tab == tab,
                events.emit_any(ShowcaseMsg::SelectTab(tab)),
            ));
        }

        let header_content = column()
            .gap(12.0)
            .cross_align(CrossAlign::Stretch)
            .child(top_bar)
            .child(tab_strip)
            .padding_xy(24.0, 14.0)
            .surface(ShapeStyle::rect().fill(theme::BG_HEADER));

        let bottom_border = Graphic::new(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
            .sized(Length::FULL, Length::px(1.0));

        column()
            .cross_align(CrossAlign::Stretch)
            .child(header_content)
            .child(bottom_border)
    }

    fn build_footer(&self, metrics: ScrollMetrics) -> impl View {
        let max_y = metrics.max_offset().y;
        let readout = format!(
            "Scroll Y: {:.0} / {:.0} px · Viewport: {:.0}×{:.0}",
            metrics.offset.y, max_y, metrics.viewport_size[0], metrics.viewport_size[1]
        );

        let top_border = Graphic::new(ShapeStyle::rect().fill(theme::BORDER_SUBTLE))
            .sized(Length::FULL, Length::px(1.0));

        let bar = row()
            .gap(16.0)
            .main_align(MainAlign::SpaceBetween)
            .cross_align(CrossAlign::Center)
            .child(
                Text::new("matcha-better-tree-widgets · Proposal layout, visuals & interaction")
                    .style(theme::caption_style())
                    .wrap(TextWrap::NoWrap),
            )
            .child(
                Text::new(readout)
                    .style(
                        theme::mono_style()
                            .font_size(11.5)
                            .color(theme::TEXT_SECONDARY),
                    )
                    .wrap(TextWrap::NoWrap),
            )
            .padding_xy(24.0, 8.0)
            .surface(ShapeStyle::rect().fill(theme::BG_HEADER));

        column()
            .cross_align(CrossAlign::Stretch)
            .child(top_border)
            .child(bar)
    }

    fn section<S: Section>(&self, tab: ShowcaseTab) -> impl View {
        ComponentView::<TabSection<S>>::new(
            self.active_tab == ShowcaseTab::All || self.active_tab == tab,
        )
    }

    fn build_sections(&self) -> impl View {
        column()
            .gap(if self.active_tab == ShowcaseTab::All {
                24.0
            } else {
                0.0
            })
            .cross_align(CrossAlign::Stretch)
            .child(self.section::<sec_layout::LayoutSection>(ShowcaseTab::Layout))
            .child(self.section::<sec_model::ModelSection>(ShowcaseTab::Model))
            .child(self.section::<sec_interact::InteractSection>(ShowcaseTab::Interact))
            .child(self.section::<sec_text_input::TextInputSection>(ShowcaseTab::TextInput))
            .child(self.section::<sec_controls::ControlsSection>(ShowcaseTab::Controls))
            .child(self.section::<sec_3d::DepthSection>(ShowcaseTab::ThreeD))
            .padding_xy(28.0, 24.0)
            .width(Length::FULL)
            .max_width(1240.0)
            .align(Alignment::TOP_CENTER)
    }
}

impl Component for ShowcaseRoot {
    type Message = ShowcaseMsg;
    type Props = ShowcaseTab;

    fn new(tab: &ShowcaseTab) -> Self {
        Self {
            active_tab: *tab,
            ..Self::default()
        }
    }

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &mut Context,
        _events: &EventSender<Self::Message>,
    ) {
        match message {
            ShowcaseMsg::SelectTab(tab) => {
                if self.active_tab != tab {
                    self.active_tab = tab;
                    self.reset_scroll();
                }
            }
            ShowcaseMsg::ScrollToTop => {
                self.reset_scroll();
            }
            ShowcaseMsg::Scrolled(metrics) => {
                self.scroll_metrics = metrics;
            }
        }
    }

    fn view(&mut self, _ctx: &mut Context, events: EventSender<Self::Message>) -> impl View {
        #[cfg(web)]
        _ctx.get_or_init_resource(|| {
            use matcha_better_tree_widgets::model::TextEngine;
            let engine = TextEngine::empty();
            let font = include_bytes!(env!("SHOWCASE_FONT"));
            assert!(engine.register_font_bytes(font.as_slice()) > 0);
            assert!(engine.set_generic_family(GenericFamily::SansSerif, "Noto Sans JP"));
            engine
        });

        let live_metrics = {
            let shared = self.page_scroll.metrics();
            if shared.viewport_size[0] > 0.0 || shared.viewport_size[1] > 0.0 {
                shared
            } else {
                self.scroll_metrics
            }
        };

        let header = self.build_header(&events, live_metrics);
        let footer = self.build_footer(live_metrics);
        let body = self
            .build_sections()
            .scroll_view()
            .axis(ScrollAxis::Vertical)
            .state(self.page_scroll.clone())
            .on_scroll(events.map(ShowcaseMsg::Scrolled));

        let preview_sender = events.clone();
        let bubble_sender = events;

        column()
            .cross_align(CrossAlign::Stretch)
            .child(header)
            .expand(body, 1.0)
            .child(footer)
            .sized(Length::FULL, Length::FULL)
            .surface(ShapeStyle::rect().fill(theme::BG_APP))
            .key_area()
            .focus_policy(FocusPolicy::Focusable)
            .auto_focus(true)
            .on_preview_key_down(move |key: &KeyInput| {
                if let Some(msg) = Self::map_alt_shortcut(key) {
                    let _ = preview_sender.try_emit(msg);
                    Propagation::Stop
                } else {
                    Propagation::Continue
                }
            })
            .on_key_down(move |key: &KeyInput| {
                if matches!(key.logical_key(), Key::Named(NamedKey::Home)) {
                    let _ = bubble_sender.try_emit(ShowcaseMsg::ScrollToTop);
                    Propagation::Stop
                } else {
                    Propagation::Continue
                }
            })
    }
}

#[cfg(not(web))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_better_tree::app::App;
    use matcha_window::adapter::Adapter;

    let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::standard()))?;
    let tab = if std::env::args_os().any(|arg| arg == "--3d") {
        ShowcaseTab::ThreeD
    } else {
        ShowcaseTab::All
    };
    let app = App::with_renderer_config(showcase_window(tab), gpu, RENDERER)?;
    Adapter::new(app).run()?;
    Ok(())
}

const RENDERER: plain_renderer::PlainRendererConfig = plain_renderer::PlainRendererConfig {
    sample_count: 4,
    depth_test: true,
};

#[cfg(web)]
fn main() {
    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_better_tree::app::App;
    use matcha_window::adapter::Adapter;

    console_error_panic_hook::set_once();
    let _ = console_log::init_with_level(log::Level::Info);
    wasm_bindgen_futures::spawn_local(async {
        let gpu = Gpu::new(GpuDescriptor::standard())
            .await
            .expect("WebGPU initialization failed");
        let app = App::with_renderer_config(showcase_window(ShowcaseTab::All), gpu, RENDERER)
            .expect("unsupported showcase renderer configuration");
        Adapter::new(app).run();
    });
}

#[cfg(all(test, not(web)))]
mod tests {
    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_better_tree::StandaloneUi;
    use matcha_better_tree::app::App;
    use matcha_better_tree::component::ComponentView;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Bounds;
    use matcha_better_tree::widget::DeviceEvent;
    use matcha_window::adapter::Adapter;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, ElementState, Key, KeyInput, KeyboardState, Location, Modifiers,
        NamedKey,
    };
    use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};
    use plain_renderer::PlainTarget;
    use render_interface::TextureRegion;

    use super::{
        FAR, LAYOUT_DEPTH, NEAR, RENDERER, ShowcaseRoot, ShowcaseTab, main_camera, showcase_window,
    };

    // The noop adapter cannot allocate multisampled attachments.
    const HEADLESS: plain_renderer::PlainRendererConfig = plain_renderer::PlainRendererConfig {
        sample_count: 1,
        ..RENDERER
    };

    #[test]
    fn hiding_a_section_unmounts_its_controls_but_preserves_its_state() {
        use super::{Section, TabSection};
        use matcha_better_tree::component::EventSender;
        use matcha_better_tree::widget::View;
        use matcha_better_tree_widgets::prelude::*;

        #[derive(Default)]
        struct Counter(usize);

        impl Section for Counter {
            type Message = ();

            fn update(&mut self, _: ()) {
                self.0 += 1;
            }

            fn view(&mut self, events: EventSender<()>) -> impl View {
                events.try_emit(()).expect("queue counter update");
                let mut markers = column();
                for _ in 0..=self.0 {
                    markers = markers.child(
                        Graphic::new(ShapeStyle::rect().fill(Color::WHITE)).sized_px(10.0, 10.0),
                    );
                }
                markers
            }
        }

        let mut ui = StandaloneUi::new();
        let env = FrameEnv::default();
        for (visible, expected) in [(true, 1), (false, 0), (true, 2)] {
            ui.update(&ComponentView::<TabSection<Counter>>::new(visible), env);
            let _ = ui.poll(env);
            ui.layout(Bounds::xy(100.0, 100.0), env);
            let scene = ui.render(env).expect("render section");
            assert_eq!(scene.phases[0].objects.len(), expected);
        }
    }

    #[test]
    fn showcase_renders_all_tabs_in_tree_and_plain_renderer() {
        let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
            .expect("noop render gpu initializes");
        let (device, queue) = gpu
            .context()
            .expect("noop render gpu provides device and queue");
        let target_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("showcase smoke target"),
            size: wgpu::Extent3d {
                width: 1280,
                height: 860,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());
        let mut renderer = HEADLESS
            .bind(gpu.adapter(), &device, &queue)
            .unwrap()
            .create_renderer();

        let size = [1280.0, 860.0];
        let env = FrameEnv::default().with_viewport_size(size);
        let viewport = Bounds::new(size[0], size[1], LAYOUT_DEPTH);

        for tab in ShowcaseTab::ALL {
            let view = ComponentView::<ShowcaseRoot>::new(tab);

            let mut ui = StandaloneUi::new()
                .with_depth_test(HEADLESS.depth_test)
                .with_camera(main_camera(size))
                .with_depth_range(NEAR, FAR);
            ui.update(&view, env);
            let poll = ui.poll(env);
            ui.layout(viewport, env);
            let _ = ui.sync_input_state(env);

            let frame = ui.render_frame(env).expect("showcase render pass succeeds");
            // At the top, even All and Controls have no visible animation.
            assert_eq!(
                poll.next_poll.merge(frame.next_animation),
                matcha_better_tree::widget::NextPoll::Wait,
                "unexpected idle wake for {tab:?}"
            );
            let scene = frame.scene;

            if matches!(tab, ShowcaseTab::ThreeD) {
                let objects = scene.phases.iter().flat_map(|phase| &phase.objects);
                for sign in [-1., 1.] {
                    assert!(
                        objects.clone().any(|obj| sign * obj.transform[(2, 0)] > 0.),
                        "tab {tab:?} should include planes tilted in both directions"
                    );
                }
            }

            assert!(
                !scene.phases.is_empty(),
                "tab {tab:?}: expected at least one render phase"
            );
            assert!(
                !scene.phases[0].objects.is_empty(),
                "tab {tab:?}: expected non-empty scene objects"
            );
            assert!(
                !scene.pixel_masks.is_empty(),
                "tab {tab:?}: expected ScrollView clip mask"
            );
            for phase in &scene.phases {
                for obj in &phase.objects {
                    if let Some(mask_idx) = obj.mask {
                        assert!(
                            (mask_idx.0 as usize) < scene.pixel_masks.len(),
                            "tab {tab:?}: clip mask index {} out of bounds (len {})",
                            mask_idx.0,
                            scene.pixel_masks.len()
                        );
                    }
                }
            }

            let region = TextureRegion::whole(&target_view, target_tex.format())
                .expect("whole target texture region");
            renderer
                .render(
                    &scene,
                    PlainTarget {
                        region,
                        logical_size: [1280.0, 860.0],
                        clear: wgpu::Color::TRANSPARENT,
                        initial: None,
                    },
                )
                .expect("PlainRenderer::render succeeds");
            assert!(
                renderer.stats().draw_calls > 0,
                "tab {tab:?}: expected non-zero PlainRenderer draw calls"
            );
        }
    }

    #[test]
    fn showcase_app_mounts_window_and_handles_tab_shortcuts_headlessly() {
        let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
            .expect("noop gpu initializes");
        let app = App::with_renderer_config(showcase_window(ShowcaseTab::All), gpu, HEADLESS)
            .expect("single-sample depth renderer");
        let mut adapter = Adapter::new(app);
        let event_loop = HeadlessEventLoop::new();
        let proxy = HeadlessEventLoopProxy::new();

        adapter.init(Box::new(proxy.clone()), &event_loop);
        adapter.resumed(&event_loop);
        adapter.create_surface(&event_loop);

        let [window_id]: [_; 1] = event_loop
            .created_window_ids()
            .try_into()
            .expect("showcase declares exactly one window");
        adapter.render(window_id);

        let shortcuts = [
            (Code::Digit1, Key::Character("1".into()), true),
            (Code::Digit2, Key::Character("2".into()), true),
            (Code::Digit3, Key::Character("3".into()), true),
            (Code::Digit4, Key::Character("4".into()), true),
            (Code::Digit5, Key::Character("5".into()), true),
            (Code::Digit6, Key::Character("6".into()), true),
            (Code::Digit0, Key::Character("0".into()), true),
            (Code::Home, Key::Named(NamedKey::Home), false),
        ];

        for (code, logical_key, alt) in shortcuts {
            if alt {
                adapter.device_event(
                    &event_loop,
                    window_id,
                    DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::ALT)),
                );
            }
            adapter.device_event(
                &event_loop,
                window_id,
                DeviceEvent::stateless(DeviceEventData::Keyboard(KeyInput {
                    physical_key: code,
                    logical_key,
                    text: None,
                    location: Location::Standard,
                    state: ElementState::Pressed(0),
                    repeat: false,
                    snapshot: KeyboardState::new(),
                })),
            );
            if alt {
                adapter.device_event(
                    &event_loop,
                    window_id,
                    DeviceEvent::stateless(DeviceEventData::ModifiersChanged(Modifiers::empty())),
                );
            }

            for cmd in proxy.drain_commands() {
                adapter.ui_command(&event_loop, cmd);
            }
            adapter.render(window_id);
        }
    }
}
