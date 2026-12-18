//! Interactive desktop showcase for `matcha-better-tree-widgets`.
//!
//! Run with:
//! `cargo run -p matcha-better-tree-widgets --example showcase`
//!
//! Keyboard shortcuts:
//! - `Alt+0`: show all sections
//! - `Alt+1`..`Alt+5`: jump to Layout / Model / Interact / TextInput / Controls
//! - `Home` or `Alt+Home`: scroll back to the top

mod sec_controls;
mod sec_interact;
mod sec_layout;
mod sec_model;
mod sec_text_input;
mod theme;

use matcha_better_tree::app::model::{Model, ModelContext};
use matcha_better_tree::component::{Component, ComponentPod, EventSender};
use matcha_better_tree::widget::{FocusPolicy, Propagation, View};
use matcha_better_tree::window::Window;
use matcha_better_tree::window::config::{Apply, WindowConfig};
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
}

impl ShowcaseTab {
    const ALL: [Self; 6] = [
        Self::All,
        Self::Layout,
        Self::Model,
        Self::Interact,
        Self::TextInput,
        Self::Controls,
    ];

    const fn label(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Layout => "Layout",
            Self::Model => "Model",
            Self::Interact => "Interact",
            Self::TextInput => "TextInput",
            Self::Controls => "Controls",
        }
    }

    const fn status_badge(self) -> (&'static str, Color) {
        match self {
            Self::All => ("ALL · 5 SECTIONS", theme::ACCENT),
            Self::Layout => ("LAYOUT", theme::CYAN),
            Self::Model => ("MODEL & VISUALS", theme::PURPLE),
            Self::Interact => ("INTERACTION", theme::SUCCESS),
            Self::TextInput => ("TEXT INPUT", theme::WARNING),
            Self::Controls => ("CONTROLS", theme::INFO),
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

/// Top-level application model hosting the desktop window and [`ShowcaseRoot`] pod.
struct ShowcaseApp {
    root: ComponentPod<ShowcaseRoot>,
}

impl Default for ShowcaseApp {
    fn default() -> Self {
        Self {
            root: ComponentPod::new(ShowcaseRoot::default()),
        }
    }
}

impl Model for ShowcaseApp {
    fn view(&mut self, ctx: &ModelContext<'_>) -> impl View {
        Window::new(self.root.view(ctx))
            .with_config(WindowConfig {
                title: "Matcha Widgets Showcase".into(),
                inner_size: Some(Apply::Init([1280, 860].into())),
                min_inner_size: Some(Apply::Init([720, 520].into())),
                ..Default::default()
            })
            .on_close_requested(|| {
                #[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
                std::process::exit(0);
            })
    }
}

/// Root component holding section filter tabs, shared page scroll state, and all 5 section pods.
struct ShowcaseRoot {
    active_tab: ShowcaseTab,
    page_scroll: ScrollState,
    scroll_metrics: ScrollMetrics,
    layout_pod: ComponentPod<sec_layout::LayoutSection>,
    model_pod: ComponentPod<sec_model::ModelSection>,
    interact_pod: ComponentPod<sec_interact::InteractSection>,
    text_input_pod: ComponentPod<sec_text_input::TextInputSection>,
    controls_pod: ComponentPod<sec_controls::ControlsSection>,
}

impl Default for ShowcaseRoot {
    fn default() -> Self {
        Self::with_tab(ShowcaseTab::All)
    }
}

impl ShowcaseRoot {
    fn with_tab(active_tab: ShowcaseTab) -> Self {
        Self {
            active_tab,
            page_scroll: ScrollState::new(),
            scroll_metrics: ScrollMetrics::default(),
            layout_pod: ComponentPod::new(sec_layout::LayoutSection::default()),
            model_pod: ComponentPod::new(sec_model::ModelSection::default()),
            interact_pod: ComponentPod::new(sec_interact::InteractSection::default()),
            text_input_pod: ComponentPod::new(sec_text_input::TextInputSection::default()),
            controls_pod: ComponentPod::new(sec_controls::ControlsSection::default()),
        }
    }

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
            _ => {}
        }
        match key.logical_key() {
            Key::Character(c) if c == "0" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::All)),
            Key::Character(c) if c == "1" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Layout)),
            Key::Character(c) if c == "2" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Model)),
            Key::Character(c) if c == "3" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Interact)),
            Key::Character(c) if c == "4" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::TextInput)),
            Key::Character(c) if c == "5" => Some(ShowcaseMsg::SelectTab(ShowcaseTab::Controls)),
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
                Text::new("Alt+0..5 Tabs · Home Top")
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
                    .style(theme::mono_style().font_size(11.5).color(theme::TEXT_SECONDARY))
                    .wrap(TextWrap::NoWrap),
            )
            .padding_xy(24.0, 8.0)
            .surface(ShapeStyle::rect().fill(theme::BG_HEADER));

        column()
            .cross_align(CrossAlign::Stretch)
            .child(top_border)
            .child(bar)
    }

    fn build_sections(&mut self, ctx: &ModelContext<'_>) -> impl View {
        let mut stack = column().gap(24.0).cross_align(CrossAlign::Stretch);

        match self.active_tab {
            ShowcaseTab::All => {
                stack = stack
                    .child(
                        SizedBox::new(self.layout_pod.view(ctx))
                            .width(Length::FULL)
                            .key(1),
                    )
                    .child(
                        SizedBox::new(self.model_pod.view(ctx))
                            .width(Length::FULL)
                            .key(2),
                    )
                    .child(
                        SizedBox::new(self.interact_pod.view(ctx))
                            .width(Length::FULL)
                            .key(3),
                    )
                    .child(
                        SizedBox::new(self.text_input_pod.view(ctx))
                            .width(Length::FULL)
                            .key(4),
                    )
                    .child(
                        SizedBox::new(self.controls_pod.view(ctx))
                            .width(Length::FULL)
                            .key(5),
                    );
            }
            ShowcaseTab::Layout => {
                stack = stack.child(
                    SizedBox::new(self.layout_pod.view(ctx))
                        .width(Length::FULL)
                        .key(1),
                );
            }
            ShowcaseTab::Model => {
                stack = stack.child(
                    SizedBox::new(self.model_pod.view(ctx))
                        .width(Length::FULL)
                        .key(2),
                );
            }
            ShowcaseTab::Interact => {
                stack = stack.child(
                    SizedBox::new(self.interact_pod.view(ctx))
                        .width(Length::FULL)
                        .key(3),
                );
            }
            ShowcaseTab::TextInput => {
                stack = stack.child(
                    SizedBox::new(self.text_input_pod.view(ctx))
                        .width(Length::FULL)
                        .key(4),
                );
            }
            ShowcaseTab::Controls => {
                stack = stack.child(
                    SizedBox::new(self.controls_pod.view(ctx))
                        .width(Length::FULL)
                        .key(5),
                );
            }
        }

        stack
            .padding_xy(28.0, 24.0)
            .width(Length::FULL)
            .max_width(1240.0)
            .align(Alignment::TOP_CENTER)
    }
}

impl Component for ShowcaseRoot {
    type Message = ShowcaseMsg;

    fn update(
        &mut self,
        message: Self::Message,
        _ctx: &ModelContext<'_>,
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

    fn view(
        &mut self,
        ctx: &ModelContext<'_>,
        events: EventSender<Self::Message>,
    ) -> impl View {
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
            .build_sections(ctx)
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

#[cfg(not(all(target_arch = "wasm32", target_os = "unknown")))]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_better_tree::app::{App, PlainRendererConfig};
    use matcha_window::adapter::Adapter;

    let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::standard()))?;
    let config = PlainRendererConfig { sample_count: 4 };
    let app = App::with_renderer_config(ShowcaseApp::default(), gpu, config)?;
    Adapter::new(app).run()?;
    Ok(())
}

#[cfg(all(target_arch = "wasm32", target_os = "unknown"))]
fn main() {
    eprintln!("Run this native winit showcase example on a desktop target.");
}

#[cfg(all(test, not(all(target_arch = "wasm32", target_os = "unknown"))))]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, Ordering};

    use gpu_utils::gpu::{Gpu, GpuDescriptor};
    use matcha_better_tree::app::App;
    use matcha_better_tree::app::model::{Model, ModelContext};
    use matcha_better_tree::component::ComponentPod;
    use matcha_better_tree::env::FrameEnv;
    use matcha_better_tree::metrics::Bounds;
    use matcha_better_tree::pass::{input, layout, poll, render};
    use matcha_better_tree::services::Services;
    use matcha_better_tree::tree::Tree;
    use matcha_better_tree::widget::{DeviceEvent, View};
    use matcha_better_tree_widgets::prelude::Empty;
    use matcha_window::adapter::Adapter;
    use matcha_window::event::device_event::{
        Code, DeviceEventData, ElementState, Key, KeyInput, KeyboardState, Location, Modifiers,
        NamedKey,
    };
    use matcha_window::headless_interface::{HeadlessEventLoop, HeadlessEventLoopProxy};
    use plain_renderer::{PlainRenderer, PlainTarget};
    use render_interface::TextureRegion;

    use super::{ShowcaseApp, ShowcaseRoot, ShowcaseTab};

    struct TabSmokeModel {
        device: wgpu::Device,
        queue: wgpu::Queue,
        ran: Arc<AtomicBool>,
    }

    impl Model for TabSmokeModel {
        fn view(&mut self, ctx: &ModelContext<'_>) -> impl View {
            let target_tex = self.device.create_texture(&wgpu::TextureDescriptor {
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
            let mut renderer = PlainRenderer::new(&self.device, &self.queue);

            let env = FrameEnv::default();
            let viewport = Bounds::xy(1280.0, 860.0);

            for tab in ShowcaseTab::ALL {
                let mut pod = ComponentPod::new(ShowcaseRoot::with_tab(tab));
                let view = pod.view(ctx);

                let mut services = Services::new();
                let mut tree = Tree::new();
                tree.update(&view, env, &mut services);
                let _ = poll::poll(&mut tree, env, &mut services);
                layout::layout(&mut tree, viewport, env, &mut services);
                let _ = input::sync_input_state(&mut tree, env, &mut services);

                let scene = render::render(&mut tree, env, &mut services)
                    .expect("showcase render pass succeeds");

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

            self.ran.store(true, Ordering::SeqCst);
            Empty::new()
        }
    }

    #[test]
    fn showcase_renders_all_tabs_in_tree_and_plain_renderer() {
        let render_gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
            .expect("noop render gpu initializes");
        let (device, queue) = render_gpu
            .context()
            .expect("noop render gpu provides device and queue");

        let app_gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
            .expect("noop app gpu initializes");
        let ran = Arc::new(AtomicBool::new(false));
        let mut adapter = Adapter::new(App::new(
            TabSmokeModel {
                device,
                queue,
                ran: Arc::clone(&ran),
            },
            app_gpu,
        ));
        let event_loop = HeadlessEventLoop::new();
        let proxy = HeadlessEventLoopProxy::new();

        adapter.init(Box::new(proxy), &event_loop);
        adapter.resumed(&event_loop);
        adapter.create_surface(&event_loop);

        assert!(
            ran.load(Ordering::SeqCst),
            "TabSmokeModel::view must execute across all showcase tabs"
        );
    }

    #[test]
    fn showcase_app_mounts_window_and_handles_tab_shortcuts_headlessly() {
        let gpu = futures::executor::block_on(Gpu::new(GpuDescriptor::noop()))
            .expect("noop gpu initializes");
        let mut adapter = Adapter::new(App::new(ShowcaseApp::default(), gpu));
        let event_loop = HeadlessEventLoop::new();
        let proxy = HeadlessEventLoopProxy::new();

        adapter.init(Box::new(proxy.clone()), &event_loop);
        adapter.resumed(&event_loop);
        adapter.create_surface(&event_loop);

        let [window_id]: [_; 1] = event_loop
            .created_window_ids()
            .try_into()
            .expect("ShowcaseApp declares exactly one window");
        adapter.render(window_id);

        let shortcuts = [
            (Code::Digit1, Key::Character("1".into()), true),
            (Code::Digit2, Key::Character("2".into()), true),
            (Code::Digit3, Key::Character("3".into()), true),
            (Code::Digit4, Key::Character("4".into()), true),
            (Code::Digit5, Key::Character("5".into()), true),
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
