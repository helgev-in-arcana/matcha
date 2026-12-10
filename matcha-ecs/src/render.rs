//! Render dispatch: snapshot extraction and the [`RenderDriver`] that turns a
//! per-frame [`RenderSnapshot`] into pixels.
//!
//! The main thread runs the render schedule, acquires the window's
//! `SurfaceTexture`, extracts a flat list of `(RenderItem, transform)` into a
//! [`RenderSnapshot`], and hands it to a
//! [`RenderDriver`]. The default [`ThreadDriver`] forwards each snapshot to a
//! per-window worker thread that invokes lightweight draw writers, calls
//! [`PlainRenderer::render`], and presents. The `RenderItem` builders run on
//! that worker thread, not the main thread.
//!
//! [`InlineDriver`] runs the same `build_and_present` synchronously on the caller.
//! Both drivers share the same scene assembly and GPU recording path.

use std::sync::Arc;
// `ThreadDriver`'s alone — it is native-only, and so are these.
#[cfg(not(web))]
use std::{collections::HashMap, sync::mpsc, thread::JoinHandle};

use bevy_ecs::{entity::Entity, world::World};
use matcha_window::window::WindowId;
use nalgebra::Matrix4;
#[cfg(not(web))]
use parking_lot::Condvar;
use parking_lot::Mutex;
use plain_renderer::{PlainError, PlainRenderer, PlainTarget};
use render_interface::PixelMaskIndex;
use render_interface::{MaskDescriptor, MaskSource, MeshSource, PixelMask};

use crate::{
    clip::ClipArena,
    components::{
        focus::{FocusWithin, Focused},
        input::{Active, Hovered},
        layout::{GlobalTransform, LayoutOutput},
        render::{RenderCtx, RenderItem, RenderOpacity},
    },
    traversal,
};

/// One drawable entity captured for a frame: its revision and shared deferred
/// builder, its window-space transform composed by layout, the size
/// layout allocated to it (`LayoutOutput::size` — what the builder must draw at),
/// its current opacity (`1.0` if the entity has no `RenderOpacity`), and its
/// focus and pointer state.
pub struct RenderItemSnapshot {
    /// Which entity this was extracted from. Nothing on the render path reads
    /// it — it is here so a frame can be traced back to the tree that produced
    /// it, by a debugger or a test asserting on paint order.
    pub entity: Entity,
    pub revision: u64,
    pub builder: Arc<crate::components::render::DrawBuilder>,
    pub transform: Matrix4<f32>,
    pub size: [f32; 2],
    pub opacity: f32,
    pub focused: bool,
    pub focus_within: bool,
    pub hovered: bool,
    pub active: bool,
    /// Innermost enclosing clip, as an index into the frame's [`ClipArena`].
    /// The clips it inherits are that one's ancestors.
    pub clip: Option<u32>,
}

/// One window's drawable entities plus the clips they sit inside, in paint
/// order. Both come out of the same walk: a clip is only meaningful relative to
/// the items it encloses.
#[derive(Default)]
pub struct ExtractedFrame {
    pub items: Vec<RenderItemSnapshot>,
    pub clips: ClipArena,
}

/// Everything a [`RenderDriver`] needs to draw one window's frame. Owns the
/// acquired `SurfaceTexture` and a shared handle to the scene assembly state
/// and backend. This CPU dispatch snapshot is distinct from the GPU phase-start
/// image provided to resource generators by `render-interface`.
pub struct RenderSnapshot {
    pub window_id: WindowId,
    pub surface_texture: wgpu::SurfaceTexture,
    /// Render target view of `surface_texture`, made by
    /// `WindowSurface::create_render_view` — the one place that knows a view's
    /// format is not always its texture's. Built when the snapshot is, because
    /// that is where the surface is still in reach.
    pub view: wgpu::TextureView,
    /// The format `view` is in, and so the format pipelines target.
    pub format: wgpu::TextureFormat,
    pub viewport_size: [f32; 2],
    pub load_color: wgpu::Color,
    pub items: Vec<RenderItemSnapshot>,
    /// The frame's CPU clip geometry. Indices in
    /// [`RenderItemSnapshot::clip`] point into this.
    pub clips: ClipArena,
    pub core: Arc<Mutex<GuiRenderer>>,
}

/// The UI owns the reusable Scene; the backend owns GPU resources. Render
/// workers share this pair under one lock, serializing assembly and submission
/// while preserving the backend's resource cache across frames.
pub struct GuiRenderer {
    pub frame: crate::scene::Frame,
    pub backend: PlainRenderer,
    quad: MeshSource,
    clip: MaskSource,
}
impl GuiRenderer {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        Self::with_backend(PlainRenderer::new(device, queue))
    }

    pub(crate) fn with_backend(backend: PlainRenderer) -> Self {
        let mut desc = MaskDescriptor::fixed([1, 1], wgpu::TextureFormat::R8Unorm);
        desc.usages = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let clip = MaskSource::new(desc, |mut c| {
            let _pass = c.target.region.begin_render_pass(
                &mut c.gpu,
                render_interface::RegionRenderPassDescriptor {
                    load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                    ..Default::default()
                },
            )?;
            Ok(())
        })
        .with_output_layout(render_interface::PrepareOutputLayout::AnyRegion);
        Self {
            frame: crate::scene::Frame::default(),
            backend,
            quad: crate::scene::unit_quad(),
            clip,
        }
    }
    /// Invoke widget writers in paint order. The framework owns phase scheduling.
    /// Unused resource registrations remain optional retention hints.
    pub fn render_extracted(
        &mut self,
        items: &[RenderItemSnapshot],
        clips: &ClipArena,
        target: PlainTarget<'_>,
    ) -> Result<(), PlainError> {
        self.assemble(items, clips, target.logical_size)?;
        self.backend.render(&self.frame.scene, target)
    }
    /// Write Objects directly into one complete interface submission.
    /// Separate from GPU recording so construction costs can be measured directly.
    pub fn assemble(
        &mut self,
        items: &[RenderItemSnapshot],
        clips: &ClipArena,
        viewport: [f32; 2],
    ) -> Result<(), PlainError> {
        self.frame.begin();
        {
            let mut draw = self.frame.draw(Matrix4::identity(), None, 1.);
            draw.mesh(&self.quad);
            draw.mask(&self.clip);
        }
        for clip in clips.as_slice() {
            self.frame.scene.pixel_masks.push(PixelMask {
                mesh: self.quad.id(),
                texture: self.clip.id(),
                transform: clip.transform,
                parent: clip.parent.map(PixelMaskIndex),
            });
        }
        for item in items {
            let ctx = RenderCtx {
                transform: item.transform,
                viewport_size: viewport,
                size: item.size,
                focused: item.focused,
                focus_within: item.focus_within,
                hovered: item.hovered,
                active: item.active,
            };
            let mut draw =
                self.frame
                    .draw(item.transform, item.clip.map(PixelMaskIndex), item.opacity);
            (item.builder)(&ctx, &mut draw);
        }
        self.frame.finish().map_err(PlainError::Invalid)
    }
}

/// The size, in physical pixels, of the framebuffer this window's frames are
/// actually drawn into.
///
/// **Not `Window::inner_size()`**, which is what the OS says the window is
/// right now. The two disagree whenever the surface has not been reconfigured
/// since the window changed — and then layout, the renderer's normalise matrix
/// and the real attachment all disagree about how big the frame is. Deriving
/// both the layout extent and `RenderSnapshot::viewport_size` from *this*
/// makes that class of mismatch unobservable: whatever the surface is
/// configured to, the frame is laid out and normalised to exactly fill it.
///
/// Falls back to the window when the surface has no size yet — a surfaceless
/// headless window, or the web before the first `ResizeObserver` callback
/// lands, where the config is seeded `0x0` and dividing by it would poison
/// every coordinate with `inf`.
pub fn framebuffer_size(window: &matcha_window::window::Window) -> [f32; 2] {
    let config = window.surface().surface_config();
    if config.width != 0 && config.height != 0 {
        return [config.width as f32, config.height as f32];
    }
    let inner = window.inner_size();
    [inner[0] as f32, inner[1] as f32]
}

/// Collect a window root's drawable entities and the clips enclosing them, in
/// paint order. Captures each entity's revision and shared `RenderItem` builder
/// together with its `GlobalTransform`; the builder
/// is not invoked here.
///
/// Order comes from [`crate::traversal::walk`], the same walk picking uses, so
/// what is drawn on top is what a click lands on.
pub fn extract_items(world: &World, root_entity: Entity) -> ExtractedFrame {
    let mut out = ExtractedFrame::default();
    traversal::walk(world, root_entity, None, &mut |world, entity, clip| {
        Some(extract_one(world, entity, *clip, &mut out))
    });
    out
}

/// Record `entity` if it draws, and return the innermost clip its children
/// sit inside — which may be one `entity` itself declared.
fn extract_one(
    world: &World,
    entity: Entity,
    clip: Option<u32>,
    out: &mut ExtractedFrame,
) -> Option<u32> {
    // `LayoutOutput` is written by the same `arrange_child` call that writes
    // `GlobalTransform`, so both are present on every laid-out entity;
    // `[0.0, 0.0]` only for one carrying a hand-inserted transform.
    let transform = world.get::<GlobalTransform>(entity).map(|t| t.affine);
    let size = world
        .get::<LayoutOutput>(entity)
        .map(|l| l.size)
        .unwrap_or([0.0, 0.0]);

    // A `Clip` covers the declaring entity too, not only its descendants, so
    // it is opened before the entity's own item is pushed. Shared with picking
    // so both agree on which clips apply to what.
    let own_clip = crate::clip::descend(&mut out.clips, world, entity, clip);

    if let (Some(item), Some(transform)) = (world.get::<RenderItem>(entity), transform) {
        let opacity = world
            .get::<RenderOpacity>(entity)
            .map(|o| o.0)
            .unwrap_or(1.0);
        out.items.push(RenderItemSnapshot {
            entity,
            revision: item.revision,
            builder: item.builder.clone(),
            transform,
            size,
            opacity,
            focused: world.get::<Focused>(entity).is_some(),
            focus_within: world.get::<FocusWithin>(entity).is_some(),
            hovered: world.get::<Hovered>(entity).is_some(),
            active: world.get::<Active>(entity).is_some(),
            clip: own_clip,
        });
    }

    own_clip
}

/// Invoke each item's draw writer and present the frame. Shared by both
/// drivers; runs on the worker thread under [`ThreadDriver`].
pub fn build_and_present(snapshot: RenderSnapshot) {
    let RenderSnapshot {
        window_id,
        surface_texture,
        view,
        format,
        viewport_size,
        load_color,
        items,
        clips,
        core,
    } = snapshot;

    let mut renderer = core.lock();
    let region = match render_interface::TextureRegion::whole(&view, format) {
        Ok(region) => region,
        Err(error) => {
            log::error!("Invalid render target for window {window_id:?}: {error}");
            return;
        }
    };

    if let Err(e) = renderer.render_extracted(
        &items,
        &clips,
        PlainTarget {
            region,
            logical_size: viewport_size,
            clear: load_color,
            initial: None,
        },
    ) {
        log::error!("Plain renderer failed for window {window_id:?}: {e}");
        return;
    }

    surface_texture.present();
}

/// Consumes per-frame [`RenderSnapshot`]s. The main thread checks
/// [`is_busy`](RenderDriver::is_busy) before extracting a new frame, and calls
/// [`dispatch`](RenderDriver::dispatch) to hand one off.
pub trait RenderDriver: Send {
    /// Render (or enqueue) `snapshot`. May run synchronously or on a worker.
    fn dispatch(&mut self, snapshot: RenderSnapshot);

    /// `true` if `window`'s previous frame is still in flight, in which case the
    /// caller should coalesce (request a redraw and skip this frame).
    fn is_busy(&self, window: WindowId) -> bool;

    /// Block until `window`'s in-flight frame (if any) has finished presenting.
    /// Must be called before any `Surface::configure` (e.g. on resize) for that
    /// window: wgpu forbids reconfiguring a surface while a `SurfaceTexture`
    /// acquired from it — via `get_surface_texture` on the main thread, moved
    /// into a [`RenderSnapshot`] and only presented later, on the render thread
    /// — has not yet been presented/dropped. A no-op if the window has no
    /// render thread yet (nothing can be in flight).
    fn wait_idle(&self, window: WindowId);
}

/// Synchronous driver: builds and presents on the calling thread. Dispatch
/// returns after presentation, so there is no queued frame and it is never busy.
/// Used on the web, where spawning worker threads is unsupported.
#[derive(Default)]
pub struct InlineDriver;

impl RenderDriver for InlineDriver {
    fn dispatch(&mut self, snapshot: RenderSnapshot) {
        build_and_present(snapshot);
    }

    fn is_busy(&self, _window: WindowId) -> bool {
        false
    }

    fn wait_idle(&self, _window: WindowId) {}
}

/// Default worker-thread driver. Each window gets one thread
/// that owns nothing but the receiving end of a snapshot channel plus a shared
/// busy flag.
/// Native only; the web uses [InlineDriver].
#[cfg(not(web))]
#[derive(Default)]
pub struct ThreadDriver {
    threads: HashMap<WindowId, WindowThread>,
}

#[cfg(not(web))]
struct WindowThread {
    sender: mpsc::Sender<RenderSnapshot>,
    /// `true` between `dispatch` and the worker finishing that frame (i.e.
    /// presenting its `SurfaceTexture`). A `Mutex`+`Condvar` rather than a bare
    /// `AtomicBool` so [`Busy::wait_idle`] can block efficiently instead of
    /// spin-polling.
    busy: Arc<Busy>,
    _handle: JoinHandle<()>,
}

#[cfg(not(web))]
struct Busy {
    flag: Mutex<bool>,
    cvar: Condvar,
}

#[cfg(not(web))]
impl Busy {
    fn new() -> Self {
        Self {
            flag: Mutex::new(false),
            cvar: Condvar::new(),
        }
    }

    fn set(&self, value: bool) {
        let mut guard = self.flag.lock();
        *guard = value;
        if !value {
            self.cvar.notify_all();
        }
    }

    fn get(&self) -> bool {
        *self.flag.lock()
    }

    fn wait_idle(&self) {
        let mut guard = self.flag.lock();
        while *guard {
            self.cvar.wait(&mut guard);
        }
    }
}

#[cfg(not(web))]
impl RenderDriver for ThreadDriver {
    fn dispatch(&mut self, snapshot: RenderSnapshot) {
        let window_id = snapshot.window_id;
        let thread = self
            .threads
            .entry(window_id)
            .or_insert_with(|| WindowThread::spawn(window_id));

        thread.busy.set(true);
        if let Err(e) = thread.sender.send(snapshot) {
            thread.busy.set(false);
            log::error!("render thread for window {window_id:?} has gone away: {e}");
        }
    }

    fn is_busy(&self, window: WindowId) -> bool {
        self.threads
            .get(&window)
            .map(|t| t.busy.get())
            .unwrap_or(false)
    }

    fn wait_idle(&self, window: WindowId) {
        if let Some(t) = self.threads.get(&window) {
            t.busy.wait_idle();
        }
    }
}

#[cfg(not(web))]
impl WindowThread {
    fn spawn(window_id: WindowId) -> Self {
        let (sender, receiver) = mpsc::channel::<RenderSnapshot>();
        let busy = Arc::new(Busy::new());
        let busy_worker = busy.clone();

        let handle = std::thread::Builder::new()
            .name(format!("matcha render ({window_id:?})"))
            .spawn(move || {
                while let Ok(snapshot) = receiver.recv() {
                    build_and_present(snapshot);
                    busy_worker.set(false);
                }
            })
            .expect("OS refused to spawn a render thread");

        Self {
            sender,
            busy,
            _handle: handle,
        }
    }
}
