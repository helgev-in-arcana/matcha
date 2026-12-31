//! Pass results for [StandaloneUi](crate::StandaloneUi) and the application host.

pub(crate) mod input;
pub(crate) mod layout;
pub mod poll;
pub mod render;

use crate::arena::Id as NodeId;
use crate::context::Context;
use crate::env::FrameEnv;
use crate::metrics::{Bounds, Position};
use crate::provide::InheritedScope;
use crate::services::{PlatformState, SharedServices};
use crate::tree::node::UiNode;

/// Environment at a window's content root. All passes use the same snapshot.
/// Input retains the last successful presentation and refreshes only the time.
#[derive(Clone)]
pub(crate) struct WindowEnv {
    pub cameras: Option<std::sync::Arc<crate::layer::Cameras>>,
    pub scale: f64,
    pub layout_depth: f32,
    pub depth: crate::layer::DepthSettings,
    pub frame: FrameEnv,
    pub inherited: InheritedScope,
}

impl WindowEnv {
    pub fn standalone(
        frame: FrameEnv,
        depth: crate::layer::DepthSettings,
        settings: Option<&crate::layer::CameraSettings>,
    ) -> Self {
        Self {
            depth,
            cameras: crate::layer::Cameras::resolve(settings, frame.viewport_size, depth),
            ..frame.into()
        }
    }
    pub fn bounds(&self) -> Bounds {
        let [width, height] = self.frame.viewport_size;
        Bounds::new(width, height, self.layout_depth)
    }

    fn context<'a>(
        &'a self,
        platform: &'a PlatformState,
        services: &'a mut SharedServices,
    ) -> Context<'a> {
        Context::new(self.frame, Some(platform), services)
            .with_cameras(self.cameras.as_deref())
            .with_inherited(self.inherited.clone())
    }
}

impl From<FrameEnv> for WindowEnv {
    fn from(frame: FrameEnv) -> Self {
        Self {
            // Standalone hosts supply logical coordinates.
            scale: 1.0,
            cameras: None,
            layout_depth: 0.0,
            depth: Default::default(),
            frame,
            inherited: InheritedScope::empty(),
        }
    }
}

/// An independent visual subtree in window coordinates.
struct LayerRoot {
    node: NodeId,
    layer: crate::layer::Layer,
    source: crate::layer::Layer,
    anchor: Option<Position>,
    inherited: InheritedScope,
}

fn portal_roots<'a>(
    portal: &'a UiNode,
    source: crate::layer::Layer,
    anchor: Option<Position>,
    inherited: &'a InheritedScope,
) -> impl Iterator<Item = LayerRoot> + 'a {
    portal.child_ids().map(move |node| LayerRoot {
        node,
        layer: portal.detached_layer().expect("portal").into(),
        source,
        anchor,
        inherited: inherited.clone(),
    })
}
