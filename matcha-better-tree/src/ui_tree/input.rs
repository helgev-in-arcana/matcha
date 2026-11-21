//! Hit-testing and preview/bubble mouse input dispatch.

use matcha_window::event::device_event::{DeviceEvent, DeviceEventData};

use super::context::Context;
use super::env::FrameEnv;
use super::widget::{InputPropagation, InputResult, UpdateResult};
use super::{NodeId, Services, UiTree};
use crate::metrics::Point;
use crate::services::{PlatformState, SharedServices};

impl UiTree {
    /// Dispatch a viewport-coordinate mouse event through the hit target's ancestor path.
    /// Layout must be current. Focus/capture and non-mouse delivery are separate routes.
    pub fn input(
        &mut self,
        event: &DeviceEvent,
        env: FrameEnv,
        services: &mut Services,
    ) -> InputResult {
        let Some(root) = self.root else {
            return InputResult::default();
        };
        let (platform, shared) = services.parts_mut();
        self.input_subtree(root, event, env, platform, shared)
    }

    pub(crate) fn input_subtree(
        &mut self,
        root: NodeId,
        event: &DeviceEvent,
        env: FrameEnv,
        platform: &mut PlatformState,
        services: &mut SharedServices,
    ) -> InputResult {
        if !matches!(event.event(), DeviceEventData::MouseInput { .. }) {
            return InputResult::default();
        }

        let Some([x, y]) = event.mouse_position() else {
            return InputResult::default();
        };
        let mut ctx = Context::new(env, platform, services);
        let Some(target) = self.hit_test(root, Point { x, y, z: 0.0 }, &mut ctx) else {
            return InputResult::default();
        };

        // Snapshot the selected path and each node's local event before any callback runs.
        let mut ids = Vec::new();
        let mut current = Some(target);
        while let Some(id) = current {
            let node = self
                .node_ref(id)
                .expect("hit target and ancestors are live");
            ids.push(id);
            current = if id == root { None } else { node.parent() };
        }
        ids.reverse();
        let mut local_event = event.clone();
        let path: Vec<_> = ids
            .into_iter()
            .map(|id| {
                let placement = self
                    .node_ref(id)
                    .expect("hit path contains live nodes")
                    .placement()
                    .expect("hit path contains placed nodes");
                local_event = local_event.transform(placement.affine());
                (id, placement.bounds(), local_event.clone())
            })
            .collect();

        let mut result = InputResult::default();
        let mut deepest_changed: Option<usize> = None;
        let preview = (0..path.len()).map(|index| (index, true));
        let bubble = (0..path.len()).rev().map(|index| (index, false));
        for (index, is_preview) in preview.chain(bubble) {
            let (id, bounds, event) = &path[index];
            let widget = self
                .node_ref_mut(*id)
                .expect("input callbacks cannot remove nodes")
                .body_mut();
            let response = if is_preview {
                widget.preview_input(*bounds, event, &mut ctx)
            } else {
                widget.input(*bounds, event, &mut ctx)
            };
            result.update |= response.update;
            if response.update.contains(UpdateResult::RENDER) {
                self.invalidate_node(*id, UpdateResult::RENDER);
            }
            if response.update.contains(UpdateResult::LAYOUT) {
                deepest_changed = Some(deepest_changed.map_or(index, |old| old.max(index)));
            }
            if response.propagation == InputPropagation::Stop {
                result.propagation = InputPropagation::Stop;
                break;
            }
        }

        // All layout requests lie on the hit path, so the deepest one covers them all,
        // including ancestors whose input callback was skipped by Stop.
        if let Some(last) = deepest_changed {
            self.invalidate_node(path[last].0, UpdateResult::LAYOUT);
        }
        result
    }

    /// Reverse paint order: last declared child's subtree first, then this widget itself.
    /// Assumes parent content is behind children. There is no implicit clipping to parent bounds;
    /// explicit render-mask/clip policy will need to be shared with rendering when it is added.
    pub(super) fn hit_test(&self, id: NodeId, point: Point, ctx: &mut Context) -> Option<NodeId> {
        let node = self.node_ref(id)?;
        // Retiring widgets still paint, but the entire subtree stops receiving new input.
        if !node.is_active() || node.is_window() {
            return None;
        }
        let mut scoped = ctx.unobserved();
        let placement = node.placement()?;
        let point = placement.local_point(point)?;

        for child in node.child_ids().rev() {
            if let Some(target) = self.hit_test(child, point, &mut scoped) {
                return Some(target);
            }
        }
        node.body()
            .is_inside(placement.bounds(), point, &mut scoped)
            .then_some(id)
    }
}
