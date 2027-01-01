//! Compare the visible, sorted object stream. Resource IDs identify immutable
//! content. Scene mask indices alone do not, so compare their complete chains.
use crate::compositor::{
    intersection,
    plan::{DrawOp, DrawPlan},
};
use render_interface::*;

type Rect = [u32; 4];

/// Work is bounded even for large scrolls or wholesale scene replacements.
const MAX_RECTS: usize = 12;

fn area([_, _, w, h]: Rect) -> u64 {
    u64::from(w) * u64::from(h)
}

fn enclosing(a: Rect, b: Rect) -> Rect {
    let x = a[0].min(b[0]);
    let y = a[1].min(b[1]);
    [
        x,
        y,
        (a[0] + a[2]).max(b[0] + b[2]) - x,
        (a[1] + a[3]).max(b[1] + b[3]) - y,
    ]
}

pub(crate) enum Damage {
    Full,
    // Disjoint. Replaying a translucent object twice in an overlap is incorrect.
    Regions(Vec<Rect>),
}

impl Damage {
    fn add(&mut self, mut rect: Rect, size: [u32; 2]) {
        let Self::Regions(regions) = self else { return };
        let mut i = 0;
        while i < regions.len() {
            let other = regions[i];
            let union = enclosing(rect, other);
            let sum = area(rect) + area(other);
            if area(intersection(rect, other)) > 0 || area(union) <= sum + sum / 8 {
                regions.swap_remove(i);
                rect = union;
                // The larger box can now overlap a previously skipped region.
                i = 0;
            } else {
                i += 1;
            }
        }
        let pixels = area(rect) + regions.iter().copied().map(area).sum::<u64>();
        if regions.len() >= MAX_RECTS || pixels * 2 >= u64::from(size[0]) * u64::from(size[1]) {
            *self = Self::Full;
        } else {
            regions.push(rect);
        }
    }
}

struct Entry {
    object: Object,
    scissor: Rect,
    // Moving across a depth clear can change visibility even at the same Z.
    depth_group: usize,
    camera: usize,
}

pub(crate) struct Picture {
    entries: Vec<Entry>,
    masks: Vec<PixelMask>,
}

impl Picture {
    /// Only single-phase, shared-source scenes reach this path.
    pub fn capture(scene: &Scene, plan: &DrawPlan) -> Self {
        let objects = scene
            .phases
            .first()
            .map_or(&[][..], |p| p.objects.as_slice());
        // Each object contributes at most one entry, even when replaying a
        // deep mask chain needs many more uniforms.
        let mut entries = Vec::with_capacity(plan.uniform_count.min(objects.len()));
        let mut depth_group = 0;
        let mut camera = 0;
        for op in plan.phases.iter().flatten() {
            match *op {
                DrawOp::Object { index, scissor, .. } => entries.push(Entry {
                    object: objects[index].clone(),
                    scissor,
                    depth_group,
                    camera,
                }),
                DrawOp::Camera(index) => camera = index,
                DrawOp::ClearDepth => depth_group += 1,
                _ => {}
            }
        }
        Self {
            entries,
            masks: scene.pixel_masks.clone(),
        }
    }

    pub fn damage(&self, previous: &Self, size: [u32; 2]) -> Damage {
        let mut unchanged = Vec::with_capacity(self.masks.len());
        for (new, old) in self.masks.iter().zip(&previous.masks) {
            unchanged.push(
                new.mesh == old.mesh
                    && new.texture == old.texture
                    && new.transform == old.transform
                    && new.parent == old.parent
                    && new.parent.is_none_or(|id| unchanged[id.0 as usize]),
            );
        }
        let same = |a: &Entry, b: &Entry| {
            let (p, q) = (&a.object, &b.object);
            a.depth_group == b.depth_group
                && a.camera == b.camera
                && a.scissor == b.scissor
                && p.mesh == q.mesh
                && p.texture == q.texture
                && p.transform == q.transform
                && p.opacity == q.opacity
                && p.render_mode == q.render_mode
                && p.mask == q.mask
                && p.mask.is_none_or(|id| unchanged[id.0 as usize])
        };
        let mut damage = Damage::Regions(Vec::new());
        let (mut a, mut b) = (&self.entries[..], &previous.entries[..]);
        if a.len() != b.len() {
            // Keep insertion and deletion local without a general sequence diff.
            let prefix = a.iter().zip(b).take_while(|(x, y)| same(x, y)).count();
            a = &a[prefix..];
            b = &b[prefix..];
            let suffix = a
                .iter()
                .rev()
                .zip(b.iter().rev())
                .take_while(|(x, y)| same(x, y))
                .count();
            for entry in a[..a.len() - suffix].iter().chain(&b[..b.len() - suffix]) {
                damage.add(entry.scissor, size);
                if matches!(damage, Damage::Full) {
                    break;
                }
            }
        } else {
            for (new, old) in a.iter().zip(b) {
                if !same(new, old) {
                    damage.add(old.scissor, size);
                    damage.add(new.scissor, size);
                    if matches!(damage, Damage::Full) {
                        break;
                    }
                }
            }
        }
        damage
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merging_rechecks_prior_rectangles_and_bounds_work() {
        let mut d = Damage::Regions(Vec::new());
        for r in [[0, 0, 3, 3], [0, 6, 8, 2], [6, 0, 2, 8]] {
            d.add(r, [100, 100]);
        }
        assert!(matches!(d, Damage::Regions(ref r) if r == &[[0,0,8,8]]));
        d.add([0, 0, 100, 50], [100, 100]);
        assert!(matches!(d, Damage::Full));
        let mut d = Damage::Regions(Vec::new());
        for x in 0..=MAX_RECTS as u32 {
            d.add([x * 3, 0, 1, 1], [100, 100]);
        }
        assert!(matches!(d, Damage::Full));
    }
}
