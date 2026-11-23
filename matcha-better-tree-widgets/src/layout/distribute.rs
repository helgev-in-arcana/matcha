//! Pure main-axis flex distribution and line breaking for stacking containers.

/// One item's inputs for main-axis space distribution.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Item {
    /// Natural/preferred main-axis size before distribution.
    pub base: f32,
    /// Minimum main-axis size (declared `min-*` or min-content fallback).
    pub min: f32,
    /// Maximum main-axis size (`f32::INFINITY` when unbounded).
    pub max: f32,
    pub grow: f32,
    pub shrink: f32,
}

impl Item {
    /// Item that keeps `base` without growing or shrinking.
    pub fn fixed(base: f32) -> Self {
        Self {
            base,
            min: base,
            max: base,
            grow: 0.0,
            shrink: 0.0,
        }
    }
}

const EPSILON: f32 = 0.01;

/// Resolve each item's main-axis size to fit `available` according to `grow` / `shrink` weights.
pub fn distribute(items: &[Item], available: f32) -> Vec<f32> {
    let mut sizes: Vec<f32> = items
        .iter()
        .map(|i| i.base.clamp(i.min, i.max.max(i.min)))
        .collect();
    if !available.is_finite() {
        return sizes;
    }
    let mut frozen = vec![false; items.len()];

    for _ in 0..=items.len() {
        let used: f32 = sizes.iter().sum();
        let free = available - used;
        if free.abs() < EPSILON {
            break;
        }
        let growing = free > 0.0;

        let weight = |i: usize| {
            if growing {
                items[i].grow.max(0.0)
            } else {
                items[i].shrink.max(0.0) * items[i].base.max(0.0)
            }
        };

        let total: f32 = (0..items.len()).filter(|&i| !frozen[i]).map(weight).sum();
        if total <= 0.0 {
            break;
        }

        let mut froze_any = false;
        for i in 0..items.len() {
            if frozen[i] {
                continue;
            }
            let target = sizes[i] + free * weight(i) / total;
            let clamped = target.clamp(items[i].min, items[i].max.max(items[i].min));
            if (clamped - target).abs() >= EPSILON {
                frozen[i] = true;
                froze_any = true;
            }
            sizes[i] = clamped;
        }

        if !froze_any {
            break;
        }
    }

    sizes
}

/// Partition `bases` into consecutive slices fitting within `available`, accounting for `gap`.
/// Each line contains at least one item so an oversized item overflows cleanly on its own line.
pub fn split_lines(bases: &[f32], gap: f32, available: f32) -> Vec<std::ops::Range<usize>> {
    let mut lines = Vec::new();
    let mut start = 0;
    let mut used = 0.0;

    for (i, &base) in bases.iter().enumerate() {
        let with_gap = if i == start { base } else { used + gap + base };
        if i > start && with_gap > available {
            lines.push(start..i);
            start = i;
            used = base;
        } else {
            used = with_gap;
        }
    }
    if start < bases.len() {
        lines.push(start..bases.len());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flexible(base: f32, grow: f32, shrink: f32) -> Item {
        Item {
            base,
            min: 0.0,
            max: f32::INFINITY,
            grow,
            shrink,
        }
    }

    fn close(a: f32, b: f32) -> bool {
        (a - b).abs() < 0.05
    }

    #[test]
    fn nothing_flexes_without_weights() {
        let items = [Item::fixed(50.0), Item::fixed(30.0)];
        assert_eq!(distribute(&items, 500.0), vec![50.0, 30.0]);
    }

    #[test]
    fn single_grower_absorbs_leftover() {
        let items = [Item::fixed(50.0), flexible(30.0, 1.0, 1.0)];
        let sizes = distribute(&items, 200.0);
        assert_eq!(sizes[0], 50.0);
        assert!(close(sizes[1], 150.0), "{sizes:?}");
    }

    #[test]
    fn growers_split_proportionally() {
        let items = [flexible(0.0, 1.0, 1.0), flexible(0.0, 3.0, 1.0)];
        let sizes = distribute(&items, 400.0);
        assert!(
            close(sizes[0], 100.0) && close(sizes[1], 300.0),
            "{sizes:?}"
        );
    }

    #[test]
    fn capped_grower_redistributes_remainder() {
        let items = [
            Item {
                max: 80.0,
                ..flexible(0.0, 1.0, 1.0)
            },
            flexible(0.0, 1.0, 1.0),
        ];
        let sizes = distribute(&items, 400.0);
        assert!(close(sizes[0], 80.0), "{sizes:?}");
        assert!(close(sizes[1], 320.0), "{sizes:?}");
    }

    #[test]
    fn shrink_weights_by_base_size() {
        let items = [flexible(100.0, 0.0, 1.0), flexible(300.0, 0.0, 1.0)];
        let sizes = distribute(&items, 200.0);
        assert!(close(sizes[0], 50.0) && close(sizes[1], 150.0), "{sizes:?}");
    }

    #[test]
    fn zero_shrink_item_keeps_base_while_others_absorb_overflow() {
        let items = [flexible(100.0, 0.0, 0.0), flexible(300.0, 0.0, 1.0)];
        let sizes = distribute(&items, 300.0);
        assert!(
            close(sizes[0], 100.0) && close(sizes[1], 200.0),
            "{sizes:?}"
        );
    }

    #[test]
    fn shrinking_stops_at_min_bound() {
        let items = [
            Item {
                min: 90.0,
                ..flexible(100.0, 0.0, 1.0)
            },
            flexible(100.0, 0.0, 1.0),
        ];
        let sizes = distribute(&items, 100.0);
        assert!(close(sizes[0], 90.0), "{sizes:?}");
        assert!(close(sizes[1], 10.0), "{sizes:?}");
    }

    #[test]
    fn split_lines_breaks_on_gap_and_width_overflow() {
        assert_eq!(split_lines(&[50.0, 30.0], 10.0, 200.0), vec![0..2]);
        assert_eq!(
            split_lines(&[50.0, 50.0, 50.0], 0.0, 100.0),
            vec![0..2, 2..3]
        );
        assert_eq!(split_lines(&[50.0, 50.0], 10.0, 100.0), vec![0..1, 1..2]);
        assert_eq!(split_lines(&[300.0, 10.0], 0.0, 100.0), vec![0..1, 1..2]);
        assert_eq!(
            split_lines(&[], 10.0, 100.0),
            Vec::<std::ops::Range<usize>>::new()
        );
    }

    #[test]
    fn base_outside_bounds_is_clamped() {
        let items = [Item {
            base: 10.0,
            min: 40.0,
            max: 80.0,
            grow: 0.0,
            shrink: 0.0,
        }];
        assert_eq!(distribute(&items, 40.0), vec![40.0]);
    }
}
