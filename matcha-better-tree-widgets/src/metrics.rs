//! Layout geometry, sizing descriptors, and spatial alignment types.
//!
//! Separating sanitization, length negotiation, and axis/inset projections from
//! widget state keeps layout math pure, total over malformed floats, and independent
//! of tree mutation mechanics.

mod geometry;
mod length;
mod space;

pub use geometry::{
    AxisMeasured, loosen_xy, sanitize_bounds, sanitize_finite, sanitize_limit, sanitize_measured,
    sanitize_non_negative, sanitize_range,
};
pub(crate) use geometry::{
    has_positive_xy, measure_flexible_viewport, measure_viewport, rect_hit_test,
};
pub use length::Length;
pub(crate) use space::deflate_range;
pub use space::{
    Alignment, Axis, Axis3, AxisAlign, Distribution, EdgeInsets, ItemAlign, MainDistribution,
};
// Keep existing builders and variant imports source compatible.
pub use space::{Distribution as MainAlign, ItemAlign as CrossAlign};

#[cfg(test)]
mod tests {
    use super::*;
    use matcha_better_tree::metrics::{Bounds, Constraints, Measured};

    #[test]
    fn viewport_helpers_share_preferred_size_but_accept_different_ranges() {
        let inf = Constraints::UNBOUNDED;
        let offer = Constraints::new([2.0, 50.0], [3.0, inf], [4.0, f32::NAN]);
        let preferred = Bounds::new(50.0, 3.0, 4.0);
        assert_eq!(
            measure_viewport(offer),
            Measured::new(
                Bounds::new(2.0, 3.0, 4.0),
                preferred,
                Bounds::new(50.0, inf, 4.0)
            )
        );
        assert_eq!(
            measure_flexible_viewport(offer),
            Measured::new(Bounds::default(), preferred, Bounds::new(inf, inf, inf))
        );
    }

    #[test]
    fn sanitize_helpers_handle_nan_negative_and_infinities() {
        let neg_zero = sanitize_finite(-0.0, 9.0);
        assert_eq!(neg_zero, 0.0);
        assert!(neg_zero.is_sign_positive());
        assert_eq!(sanitize_finite(0.0, 9.0), 0.0);
        assert_eq!(sanitize_finite(-12.5, 9.0), -12.5);
        assert_eq!(sanitize_finite(42.5, 9.0), 42.5);
        assert_eq!(sanitize_finite(f32::NAN, 9.0), 9.0);
        assert_eq!(sanitize_finite(f32::INFINITY, 9.0), 9.0);
        assert_eq!(sanitize_finite(f32::NEG_INFINITY, 9.0), 9.0);

        assert_eq!(sanitize_non_negative(12.5), 12.5);
        assert_eq!(sanitize_non_negative(0.0), 0.0);
        assert_eq!(sanitize_non_negative(-0.0), 0.0);
        assert_eq!(sanitize_non_negative(-5.0), 0.0);
        assert_eq!(sanitize_non_negative(f32::NAN), 0.0);
        assert_eq!(sanitize_non_negative(f32::INFINITY), 0.0);
        assert_eq!(sanitize_non_negative(f32::NEG_INFINITY), 0.0);

        assert_eq!(sanitize_limit(12.5), 12.5);
        assert_eq!(sanitize_limit(-5.0), 0.0);
        assert_eq!(sanitize_limit(f32::NAN), 0.0);
        assert_eq!(sanitize_limit(f32::NEG_INFINITY), 0.0);
        assert_eq!(sanitize_limit(Constraints::UNBOUNDED), Constraints::UNBOUNDED);

        assert_eq!(sanitize_range([f32::INFINITY, 100.0]), [0.0, 100.0]);
        assert_eq!(sanitize_range([200.0, 100.0]), [200.0, 200.0]);
        assert_eq!(sanitize_range([f32::NAN, -5.0]), [0.0, 0.0]);
        assert_eq!(
            sanitize_range([10.0, Constraints::UNBOUNDED]),
            [10.0, Constraints::UNBOUNDED]
        );
    }

    #[test]
    fn axis_measured_and_sanitize_measured_enforce_invariants() {
        let exact = AxisMeasured::exact(42.0);
        assert_eq!(exact, AxisMeasured::new(42.0, 42.0, 42.0));
        assert_eq!(AxisMeasured::exact(-10.0), AxisMeasured::exact(0.0));
        assert_eq!(AxisMeasured::exact(f32::NAN), AxisMeasured::exact(0.0));

        let sanitized = AxisMeasured::sanitized(50.0, 20.0, 10.0);
        assert_eq!(sanitized, AxisMeasured::new(50.0, 50.0, 50.0));

        let unbounded = AxisMeasured::sanitized(10.0, f32::INFINITY, Constraints::UNBOUNDED);
        assert_eq!(
            unbounded,
            AxisMeasured::new(10.0, 10.0, Constraints::UNBOUNDED)
        );

        let m = sanitize_measured(
            Bounds::new(100.0, -5.0, f32::NAN),
            Bounds::new(50.0, 20.0, 10.0),
            Bounds::new(30.0, Constraints::UNBOUNDED, 5.0),
        );
        assert_eq!(m.min, Bounds::new(100.0, 0.0, 0.0));
        assert_eq!(m.preferred, Bounds::new(100.0, 20.0, 10.0));
        assert_eq!(m.max, Bounds::new(100.0, Constraints::UNBOUNDED, 10.0));

        assert_eq!(
            sanitize_bounds(Bounds::new(-1.0, f32::NAN, 7.0)),
            Bounds::new(0.0, 0.0, 7.0)
        );
    }

    #[test]
    fn loosen_xy_relaxes_xy_min_and_preserves_z() {
        let c = Constraints::new([20.0, 200.0], [30.0, f32::NAN], [5.0, 15.0]);
        assert_eq!(
            loosen_xy(c),
            Constraints::new([0.0, 200.0], [0.0, 0.0], [5.0, 15.0])
        );

        let unbounded = Constraints::new([10.0, Constraints::UNBOUNDED], [0.0, -4.0], [1.0, 2.0]);
        assert_eq!(
            loosen_xy(unbounded),
            Constraints::new([0.0, Constraints::UNBOUNDED], [0.0, 0.0], [1.0, 2.0])
        );
    }

    #[test]
    fn length_child_constraint_and_non_clamping_resolve() {
        let child = AxisMeasured::new(20.0, 40.0, 80.0);

        // Fit passes sanitized incoming and adopts sanitized child measurement.
        assert_eq!(Length::Fit.child_constraint([10.0, 100.0]), [10.0, 100.0]);
        assert_eq!(
            Length::Fit.child_constraint([-5.0, Constraints::UNBOUNDED]),
            [0.0, Constraints::UNBOUNDED]
        );
        assert_eq!(
            Length::Fit.child_constraint([Constraints::UNBOUNDED, 100.0]),
            [0.0, 100.0]
        );
        assert_eq!(Length::Fit.child_constraint([200.0, 100.0]), [200.0, 200.0]);
        assert_eq!(Length::Fit.resolve([10.0, 100.0], child), child);
        assert_eq!(
            Length::Fit.resolve(
                [10.0, 100.0],
                AxisMeasured {
                    min: f32::NAN,
                    preferred: 50.0,
                    max: 20.0,
                }
            ),
            AxisMeasured::new(0.0, 50.0, 50.0)
        );

        // Px is non-clamping: does not clamp to incoming max.
        let fixed = Length::px(150.0);
        assert_eq!(fixed.child_constraint([0.0, 100.0]), [150.0, 150.0]);
        assert_eq!(
            fixed.resolve([0.0, 100.0], child),
            AxisMeasured::exact(150.0)
        );
        assert_eq!(Length::px(f32::NAN), Length::Px(0.0));
        assert_eq!(Length::Px(-10.0).child_constraint([0.0, 100.0]), [0.0, 0.0]);

        // Fraction with finite incoming max.
        let half = Length::fraction(0.5);
        assert_eq!(half.child_constraint([20.0, 120.0]), [0.0, 60.0]);
        assert_eq!(
            half.resolve([20.0, 120.0], child),
            AxisMeasured::new(20.0, 60.0, Constraints::UNBOUNDED)
        );

        // Fraction clamps min down to target when child.min > target.
        let tight_child = AxisMeasured::new(90.0, 90.0, 90.0);
        assert_eq!(
            half.resolve([0.0, 100.0], tight_child),
            AxisMeasured::new(50.0, 50.0, Constraints::UNBOUNDED)
        );

        // Fraction with NaN child.min must resolve min to 0.0, not target (IEEE 754 NaN.min(target) == target).
        assert_eq!(
            Length::Fraction(0.5).resolve(
                [0.0, 100.0],
                AxisMeasured {
                    min: f32::NAN,
                    preferred: 10.0,
                    max: 20.0,
                }
            ),
            AxisMeasured::new(0.0, 50.0, Constraints::UNBOUNDED)
        );

        // Fraction under UNBOUNDED falls back to child min/preferred with UNBOUNDED max.
        assert_eq!(
            Length::FULL.child_constraint([10.0, Constraints::UNBOUNDED]),
            [0.0, Constraints::UNBOUNDED]
        );
        assert_eq!(
            Length::FULL.resolve([10.0, Constraints::UNBOUNDED], child),
            AxisMeasured::new(20.0, 40.0, Constraints::UNBOUNDED)
        );
    }

    #[test]
    fn axis_projections_roundtrip() {
        let b = Bounds::new(10.0, 20.0, 3.0);
        assert_eq!(Axis::Horizontal.cross(), Axis::Vertical);
        assert_eq!(Axis::Vertical.cross(), Axis::Horizontal);

        assert_eq!(Axis::Horizontal.main_of(b), 10.0);
        assert_eq!(Axis::Horizontal.cross_of(b), 20.0);
        assert_eq!(Axis::Horizontal.bounds(10.0, 20.0, 3.0), b);

        assert_eq!(Axis::Vertical.main_of(b), 20.0);
        assert_eq!(Axis::Vertical.cross_of(b), 10.0);
        assert_eq!(Axis::Vertical.bounds(20.0, 10.0, 3.0), b);

        let c = Constraints::new([1.0, 2.0], [3.0, 4.0], [5.0, 6.0]);
        assert_eq!(Axis::Horizontal.main_range(c), [1.0, 2.0]);
        assert_eq!(Axis::Horizontal.cross_range(c), [3.0, 4.0]);
        assert_eq!(Axis::Vertical.main_range(c), [3.0, 4.0]);
        assert_eq!(Axis::Vertical.cross_range(c), [1.0, 2.0]);
        assert_eq!(Axis::Vertical.constraints([3.0, 4.0], [1.0, 2.0], [5.0, 6.0]), c);

        let m = Measured::new(
            Bounds::new(1.0, 2.0, 3.0),
            Bounds::new(4.0, 5.0, 6.0),
            Bounds::new(7.0, 8.0, 9.0),
        );
        let main_v = Axis::Vertical.main_measured(m);
        let cross_v = Axis::Vertical.cross_measured(m);
        assert_eq!(main_v, AxisMeasured::new(2.0, 5.0, 8.0));
        assert_eq!(cross_v, AxisMeasured::new(1.0, 4.0, 7.0));
        assert_eq!(
            Axis::Vertical.measured(main_v, cross_v, AxisMeasured::new(3.0, 6.0, 9.0)),
            m
        );
    }

    #[test]
    fn edge_insets_deflate_and_inflate() {
        let pad = EdgeInsets::only(5.0, 10.0, 15.0, 20.0);
        assert_eq!(pad.top(), 5.0);
        assert_eq!(pad.right(), 10.0);
        assert_eq!(pad.bottom(), 15.0);
        assert_eq!(pad.left(), 20.0);
        assert_eq!(pad.horizontal(), 30.0);
        assert_eq!(pad.vertical(), 20.0);

        assert_eq!(EdgeInsets::all(-2.0), EdgeInsets::ZERO);
        assert_eq!(
            EdgeInsets::symmetric(f32::NAN, 8.0),
            EdgeInsets::only(8.0, 0.0, 8.0, 0.0)
        );

        let c = Constraints::new([40.0, 100.0], [10.0, Constraints::UNBOUNDED], [2.0, 8.0]);
        assert_eq!(
            pad.deflate_constraints(c),
            Constraints::new([10.0, 70.0], [0.0, Constraints::UNBOUNDED], [2.0, 8.0])
        );

        let small = Constraints::new([10.0, 20.0], [5.0, 10.0], [1.0, 1.0]);
        assert_eq!(
            pad.deflate_constraints(small),
            Constraints::new([0.0, 0.0], [0.0, 0.0], [1.0, 1.0])
        );

        let unbounded_lo = Constraints::new(
            [Constraints::UNBOUNDED, Constraints::UNBOUNDED],
            [Constraints::UNBOUNDED, Constraints::UNBOUNDED],
            [0.0, 1.0],
        );
        assert_eq!(
            pad.deflate_constraints(unbounded_lo),
            Constraints::new(
                [0.0, Constraints::UNBOUNDED],
                [0.0, Constraints::UNBOUNDED],
                [0.0, 1.0],
            )
        );

        let m = Measured::new(
            Bounds::new(10.0, 20.0, 1.0),
            Bounds::new(30.0, 40.0, 2.0),
            Bounds::new(50.0, Constraints::UNBOUNDED, 3.0),
        );
        let inflated = pad.inflate_measured(m);
        assert_eq!(inflated.min, Bounds::new(40.0, 40.0, 1.0));
        assert_eq!(inflated.preferred, Bounds::new(60.0, 60.0, 2.0));
        assert_eq!(inflated.max, Bounds::new(80.0, Constraints::UNBOUNDED, 3.0));

        assert_eq!(
            pad.deflate_bounds(Bounds::new(100.0, 10.0, 4.0)),
            Bounds::new(70.0, 0.0, 4.0)
        );
        assert_eq!(
            pad.deflate_bounds(Bounds::new(100.0, 30.0, f32::NAN)),
            Bounds::new(70.0, 10.0, 0.0)
        );
        assert_eq!(
            pad.deflate_bounds(Bounds::new(100.0, 30.0, -5.0)),
            Bounds::new(70.0, 10.0, 0.0)
        );
    }

    #[test]
    fn axis_align_and_alignment_offsets() {
        assert_eq!(AxisAlign::START.value(), 0.0);
        assert_eq!(AxisAlign::CENTER.value(), 0.5);
        assert_eq!(AxisAlign::END.value(), 1.0);
        assert_eq!(AxisAlign::fraction(-0.5).value(), 0.0);
        assert_eq!(AxisAlign::fraction(1.5).value(), 1.0);
        assert_eq!(AxisAlign::fraction(f32::NAN).value(), 0.0);
        assert_eq!(AxisAlign::fraction(0.25).value(), 0.25);

        let container = Bounds::xy(100.0, 80.0);
        let child = Bounds::xy(40.0, 20.0);
        assert_eq!(Alignment::TOP_LEFT.offset(container, child), [0.0, 0.0]);
        assert_eq!(Alignment::CENTER.offset(container, child), [30.0, 30.0]);
        assert_eq!(Alignment::BOTTOM_RIGHT.offset(container, child), [60.0, 60.0]);

        // Overflow child centers negatively.
        assert_eq!(
            Alignment::CENTER.offset(Bounds::xy(100.0, 100.0), Bounds::xy(120.0, 80.0)),
            [-10.0, 10.0]
        );
    }

    #[test]
    fn main_align_distribute_handles_zero_one_normal_and_overflow() {
        // Count == 0
        for align in [
            MainAlign::Start,
            MainAlign::Center,
            MainAlign::End,
            MainAlign::SpaceBetween,
            MainAlign::SpaceAround,
            MainAlign::SpaceEvenly,
        ] {
            assert_eq!(
                align.distribute(100.0, 0.0, 0, 10.0),
                MainDistribution {
                    start_offset: 0.0,
                    gap: 0.0
                }
            );
        }

        // Count == 1 (free = 60)
        assert_eq!(
            MainAlign::Start.distribute(100.0, 40.0, 1, 10.0),
            MainDistribution {
                start_offset: 0.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::Center.distribute(100.0, 40.0, 1, 10.0),
            MainDistribution {
                start_offset: 30.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::End.distribute(100.0, 40.0, 1, 10.0),
            MainDistribution {
                start_offset: 60.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::SpaceBetween.distribute(100.0, 40.0, 1, 10.0),
            MainDistribution {
                start_offset: 0.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::SpaceAround.distribute(100.0, 40.0, 1, 10.0),
            MainDistribution {
                start_offset: 30.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::SpaceEvenly.distribute(100.0, 40.0, 1, 10.0),
            MainDistribution {
                start_offset: 30.0,
                gap: 10.0
            }
        );

        // Normal: available=100, total_children=40, count=2, gap=10 -> used=50, free=50
        assert_eq!(
            MainAlign::Center.distribute(100.0, 40.0, 2, 10.0),
            MainDistribution {
                start_offset: 25.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::End.distribute(100.0, 40.0, 2, 10.0),
            MainDistribution {
                start_offset: 50.0,
                gap: 10.0
            }
        );
        assert_eq!(
            MainAlign::SpaceBetween.distribute(100.0, 40.0, 2, 10.0),
            MainDistribution {
                start_offset: 0.0,
                gap: 60.0
            }
        );
        assert_eq!(
            MainAlign::SpaceAround.distribute(100.0, 40.0, 2, 0.0),
            MainDistribution {
                start_offset: 15.0,
                gap: 30.0
            }
        );
        assert_eq!(
            MainAlign::SpaceEvenly.distribute(100.0, 40.0, 2, 0.0),
            MainDistribution {
                start_offset: 20.0,
                gap: 20.0
            }
        );

        // Overflow: available=50, total_children=80, count=3, gap=5 -> used=90, free=-40
        assert_eq!(
            MainAlign::Center.distribute(50.0, 80.0, 3, 5.0),
            MainDistribution {
                start_offset: -20.0,
                gap: 5.0
            }
        );
        assert_eq!(
            MainAlign::End.distribute(50.0, 80.0, 3, 5.0),
            MainDistribution {
                start_offset: -40.0,
                gap: 5.0
            }
        );
        for space_align in [
            MainAlign::SpaceBetween,
            MainAlign::SpaceAround,
            MainAlign::SpaceEvenly,
        ] {
            assert_eq!(
                space_align.distribute(50.0, 80.0, 3, 5.0),
                MainDistribution {
                    start_offset: 0.0,
                    gap: 5.0
                }
            );
        }
    }
}
