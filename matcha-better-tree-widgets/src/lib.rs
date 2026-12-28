//! Proposal-based layout and standard widget primitives built on `matcha-better-tree`.
//!
//! Unlike clamping layout models where parents force bounds onto children during
//! measurement, widgets here exchange [`Measured`](matcha_better_tree::metrics::Measured)
//! size ranges (`min <= preferred <= max`) so containers can negotiate space cleanly
//! before committing final placement transforms.

pub mod control;
pub mod function;
pub mod layout;
pub mod metrics;
pub mod model;
pub mod prelude;

#[cfg(test)]
mod test_support;
