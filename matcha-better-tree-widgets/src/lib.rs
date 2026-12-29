//! Proposal-based layout and standard widget primitives built on `matcha-better-tree`.
//!
//! Unlike clamping layout models where parents force bounds onto children during
//! measurement, widgets here exchange [`Measured`](matcha_better_tree::metrics::Measured)
//! size ranges (`min <= preferred <= max`) so containers can negotiate space cleanly
//! before committing final placement transforms.

// Standard views store an optional sibling key and diagnostic label. Keep
// method names explicit at each call site, including the with_* builders.
macro_rules! view_builders {
    ($key:ident, $label:ident) => {
        /// Assigns an explicit sibling reconciliation key.
        #[must_use]
        pub fn $key(mut self, key: u64) -> Self {
            self.key = Some(key);
            self
        }

        /// Assigns a diagnostic label for this node.
        #[must_use]
        pub fn $label(mut self, label: impl Into<String>) -> Self {
            self.label = Some(label.into());
            self
        }
    };
}

macro_rules! view_metadata {
    () => {
        fn label(&self) -> Option<&str> {
            self.label.as_deref()
        }

        fn key(&self) -> Option<u64> {
            self.key
        }
    };
}

pub mod control;
pub mod function;
pub mod layout;
pub mod metrics;
pub mod model;
pub mod prelude;

#[cfg(test)]
mod test_support;
