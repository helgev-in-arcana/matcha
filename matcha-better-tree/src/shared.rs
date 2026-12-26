//! Platform-appropriate shared pointer aliases (`Arc`/`Weak` on native, `Rc`/`Weak` on Web).

#[cfg(web)]
pub(crate) use std::rc::{Rc as Shared, Weak};
#[cfg(not(web))]
pub(crate) use std::sync::{Arc as Shared, Weak};
