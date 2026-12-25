// Defines the `web` cfg alias used throughout the crate.
// Kept in sync with `[target.'cfg(...)']` in Cargo.toml.
#[allow(semicolon_in_expressions_from_non_local_macros)]
fn main() {
    cfg_aliases::cfg_aliases! {
        web: { all(target_arch = "wasm32", target_os = "unknown") },
    }
}
