//! On-wire shared-memory layout structs, feature/state constants, and geometry calculation
//! for Helios SHM rings, Bulk Data Arena, and HPRS zero-copy present IPC.

mod constants;
mod geometry;
mod superblock;
mod wire;

pub use constants::*;
pub use geometry::*;
pub use superblock::*;
pub use wire::*;
