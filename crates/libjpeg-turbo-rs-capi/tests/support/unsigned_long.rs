//! C's `unsigned long` as the TurboJPEG functions before version 3 take it
//! (P4-368): 32 bits on 64-bit Windows, and as wide as a pointer elsewhere.

#[cfg(windows)]
pub type ULong = std::ffi::c_ulong;
#[cfg(not(windows))]
pub type ULong = usize;
