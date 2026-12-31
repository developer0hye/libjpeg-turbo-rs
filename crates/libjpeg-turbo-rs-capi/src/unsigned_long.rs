//! C's `unsigned long`, the type of every size in the TurboJPEG functions
//! before version 3.
//!
//! On 64-bit Windows it has 32 bits, and everywhere else it is as wide as a
//! pointer. The functions took `usize` for it on every platform, so on Windows
//! they wrote eight bytes to a variable of four (P4-368). Where both are equally
//! wide the type is still `usize`, and Rust code that calls the functions
//! compiles as before.

#[cfg(windows)]
pub(crate) type ULong = std::ffi::c_ulong;
#[cfg(not(windows))]
pub(crate) type ULong = usize;

/// `size`, unless `unsigned long` cannot hold it.
#[cfg(windows)]
pub(crate) fn checked(size: usize) -> Option<ULong> {
    ULong::try_from(size).ok()
}
#[cfg(not(windows))]
pub(crate) fn checked(size: usize) -> Option<ULong> {
    Some(size)
}

/// `size` as the size functions return it. `(unsigned long)-1` stands for 0,
/// their error, and for a size that the type cannot hold (`turbojpeg.c:982-985`,
/// `:1003`).
pub(crate) fn or_error(size: usize) -> ULong {
    match size {
        0 => ULong::MAX,
        _ => checked(size).unwrap_or(ULong::MAX),
    }
}
