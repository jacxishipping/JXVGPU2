//! Minimal pointer wrappers used to share raw buffer regions with worker threads.
//!
//! SAFETY CONTRACT: callers must guarantee that every mutable region handed to a
//! worker is disjoint from every other worker's region, and that all pointers stay
//! valid until `parallel_for` returns (it unconditionally joins every chunk).

#[derive(Clone, Copy)]
pub(crate) struct SendConstPtr<T>(*const T);

// SAFETY: The wrapped pointer is only used for shared reads; the pointee must be
// `Sync`-accessible for the duration of the parallel region (caller contract).
unsafe impl<T> Send for SendConstPtr<T> {}
unsafe impl<T> Sync for SendConstPtr<T> {}

impl<T> SendConstPtr<T> {
    #[inline]
    pub(crate) fn new(ptr: *const T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) fn get(self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SendMutPtr<T>(*mut T);

// SAFETY: Callers partition the pointee into disjoint mutable regions per worker
// and join every chunk before returning (caller contract).
unsafe impl<T> Send for SendMutPtr<T> {}
unsafe impl<T> Sync for SendMutPtr<T> {}

impl<T> SendMutPtr<T> {
    #[inline]
    pub(crate) fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) fn get(self) -> *mut T {
        self.0
    }
}
