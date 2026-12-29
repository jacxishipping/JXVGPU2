use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::ptr::NonNull;

use jxvgpu_core::{JxError, JxResult};

/// Default alignment (64 bytes = cache line & AVX-512 vector width).
pub const DEFAULT_ALIGNMENT_BYTES: usize = 64;
/// Page alignment (4096 bytes) for large tensor buffers (>= 1 MiB).
pub const PAGE_ALIGNMENT_BYTES: usize = 4096;
/// Threshold at which allocations automatically upgrade to page alignment.
pub const LARGE_BUFFER_THRESHOLD_BYTES: usize = 1024 * 1024;

/// Low-level RAII block of aligned host System RAM.
#[derive(Debug)]
pub struct AlignedBlock {
    ptr: NonNull<u8>,
    layout: Layout,
    requested_bytes: usize,
}

// SAFETY: `AlignedBlock` uniquely owns its heap allocation and exposes synchronized access through higher layers.
unsafe impl Send for AlignedBlock {}
unsafe impl Sync for AlignedBlock {}

impl AlignedBlock {
    /// Allocates a zero-initialized block of host System RAM with the specified alignment.
    pub fn allocate(requested_bytes: usize, alignment: usize) -> JxResult<Self> {
        Self::allocate_with_numa(requested_bytes, alignment, None)
    }

    /// Allocates like [`AlignedBlock::allocate`] and, when `numa_node` is set, binds the
    /// fresh pages to that NUMA node so first-touch faults are served locally.
    ///
    /// Binding is implemented on Linux via `mbind(MPOL_BIND)`. It requires a page-aligned
    /// allocation (alignment >= 4096, which large buffers get automatically); other
    /// platforms fall back to a plain allocation.
    pub fn allocate_with_numa(
        requested_bytes: usize,
        alignment: usize,
        numa_node: Option<usize>,
    ) -> JxResult<Self> {
        if requested_bytes == 0 {
            return Err(JxError::InvalidArgument(
                "cannot allocate a 0-byte device buffer".to_string(),
            ));
        }
        if !alignment.is_power_of_two() || alignment < DEFAULT_ALIGNMENT_BYTES {
            return Err(JxError::InvalidArgument(format!(
                "alignment ({alignment}) must be a power of two >= {DEFAULT_ALIGNMENT_BYTES}"
            )));
        }

        // Round capacity up to a multiple of alignment for SIMD tail safety.
        let capacity = requested_bytes
            .checked_add(alignment - 1)
            .map(|v| v & !(alignment - 1))
            .ok_or_else(|| {
                JxError::InvalidArgument("buffer size overflow during alignment rounding".into())
            })?;

        let layout = Layout::from_size_align(capacity, alignment).map_err(|e| {
            JxError::InvalidArgument(format!(
                "invalid memory layout ({capacity}, {alignment}): {e}"
            ))
        })?;

        // SAFETY: `layout.size() > 0` is guaranteed since `requested_bytes > 0`.
        let raw = unsafe { alloc_zeroed(layout) };
        let ptr = NonNull::new(raw).ok_or(JxError::OutOfMemory {
            requested_bytes: capacity as u64,
            available_bytes: 0,
        })?;

        debug_assert_eq!((ptr.as_ptr() as usize) % alignment, 0);

        if let Some(node) = numa_node {
            if let Err(err) = bind_to_numa_node(ptr.as_ptr(), capacity, node) {
                // SAFETY: `ptr`/`layout` came from the allocation above and nothing else owns it.
                unsafe { dealloc(ptr.as_ptr(), layout) };
                return Err(err);
            }
        }

        Ok(Self {
            ptr,
            layout,
            requested_bytes,
        })
    }

    /// Updates the logical requested size when a pooled block is reused.
    pub(crate) fn set_requested_bytes(&mut self, requested_bytes: usize) {
        debug_assert!(requested_bytes <= self.layout.size());
        self.requested_bytes = requested_bytes;
    }

    pub fn as_ptr(&self) -> *const u8 {
        self.ptr.as_ptr()
    }

    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.ptr.as_ptr()
    }

    pub fn requested_bytes(&self) -> usize {
        self.requested_bytes
    }

    pub fn capacity_bytes(&self) -> usize {
        self.layout.size()
    }

    pub fn alignment(&self) -> usize {
        self.layout.align()
    }

    pub fn as_slice(&self) -> &[u8] {
        // SAFETY: `ptr` is valid for `requested_bytes <= layout.size()` and initialized.
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.requested_bytes) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        // SAFETY: `ptr` is uniquely borrowed here and valid for `requested_bytes`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.requested_bytes) }
    }

    pub fn zero_fill(&mut self) {
        // SAFETY: `ptr` is valid for `layout.size()` bytes.
        unsafe {
            std::ptr::write_bytes(self.ptr.as_ptr(), 0, self.layout.size());
        }
    }
}

impl Drop for AlignedBlock {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was allocated with `self.layout` via `alloc_zeroed`.
        unsafe {
            dealloc(self.ptr.as_ptr(), self.layout);
        }
    }
}

/// Binds a freshly allocated, page-aligned region to a NUMA node.
///
/// On Linux this is `mbind(MPOL_BIND)` with no migration flags: the pages are untouched
/// (zeroed by the allocator), so the policy applies on first touch. Other platforms
/// fall back to the plain allocation (documented limitation).
#[cfg(target_os = "linux")]
fn bind_to_numa_node(addr: *mut u8, len: usize, node: usize) -> JxResult<()> {
    use std::ffi::{c_long, c_void};

    const MPOL_BIND: c_long = 2;
    const MAX_NODE_BITS: u64 = 64;
    let page = PAGE_ALIGNMENT_BYTES;

    // `mbind` lives in libnuma, not libc, so it is issued through `syscall(2)` directly.
    extern "C" {
        fn syscall(num: c_long, ...) -> c_long;
    }

    #[cfg(target_arch = "x86_64")]
    const SYS_MBIND: c_long = 237;
    #[cfg(target_arch = "aarch64")]
    const SYS_MBIND: c_long = 235;
    #[cfg(target_arch = "arm")]
    const SYS_MBIND: c_long = 319;
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64", target_arch = "arm")))]
    const SYS_MBIND: c_long = -1;

    if SYS_MBIND < 0 {
        return Err(JxError::Unsupported(
            "NUMA binding is not implemented for this architecture".into(),
        ));
    }
    if node as u64 >= MAX_NODE_BITS {
        return Err(JxError::InvalidArgument(format!(
            "NUMA node ({node}) exceeds the supported node mask ({MAX_NODE_BITS} bits)"
        )));
    }
    if !(addr as usize).is_multiple_of(page) || len == 0 {
        return Err(JxError::InvalidArgument(
            "NUMA binding requires a page-aligned allocation (alignment >= 4096, large buffers)"
                .into(),
        ));
    }

    let mask: u64 = 1u64 << node;
    // SAFETY: `addr` is page-aligned and `len` bytes are owned by this allocation; the kernel
    // only applies a memory policy to that range and `&mask` is valid for `maxnode` bits.
    let rc = unsafe {
        syscall(
            SYS_MBIND,
            addr as c_long,
            len as c_long,
            MPOL_BIND,
            &mask as *const u64 as *const c_void as c_long,
            MAX_NODE_BITS as c_long,
            0 as c_long,
        )
    };
    if rc != 0 {
        let err = std::io::Error::last_os_error();
        // The kernel or sandbox may not implement mbind (e.g. ENOSYS): fall back to a
        // plain allocation rather than failing an otherwise valid request.
        if err.kind() == std::io::ErrorKind::Unsupported {
            return Ok(());
        }
        return Err(JxError::Device(format!(
            "failed to bind allocation to NUMA node {node}: {err}"
        )));
    }
    Ok(())
}

/// Non-Linux platforms: NUMA placement is not implemented, so the request falls back
/// to a plain allocation (documented in `API_REFERENCE.md`).
#[cfg(not(target_os = "linux"))]
fn bind_to_numa_node(_addr: *mut u8, _len: usize, _node: usize) -> JxResult<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numa_binding_validates_node_and_alignment() {
        // Large buffers are page-aligned, which is what mbind requires. This succeeds by
        // binding, or falls back when the kernel/sandbox does not implement mbind.
        let block = AlignedBlock::allocate_with_numa(1024 * 1024, PAGE_ALIGNMENT_BYTES, Some(0))
            .expect("binding to node 0 must not fail on this host");
        assert_eq!(block.requested_bytes(), 1024 * 1024);
        drop(block);

        // Off Linux, NUMA placement is a documented no-op fallback, so only Linux
        // validates the node and alignment.
        #[cfg(target_os = "linux")]
        {
            // Out-of-mask node is rejected by explicit validation.
            assert!(matches!(
                AlignedBlock::allocate_with_numa(1024 * 1024, PAGE_ALIGNMENT_BYTES, Some(64)),
                Err(JxError::InvalidArgument(_))
            ));
            // Small (non page-aligned) allocations cannot be bound.
            assert!(matches!(
                AlignedBlock::allocate_with_numa(64, DEFAULT_ALIGNMENT_BYTES, Some(0)),
                Err(JxError::InvalidArgument(_))
            ));
        }
        // Plain allocation path is unaffected.
        assert!(AlignedBlock::allocate(64, DEFAULT_ALIGNMENT_BYTES).is_ok());
    }
}
