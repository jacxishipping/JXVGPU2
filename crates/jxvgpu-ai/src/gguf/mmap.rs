use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use jxvgpu_core::{JxError, JxResult};

/// Backing byte storage for a GGUF file: either an owned heap buffer (tests/in-memory)
/// or an OS read-only memory-mapped file (demand-paged zero-copy model weights).
#[derive(Debug)]
pub enum GgufBacking {
    Owned(Vec<u8>),
    Mapped(MmapFile),
}

impl GgufBacking {
    pub fn as_bytes(&self) -> &[u8] {
        match self {
            GgufBacking::Owned(v) => v.as_slice(),
            GgufBacking::Mapped(m) => m.as_bytes(),
        }
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            GgufBacking::Owned(_) => "memory",
            GgufBacking::Mapped(_) => "mmap",
        }
    }
}

/// Safe RAII read-only OS memory-mapped file (`PAGE_READONLY` on Windows, `PROT_READ|MAP_PRIVATE` on Unix).
pub struct MmapFile {
    ptr: *const u8,
    len: usize,
    #[cfg(windows)]
    mapping_handle: *mut core::ffi::c_void,
    _file: File,
}

impl std::fmt::Debug for MmapFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapFile").field("len", &self.len).finish()
    }
}

// SAFETY: `MmapFile` is strictly read-only (`PAGE_READONLY` / `PROT_READ`) and immutable for its lifetime.
unsafe impl Send for MmapFile {}
unsafe impl Sync for MmapFile {}

impl MmapFile {
    /// Opens `path` read-only and maps its full contents into virtual address space with OS demand paging.
    pub fn open_readonly(path: &Path) -> JxResult<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let len_u64 = metadata.len();
        if len_u64 == 0 {
            return Err(JxError::InvalidArgument(format!(
                "cannot mmap empty GGUF file '{}'",
                path.display()
            )));
        }
        let len = usize::try_from(len_u64).map_err(|_| {
            JxError::InvalidArgument(format!(
                "GGUF file '{}' size ({len_u64} B) exceeds address space",
                path.display()
            ))
        })?;

        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;

            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;

            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileMappingW(
                    hfile: *mut core::ffi::c_void,
                    lpfilemappingattributes: *mut core::ffi::c_void,
                    flprotect: u32,
                    dwmaximumsizehigh: u32,
                    dwmaximumsizelow: u32,
                    lpname: *const u16,
                ) -> *mut core::ffi::c_void;

                fn MapViewOfFile(
                    hfilemappingobject: *mut core::ffi::c_void,
                    dwdesiredaccess: u32,
                    dwfileoffsethigh: u32,
                    dwfileoffsetlow: u32,
                    dwnumberofbytestomap: usize,
                ) -> *mut core::ffi::c_void;

                fn CloseHandle(hobject: *mut core::ffi::c_void) -> i32;
            }

            let file_handle = file.as_raw_handle();
            // SAFETY: `file_handle` is a valid open read-only HANDLE; mapping full file read-only.
            let mapping_handle = unsafe {
                CreateFileMappingW(
                    file_handle,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if mapping_handle.is_null() {
                return Err(JxError::Io(std::io::Error::last_os_error()));
            }

            // SAFETY: `mapping_handle` is valid and `len` matches exact file size.
            let view = unsafe { MapViewOfFile(mapping_handle, FILE_MAP_READ, 0, 0, len) };
            if view.is_null() {
                let err = std::io::Error::last_os_error();
                // SAFETY: `mapping_handle` was created above.
                unsafe {
                    CloseHandle(mapping_handle);
                }
                return Err(JxError::Io(err));
            }

            Ok(Self {
                ptr: view as *const u8,
                len,
                mapping_handle,
                _file: file,
            })
        }

        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;

            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;

            extern "C" {
                fn mmap(
                    addr: *mut core::ffi::c_void,
                    length: usize,
                    prot: i32,
                    flags: i32,
                    fd: i32,
                    offset: i64,
                ) -> *mut core::ffi::c_void;
            }

            let fd = file.as_raw_fd();
            // SAFETY: `fd` is a valid read-only descriptor; mapping `len` bytes read-only private.
            let ptr = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, fd, 0) };
            if ptr == MAP_FAILED || ptr.is_null() {
                return Err(JxError::Io(std::io::Error::last_os_error()));
            }

            Ok(Self {
                ptr: ptr as *const u8,
                len,
                _file: file,
            })
        }

        #[cfg(not(any(windows, unix)))]
        {
            let _ = file;
            let _ = len;
            Err(JxError::Unsupported(
                "OS mmap is not implemented on this target".into(),
            ))
        }
    }

    pub fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` is a valid read-only OS mapping of `self.len` bytes for `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(windows)]
        {
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(lpbaseaddress: *const core::ffi::c_void) -> i32;
                fn CloseHandle(hobject: *mut core::ffi::c_void) -> i32;
            }
            // SAFETY: `self.ptr` and `self.mapping_handle` were created by `MapViewOfFile` / `CreateFileMappingW`.
            unsafe {
                if !self.ptr.is_null() {
                    UnmapViewOfFile(self.ptr as *const core::ffi::c_void);
                }
                if !self.mapping_handle.is_null() {
                    CloseHandle(self.mapping_handle);
                }
            }
        }

        #[cfg(unix)]
        {
            extern "C" {
                fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
            }
            // SAFETY: `self.ptr` and `self.len` were created by `mmap`.
            unsafe {
                if !self.ptr.is_null() && self.len > 0 {
                    munmap(self.ptr as *mut core::ffi::c_void, self.len);
                }
            }
        }
    }
}

/// Shared reference-counted byte view into a `GgufBacking` (zero-copy tensor region slice).
#[derive(Debug, Clone)]
pub struct SharedByteRegion {
    backing: Arc<GgufBacking>,
    start: usize,
    len: usize,
}

impl SharedByteRegion {
    pub fn new(backing: Arc<GgufBacking>, start: usize, len: usize) -> JxResult<Self> {
        let end = start
            .checked_add(len)
            .ok_or_else(|| JxError::InvalidArgument("SharedByteRegion range overflow".into()))?;
        if end > backing.as_bytes().len() {
            return Err(JxError::InvalidArgument(format!(
                "SharedByteRegion {start}..{end} exceeds backing length {}",
                backing.as_bytes().len()
            )));
        }
        Ok(Self {
            backing,
            start,
            len,
        })
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.backing.as_bytes()[self.start..self.start + self.len]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}
