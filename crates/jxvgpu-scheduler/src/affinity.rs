/// Attempts to pin the calling worker thread to a specific logical CPU index `core_index`.
/// Returns `true` if the OS accepted the affinity mask, or `false` if unsupported/out-of-range.
pub fn pin_current_thread_to_core(core_index: usize) -> bool {
    #[cfg(windows)]
    {
        if core_index >= usize::BITS as usize {
            return false;
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetCurrentThread() -> *mut core::ffi::c_void;
            fn SetThreadAffinityMask(
                hthread: *mut core::ffi::c_void,
                dwthreadaffinitymask: usize,
            ) -> usize;
        }

        let mask: usize = 1usize << core_index;
        // SAFETY: `GetCurrentThread()` returns a valid pseudo-handle for the calling thread.
        let prev = unsafe { SetThreadAffinityMask(GetCurrentThread(), mask) };
        prev != 0
    }

    #[cfg(target_os = "linux")]
    {
        // Linux `cpu_set_t` is 1024 bits (16 x 64-bit words on 64-bit, 32 x 32-bit words on 32-bit).
        const CPU_SETSIZE: usize = 1024;
        const BITS_PER_WORD: usize = usize::BITS as usize;
        const WORDS: usize = CPU_SETSIZE / BITS_PER_WORD;

        if core_index >= CPU_SETSIZE {
            return false;
        }

        #[repr(C)]
        struct CpuSet {
            bits: [usize; WORDS],
        }

        extern "C" {
            fn sched_setaffinity(pid: i32, cpusetsize: usize, mask: *const CpuSet) -> i32;
        }

        let mut set = CpuSet { bits: [0; WORDS] };
        set.bits[core_index / BITS_PER_WORD] = 1usize << (core_index % BITS_PER_WORD);
        // SAFETY: `pid == 0` targets the calling thread and `set` has exact `sizeof(cpu_set_t)`.
        let rc = unsafe { sched_setaffinity(0, std::mem::size_of::<CpuSet>(), &set) };
        rc == 0
    }

    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = core_index;
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pins_thread_on_supported_os() {
        #[cfg(any(windows, target_os = "linux"))]
        {
            let ok = std::thread::spawn(|| pin_current_thread_to_core(0))
                .join()
                .expect("join affinity test thread");
            assert!(ok, "core 0 thread pinning must succeed on Windows/Linux");
        }
    }
}
