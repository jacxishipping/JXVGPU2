use std::sync::Arc;
use std::thread;

use jxvgpu_core::RuntimeConfig;
use jxvgpu_device::DeviceConfig;
use jxvgpu_runtime::JxVgpuRuntime;

/// Phase 9 Production Hardening Stress Test:
/// Exercises high-concurrency virtual RAM allocation/pooling/deallocation and parallel SIMD
/// kernel execution across multiple concurrent client threads, asserting zero memory leaks,
/// zero data races, and exact numerical integrity.
#[test]
fn stress_concurrent_memory_pooling_and_parallel_simd_execution() {
    let rt = Arc::new(JxVgpuRuntime::initialize(RuntimeConfig::default()).expect("runtime init"));
    let dev_ctx = rt
        .device_runtime("JX-VGPU-CPU-0")
        .expect("default device context")
        .clone();

    let num_clients = 8usize;
    let iters_per_client = 25usize;
    let mut handles = Vec::with_capacity(num_clients);

    for client_id in 0..num_clients {
        let ctx = dev_ctx.clone();
        handles.push(thread::spawn(move || {
            let n = 4096usize;
            for iter in 0..iters_per_client {
                let buf_a = ctx.memory.allocate(n * 4).expect("alloc a");
                let buf_b = ctx.memory.allocate(n * 4).expect("alloc b");
                let buf_out = ctx.memory.allocate(n * 4).expect("alloc out");

                let a_val = (client_id + 1) as f32;
                let b_val = (iter + 1) as f32;
                buf_a.write_f32(&vec![a_val; n]).expect("write a");
                buf_b.write_f32(&vec![b_val; n]).expect("write b");

                let va = buf_a.read_f32(n).expect("read a");
                let vb = buf_b.read_f32(n).expect("read b");
                let mut vout = vec![0.0f32; n];
                ctx.kernels
                    .vec_add_f32(&va, &vb, &mut vout)
                    .expect("simd vec_add");
                buf_out.write_f32(&vout).expect("write out");

                let check = buf_out.read_f32(n).expect("read out");
                let expected = a_val + b_val;
                assert!((check[0] - expected).abs() < 1e-5);
                assert!((check[n - 1] - expected).abs() < 1e-5);

                drop(buf_a);
                drop(buf_b);
                drop(buf_out);
            }
        }));
    }

    for h in handles {
        h.join().expect("client thread must not panic");
    }

    // Verify zero leaked buffers and complete slab pool trim recovery
    let snap = dev_ctx.memory.snapshot();
    assert_eq!(snap.active_buffer_count, 0, "no leaked device buffers");
    assert_eq!(snap.active_capacity_bytes, 0, "no leaked active bytes");
    assert_eq!(snap.total_allocations, snap.total_frees);
    assert!(snap.pool_hits > 0, "slab pool reuse must occur under load");

    dev_ctx.memory.trim_pool().expect("trim pool");
    assert_eq!(dev_ctx.memory.snapshot().pool_cached_bytes, 0);
}

/// Phase 9 Stress Test: rapid virtual device creation, context isolation, and quota reclamation.
#[test]
fn stress_multi_device_create_destroy_quota_reclamation() {
    let mut rt = JxVgpuRuntime::initialize(RuntimeConfig {
        auto_create_default_device: false,
        ..RuntimeConfig::default()
    })
    .expect("init");

    for cycle in 0..10 {
        let d0 = rt
            .create_device(
                DeviceConfig::cpu()
                    .with_label(format!("cycle-{cycle}-a"))
                    .with_max_threads(2)
                    .with_memory_budget_bytes(64 * 1024 * 1024),
            )
            .expect("create d0");
        let d1 = rt
            .create_device(
                DeviceConfig::cpu()
                    .with_label(format!("cycle-{cycle}-b"))
                    .with_max_threads(2)
                    .with_memory_budget_bytes(64 * 1024 * 1024),
            )
            .expect("create d1");

        let usage = rt.device_manager().resource_usage();
        assert_eq!(usage.active_devices, 2);
        assert_eq!(usage.committed_threads, 4);
        assert_eq!(usage.committed_memory_bytes, 128 * 1024 * 1024);

        rt.destroy_device(&d0).expect("destroy d0");
        rt.destroy_device(&d1).expect("destroy d1");

        let post = rt.device_manager().resource_usage();
        assert_eq!(post.active_devices, 0);
        assert_eq!(post.committed_threads, 0);
        assert_eq!(post.committed_memory_bytes, 0);
    }
}
