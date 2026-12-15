"""End-to-end verification tests for JX-VGPU Python bindings."""

import contextlib
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import jxvgpu  # noqa: E402

try:
    import numpy as np  # noqa: E402
except ImportError:
    np = None


def main() -> None:
    ver = jxvgpu.Device.api_version()
    assert ver == (0, 1, 0), f"unexpected version: {ver}"

    host = jxvgpu.Device.discover_host()
    assert host["physical_cores"] >= 1
    assert host["memory"]["memory_kind"] == "System RAM (Host)"

    with jxvgpu.Device(max_threads=4, memory_budget_bytes=64 * 1024 * 1024) as dev:
        info = dev.info()
        assert info["is_physical_gpu"] is False
        assert info["cuda_compatible"] is False
        assert info["max_threads"] == 4

        n = 256
        a = dev.allocate(n * 4)
        b = dev.allocate(n * 4)
        out = dev.allocate(n * 4)

        a.write_f32([float(i) for i in range(n)])
        b.write_f32([float(i * 3) for i in range(n)])

        q = dev.create_command_queue()
        q.vec_add_f32(a, b, out, n)
        q.synchronize()

        res = out.read_f32(n)
        for i in range(n):
            assert math.isclose(res[i], float(i * 4), rel_tol=1e-5)

        # 4x4 MatMul verification
        ma = dev.allocate(16 * 4)
        mb = dev.allocate(16 * 4)
        mc = dev.allocate(16 * 4)
        ma.write_f32([2.0] * 16)
        mb.write_f32([3.0] * 16)
        q.matmul_f32(ma, mb, mc, 4, 4, 4)
        q.synchronize()
        mat = mc.read_f32(16)
        assert all(math.isclose(v, 24.0, rel_tol=1e-5) for v in mat)

        with contextlib.ExitStack() as stack:
            x = stack.enter_context(dev.allocate(n * 4))
            y = stack.enter_context(dev.allocate(n * 4))
            prod = stack.enter_context(dev.allocate(n * 4))
            act = stack.enter_context(dev.allocate(n * 4))
            dot_out = stack.enter_context(dev.allocate(4))
            sm_out = stack.enter_context(dev.allocate(n * 4))
            gelu_out = stack.enter_context(dev.allocate(n * 4))
            ln_out = stack.enter_context(dev.allocate(n * 4))
            rms_out = stack.enter_context(dev.allocate(n * 4))
            weight = stack.enter_context(dev.allocate(n * 4))
            bias = stack.enter_context(dev.allocate(n * 4))
            q2 = stack.enter_context(dev.create_command_queue())

            xv = [float(i - 4) for i in range(n)]
            yv = [2.0] * n
            x.write_f32(xv)
            y.write_f32(yv)
            q2.vec_mul_f32(x, y, prod, n)
            # The queue executes tasks concurrently; dependent kernels need a barrier.
            q2.synchronize()
            q2.relu_f32(prod, act, n)
            q2.synchronize()

            got = act.read_f32(n)
            for i in range(n):
                expected = max(xv[i] * yv[i], 0.0)
                assert math.isclose(got[i], expected, rel_tol=1e-5)

            weight.write_f32([1.0] * n)
            bias.write_f32([0.0] * n)
            q2.dot_f32(x, y, dot_out, n)
            q2.softmax_f32(x, sm_out, n)
            q2.gelu_f32(x, gelu_out, n)
            q2.layer_norm_f32(x, weight, ln_out, n, eps=1e-5, bias=bias)
            q2.rms_norm_f32(x, weight, rms_out, n, eps=1e-5)
            q2.synchronize()

            expected_dot = sum(a * b for a, b in zip(xv, yv))
            assert math.isclose(dot_out.read_f32(1)[0], expected_dot, rel_tol=1e-5)

            softmax = sm_out.read_f32(n)
            assert math.isclose(sum(softmax), 1.0, rel_tol=1e-5)
            assert all(v > 0.0 for v in softmax)

            gelu = gelu_out.read_f32(n)
            for v, g in zip(xv, gelu):
                inner = math.sqrt(2.0 / math.pi) * (v + 0.044715 * v**3)
                expected = 0.5 * v * (1.0 + math.tanh(inner))
                assert math.isclose(g, expected, rel_tol=1e-4, abs_tol=1e-5)

            mean = sum(xv) / n
            var = sum((v - mean) ** 2 for v in xv) / n
            inv_std = 1.0 / math.sqrt(var + 1e-5)
            ln = ln_out.read_f32(n)
            for v, g in zip(xv, ln):
                assert math.isclose(g, (v - mean) * inv_std, rel_tol=1e-4, abs_tol=1e-5)

            inv_rms = 1.0 / math.sqrt(sum(v * v for v in xv) / n + 1e-5)
            rms = rms_out.read_f32(n)
            for v, g in zip(xv, rms):
                assert math.isclose(g, v * inv_rms, rel_tol=1e-4, abs_tol=1e-5)

            host_list = [0.0] * n
            sm_out.read_into_f32(host_list)
            assert math.isclose(sum(host_list), 1.0, rel_tol=1e-5)

            if np is not None:
                src = np.asarray(xv, dtype=np.float32)
                dst = np.empty(n, dtype=np.float32)
                x.write_f32(src)
                q2.softmax_f32(x, sm_out, n)
                q2.synchronize()
                sm_out.read_into_f32(dst)
                assert math.isclose(float(dst.sum()), 1.0, rel_tol=1e-5)
        # Tensor object handles
        ta = dev.create_tensor([2, 2], [1.0, 2.0, 3.0, 4.0])
        tb = dev.create_tensor([2, 2], [5.0, 6.0, 7.0, 8.0])
        assert ta.numel() == 4
        assert ta.shape() == [2, 2]
        assert math.isclose(ta.sum_all(), 10.0, rel_tol=1e-6)
        tprod = ta.matmul(tb)
        for got, want in zip(tprod.read_f32(), [19.0, 22.0, 43.0, 50.0]):
            assert math.isclose(got, want, rel_tol=1e-5)
        tsm = ta.softmax_last_dim()
        soft = tsm.read_f32()
        assert math.isclose(soft[0] + soft[1], 1.0, rel_tol=1e-5)
        assert math.isclose(soft[2] + soft[3], 1.0, rel_tol=1e-5)
        tgelu = ta.gelu()
        assert len(tgelu.read_f32()) == 4
        for tensor in (ta, tb, tprod, tsm, tgelu):
            tensor.close()

        q.close()
        a.close()
        b.close()
        out.close()
        ma.close()
        mb.close()
        mc.close()

    # Inference error path: a missing model must raise with a diagnostic message.
    try:
        jxvgpu.infer_gguf("/nonexistent/model.gguf", "hi", 1)
    except RuntimeError as exc:
        assert "jxvgpu_infer_gguf" in str(exc)
    else:
        raise AssertionError("infer_gguf on a missing model must fail")

    print(
        "PASS: python_sdk_tests (C ABI v0.1.0, vec/matmul/relu + dot/softmax/gelu/"
        "layer_norm/rms_norm + tensor handles verified)"
    )


if __name__ == "__main__":
    main()
