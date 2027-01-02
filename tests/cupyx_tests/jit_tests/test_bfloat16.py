from __future__ import annotations

import numpy
import pytest

import cupy
from cupy import exceptions
from cupy import testing
from cupy.cuda import runtime
from cupyx import jit


if not runtime.is_hip and cupy.cuda.get_local_runtime_version() < 12020:
    pytest.skip(
        allow_module_level=True,
        reason='bfloat16 is missing some features',
    )

if numpy.lib.NumpyVersion(numpy.__version__) < '2.1.2':
    pytest.skip(
        allow_module_level=True,
        reason='bfloat16 not enabled due to NumPy bug.',
    )

ml_dtypes = pytest.importorskip('ml_dtypes')
BF16 = numpy.dtype(ml_dtypes.bfloat16)


def test_copy_and_header_emission():
    @jit.rawkernel()
    def f(x, y):
        i = jit.grid(1)
        if i < x.size:
            y[i] = x[i]

    xi = cupy.arange(8, dtype=numpy.int32)
    yi = cupy.empty_like(xi)
    f[1, 8](xi, yi)
    testing.assert_array_equal(yi, xi)
    code_i = list(f.cached_codes.values())[-1]
    assert 'cupy/bfloat16.cuh' not in code_i
    assert 'cupy/float16.cuh' not in code_i

    xh = cupy.array([1.0, -2.5, 0.0, numpy.inf], dtype=numpy.float16)
    yh = cupy.empty_like(xh)
    f[1, 4](xh, yh)
    testing.assert_array_equal(yh, xh)
    code_h = list(f.cached_codes.values())[-1]
    assert '#include "cupy/float16.cuh"' in code_h
    assert 'cupy/bfloat16.cuh' not in code_h

    xb = cupy.array(
        [0.0, -0.0, 1.5, -3.25, 1e30, numpy.inf, -numpy.inf, numpy.nan],
        dtype=BF16,
    )
    yb = cupy.empty_like(xb)
    f[1, 8](xb, yb)
    testing.assert_array_equal(yb.view(numpy.uint16), xb.view(numpy.uint16))
    code_b = list(f.cached_codes.values())[-1]
    assert '#include "cupy/bfloat16.cuh"' in code_b
    assert 'cupy/float16.cuh' not in code_b


@pytest.mark.parametrize('mode', ('cuda', 'numpy'))
def test_arithmetic(mode):
    @jit.rawkernel(mode=mode)
    def f(x, y, o_add, o_sub, o_mul, o_div, o_neg, o_pow, o_fdiv, o_mod):
        i = jit.grid(1)
        if i < x.size:
            o_add[i] = x[i] + y[i]
            o_sub[i] = x[i] - y[i]
            o_mul[i] = x[i] * y[i]
            o_div[i] = x[i] / y[i]
            o_neg[i] = -x[i]
            o_pow[i] = x[i] ** y[i]
            o_fdiv[i] = x[i] // y[i]
            o_mod[i] = x[i] % y[i]

    x = cupy.array([1.5, 4.0, 9.0, 2.5], dtype=BF16)
    y = cupy.array([0.5, 2.0, 2.0, 1.5], dtype=BF16)
    outs = [cupy.empty_like(x) for _ in range(8)]
    f[1, 4](x, y, *outs)
    testing.assert_array_equal(outs[0], x + y)
    testing.assert_array_equal(outs[1], x - y)
    testing.assert_array_equal(outs[2], x * y)
    testing.assert_array_equal(outs[3], x / y)
    testing.assert_array_equal(outs[4], -x)
    testing.assert_array_equal(outs[5], x ** y)
    testing.assert_array_equal(outs[6], x // y)
    testing.assert_array_equal(outs[7], x % y)


@pytest.mark.parametrize('mode', ('cuda', 'numpy'))
def test_comparisons_and_logic(mode):
    @jit.rawkernel(mode=mode)
    def f(x, y, eq, ne, lt, le, gt, ge, lnot, land, lor, tern):
        i = jit.grid(1)
        if i < x.size:
            eq[i] = x[i] == y[i]
            ne[i] = x[i] != y[i]
            lt[i] = x[i] < y[i]
            le[i] = x[i] <= y[i]
            gt[i] = x[i] > y[i]
            ge[i] = x[i] >= y[i]
            lnot[i] = not x[i]
            land[i] = x[i] and y[i]
            lor[i] = x[i] or y[i]
            tern[i] = x[i] if x[i] > y[i] else y[i]

    x = cupy.array([0.0, 1.0, -2.0, numpy.nan, numpy.inf, 2.0], dtype=BF16)
    y = cupy.array([0.0, 2.0, -3.0, 1.0, numpy.inf, numpy.nan], dtype=BF16)
    bs = [cupy.empty(6, dtype=numpy.bool_) for _ in range(9)]
    tern = cupy.empty(6, dtype=BF16)
    f[1, 6](x, y, *bs, tern)
    testing.assert_array_equal(bs[0], x == y)
    testing.assert_array_equal(bs[1], x != y)
    testing.assert_array_equal(bs[2], x < y)
    testing.assert_array_equal(bs[3], x <= y)
    testing.assert_array_equal(bs[4], x > y)
    testing.assert_array_equal(bs[5], x >= y)
    testing.assert_array_equal(
        bs[6], numpy.logical_not(x.get().astype(numpy.float32))
    )
    testing.assert_array_equal(bs[7], cupy.logical_and(x, y))
    testing.assert_array_equal(bs[8], cupy.logical_or(x, y))
    testing.assert_array_equal(
        tern.astype(numpy.float32),
        cupy.where(x > y, x, y).astype(numpy.float32),
    )


@pytest.mark.parametrize('mode', ('cuda', 'numpy'))
def test_mixed_precision(mode):
    @jit.rawkernel(mode=mode)
    def f(
        bf, f16, f32, f64, i32,
        out_f16, out_f32, out_f64, out_i32, out_pyi, out_pyf,
    ):
        i = jit.grid(1)
        if i < bf.size:
            out_f16[i] = bf[i] + f16[i]
            out_f32[i] = bf[i] + f32[i]
            out_f64[i] = bf[i] + f64[i]
            out_i32[i] = bf[i] + i32[i]
            out_pyi[i] = bf[i] + 257
            out_pyf[i] = bf[i] + 1e-8

    # Discriminating operands:
    # -256 + 257 -> 0.0 in bfloat16 (cuda) vs 1.0 in float64 (numpy)
    # 1.0 + 16777216 -> 16777216.0 in bf16/f32 vs 16777217.0 in float64
    # 256.0 + 0.5 -> 256.5 in float32 (rounds to 256.0 in bfloat16)
    # 1.0 + 1e-8 -> 1.0 in float32 (cuda) vs 1.0 + 1e-8 in float64 (numpy)
    bf = cupy.array([-256.0, 256.0, 1.0, -3.5], dtype=BF16)
    f16 = cupy.array([0.5, 0.5, 0.25, -1.0], dtype=numpy.float16)
    f32 = cupy.array([0.5, 0.5, 1e-4, -0.5], dtype=numpy.float32)
    f64 = cupy.array([1e-8, 1e-8, 1e-8, 1e-8], dtype=numpy.float64)
    i32 = cupy.array([257, 1, 16777216, 4], dtype=numpy.int32)
    out_f16 = cupy.empty(4, dtype=numpy.float32)
    out_f32 = cupy.empty(4, dtype=numpy.float32)
    out_f64 = cupy.empty(4, dtype=numpy.float64)
    out_i32 = cupy.empty(4, dtype=numpy.float64)
    out_pyi = cupy.empty(4, dtype=numpy.float64)
    out_pyf = cupy.empty(4, dtype=numpy.float64)
    f[1, 4](
        bf, f16, f32, f64, i32,
        out_f16, out_f32, out_f64, out_i32, out_pyi, out_pyf,
    )
    assert '#include "cupy/bfloat16.cuh"' in f.cached_code
    assert '#include "cupy/float16.cuh"' in f.cached_code
    testing.assert_array_equal(
        out_f16, bf.astype(numpy.float32) + f16.astype(numpy.float32)
    )
    testing.assert_array_equal(out_f32, bf.astype(numpy.float32) + f32)
    testing.assert_array_equal(out_f64, bf.astype(numpy.float64) + f64)
    if mode == 'cuda':
        testing.assert_array_equal(
            out_i32, (bf + i32.astype(BF16)).astype(numpy.float64)
        )
        testing.assert_array_equal(
            out_pyi, (bf + ml_dtypes.bfloat16(257)).astype(numpy.float64)
        )
        testing.assert_array_equal(
            out_pyf,
            (bf.astype(numpy.float32) + numpy.float32(1e-8)).astype(
                numpy.float64
            ),
        )
    else:
        testing.assert_array_equal(
            out_i32, bf.astype(numpy.float64) + i32.astype(numpy.float64)
        )
        testing.assert_array_equal(out_pyi, bf.astype(numpy.float64) + 257.0)
        testing.assert_array_equal(out_pyf, bf.astype(numpy.float64) + 1e-8)


def test_complex_interop():
    @jit.rawkernel()
    def f_add(bf, c64, out):
        i = jit.grid(1)
        if i < bf.size:
            out[i] = bf[i] + c64[i]

    bf = cupy.array([1.0, 2.0], dtype=BF16)
    c64 = cupy.array([1.0 + 2.0j, -1.0 + 3.0j], dtype=numpy.complex64)
    out = cupy.empty(2, dtype=numpy.complex64)
    f_add[1, 2](bf, c64, out)
    testing.assert_array_equal(out, bf.astype(numpy.float32) + c64)

    @jit.rawkernel()
    def f_cast(c64, out):
        i = jit.grid(1)
        if i < c64.size:
            out[i] = ml_dtypes.bfloat16(c64[i])

    out_bf = cupy.empty(2, dtype=BF16)
    with pytest.warns(exceptions.ComplexWarning):
        f_cast[1, 2](c64, out_bf)
    testing.assert_array_equal(out_bf, cupy.array([1.0, -1.0], dtype=BF16))


@pytest.mark.parametrize(
    'src_dtype,values',
    [
        (numpy.bool_, [False, True, False, True]),
        (numpy.int8, [-5, 0, 7, 127]),
        (numpy.int32, [-100, 0, 42, 1024]),
        (numpy.float16, [-1.5, 0.0, 2.25, 10.0]),
        (numpy.float32, [1.0001, 1.5, 3.1415926, -0.123456]),
        (numpy.float64, [-3.5, 0.0, 1.5, 12.25]),
    ],
)
def test_explicit_casts(src_dtype, values):
    @jit.rawkernel()
    def f_roundtrip(x, y):
        i = jit.grid(1)
        if i < x.size:
            y[i] = src_dtype(ml_dtypes.bfloat16(x[i]))

    x = cupy.array(values, dtype=src_dtype)
    y = cupy.empty_like(x)
    f_roundtrip[1, 4](x, y)
    testing.assert_array_equal(y, x.astype(BF16).astype(src_dtype))
    assert '#include "cupy/bfloat16.cuh"' in f_roundtrip.cached_code


def test_scalar_arg_and_constants():
    c_val = ml_dtypes.bfloat16(1.5)
    c_inf = ml_dtypes.bfloat16(numpy.inf)
    c_ninf = ml_dtypes.bfloat16(-numpy.inf)
    c_nan = ml_dtypes.bfloat16(numpy.nan)
    c_nzero = ml_dtypes.bfloat16(-0.0)
    c_sub = numpy.uint16(0x0001).view(BF16)

    @jit.rawkernel()
    def f(x, s, out, consts_out):
        i = jit.grid(1)
        if i < x.size:
            acc = ml_dtypes.bfloat16(0.0)
            if i % 2 == 0:
                acc = c_val
            else:
                acc = s
            out[i] = x[i] + acc
        if i == 0:
            consts_out[0] = c_val
            consts_out[1] = c_inf
            consts_out[2] = c_ninf
            consts_out[3] = c_nan
            consts_out[4] = c_nzero
            consts_out[5] = c_sub

    x = cupy.array([1.0, 2.0, 3.0, 4.0], dtype=BF16)
    s = ml_dtypes.bfloat16(-0.5)
    out = cupy.empty_like(x)
    consts_out = cupy.empty(6, dtype=BF16)
    f[1, 4](x, s, out, consts_out)
    testing.assert_array_equal(
        out, cupy.array([2.5, 1.5, 4.5, 3.5], dtype=BF16)
    )
    co = consts_out.get()
    assert co[0] == c_val
    assert numpy.isposinf(co[1])
    assert numpy.isneginf(co[2])
    assert numpy.isnan(co[3])
    assert (
        co[4].view(numpy.uint16) == numpy.array(c_nzero).view(numpy.uint16)
    )
    assert co[5].view(numpy.uint16) == numpy.uint16(0x0001)


def test_shared_memory():
    @jit.rawkernel()
    def f_static(x, y):
        tid = jit.threadIdx.x
        smem = jit.shared_memory(ml_dtypes.bfloat16, 32)
        smem[tid] = x[tid]
        jit.syncthreads()
        y[tid] = smem[31 - tid]

    @jit.rawkernel()
    def f_dynamic(x, y):
        tid = jit.threadIdx.x
        smem = jit.shared_memory(ml_dtypes.bfloat16, None)
        smem[tid] = x[tid]
        jit.syncthreads()
        y[tid] = smem[31 - tid]

    x = cupy.arange(32, dtype=numpy.float32).astype(BF16)
    y = cupy.empty_like(x)
    f_static((1,), (32,), (x, y))
    testing.assert_array_equal(y, x[::-1])

    y2 = cupy.empty_like(x)
    f_dynamic((1,), (32,), (x, y2), shared_mem=32 * BF16.itemsize)
    testing.assert_array_equal(y2, x[::-1])

    xf = cupy.arange(32, dtype=numpy.float32) + 0.123456
    yf = cupy.empty_like(xf)
    f_static((1,), (32,), (xf, yf))
    testing.assert_array_equal(
        yf, xf.astype(BF16).astype(numpy.float32)[::-1]
    )
    code_f32 = list(f_static.cached_codes.values())[-1]
    assert '#include "cupy/bfloat16.cuh"' in code_f32


def test_augassign():
    @jit.rawkernel()
    def f(x, y):
        i = jit.grid(1)
        if i < x.size:
            x[i] += y[i]
            x[i] *= 2

    x = cupy.array([1.0, 2.0, -3.0, 4.5], dtype=BF16)
    y = cupy.array([0.5, 1.5, 2.0, -0.5], dtype=BF16)
    expected = (x + y) * ml_dtypes.bfloat16(2)
    f[1, 4](x, y)
    testing.assert_array_equal(x, expected)


def test_ufuncs_and_rounding():
    @jit.rawkernel()
    def f(x, y, o_sin, o_sqrt, o_abs, o_min, o_max, o_eq):
        i = jit.grid(1)
        if i < x.size:
            o_sin[i] = cupy.sin(x[i])
            o_sqrt[i] = cupy.sqrt(cupy.abs(x[i]))
            o_abs[i] = cupy.abs(x[i])
            o_min[i] = min(x[i], y[i])
            o_max[i] = max(x[i], y[i])
            o_eq[i] = (x[i] + y[i]) == x[i]

    x = cupy.array([1.0, 4.0, -9.0, 1.0], dtype=BF16)
    y = cupy.array([2.0, 1.0, -2.0, 1e-4], dtype=BF16)
    o_sin, o_sqrt, o_abs, o_min, o_max = [
        cupy.empty_like(x) for _ in range(5)
    ]
    o_eq = cupy.empty(4, dtype=numpy.bool_)
    f[1, 4](x, y, o_sin, o_sqrt, o_abs, o_min, o_max, o_eq)
    testing.assert_allclose(
        o_sin.astype(numpy.float32),
        cupy.sin(x).astype(numpy.float32),
        rtol=2e-2,
        atol=2e-2,
    )
    testing.assert_array_equal(o_sqrt, cupy.sqrt(cupy.abs(x)))
    testing.assert_array_equal(o_abs, cupy.abs(x))
    testing.assert_array_equal(o_min, cupy.minimum(x, y))
    testing.assert_array_equal(o_max, cupy.maximum(x, y))
    testing.assert_array_equal(o_eq, (x + y) == x)


def test_device_function():
    @jit.rawkernel(device=True)
    def add_sub(a, b):
        return a + b, a - b

    @jit.rawkernel()
    def f(x, y, s, d):
        i = jit.grid(1)
        if i < x.size:
            s[i], d[i] = add_sub(x[i], y[i])

    x = cupy.array([3.0, 5.0, -2.0, 1.5], dtype=BF16)
    y = cupy.array([1.0, 2.5, 4.0, 0.5], dtype=BF16)
    s = cupy.empty_like(x)
    d = cupy.empty_like(x)
    f[1, 4](x, y, s, d)
    testing.assert_array_equal(s, x + y)
    testing.assert_array_equal(d, x - y)


def test_unsupported_ops():
    @jit.rawkernel()
    def f_inv(x, y):
        i = jit.grid(1)
        if i < x.size:
            y[i] = ~x[i]

    @jit.rawkernel()
    def f_and(x, y, z):
        i = jit.grid(1)
        if i < x.size:
            z[i] = x[i] & y[i]

    @jit.rawkernel()
    def f_atomic(x, out):
        i = jit.grid(1)
        if i < x.size:
            jit.atomic_add(out, 0, x[i])

    x = cupy.array([1.0, 2.0], dtype=BF16)
    y = cupy.empty_like(x)
    with pytest.raises(TypeError, match='does not support'):
        f_inv[1, 2](x, y)
    with pytest.raises(TypeError, match='does not support'):
        f_and[1, 2](x, x, y)
    with pytest.raises(TypeError, match='does not support'):
        f_atomic[1, 2](x, y)


@pytest.mark.parametrize('kind', ('block', 'warp'))
def test_cub_reduce(kind):
    n = cupy._core._get_warpsize() if kind == 'warp' else 32

    @jit.rawkernel()
    def reduce_sum(x, y):
        if kind == 'block':
            Reduce = jit.cub.BlockReduce[ml_dtypes.bfloat16, 32]
        else:
            Reduce = jit.cub.WarpReduce[ml_dtypes.bfloat16]
        temp_storage = jit.shared_memory(dtype=Reduce.TempStorage, size=1)
        tid = jit.threadIdx.x
        val = Reduce(temp_storage[0]).Sum(x[tid])
        if tid == 0:
            y[0] = val

    x = cupy.ones(n, dtype=BF16) * ml_dtypes.bfloat16(2.0)
    y = cupy.empty(1, dtype=BF16)
    reduce_sum((1,), (n,), (x, y))
    testing.assert_array_equal(y, cupy.array([2.0 * n], dtype=BF16))


@pytest.mark.skipif(runtime.is_hip, reason='get_lto_ir requires NVRTC')
def test_get_lto_ir():
    c_inf = ml_dtypes.bfloat16(numpy.inf)

    @jit.rawkernel(device=True)
    def bf16_add_sub(x, y):
        return x + y, x - y

    @jit.rawkernel(device=True)
    def bf16_load_inf(x, i):
        return x[i] + c_inf

    ir_bf16 = bf16_add_sub.get_lto_ir(
        (ml_dtypes.bfloat16(1.0), ml_dtypes.bfloat16(2.0))
    )
    assert isinstance(ir_bf16, bytes) and len(ir_bf16) > 0

    ir_arr = bf16_load_inf.get_lto_ir(
        (cupy.empty(4, dtype=BF16), numpy.int32(0))
    )
    assert isinstance(ir_arr, bytes) and len(ir_arr) > 0
