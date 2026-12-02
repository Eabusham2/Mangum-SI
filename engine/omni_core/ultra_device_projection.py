"""Actual accounted MPS arithmetic over bounded Ultra26 packed-byte tiles.

CPU owns canonical packed contacts/local discrete plasticity. MPS reads those
bytes directly; it never receives a floating learned-weight matrix. Repeated
contacts remain independent streamed contributions. Unsupported accelerators
are refused explicitly, never serviced by the CPU executor behind a GPU copy.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import math
from pathlib import Path
import threading

import torch

from .acceleration import acceleration_enabled
from .ultra_connections import UltraConnectionMatrix
from .ultra_temporal import ResourceHooks, UltraTemporalPause
from .ultra_torch_layout import ROW_TILE, COLUMN_TILE, BATCH_TILE


_PARALLEL_PAGE = 1024
_U32 = (1 << 32) - 1
_LIBRARY, _LIBRARY_LOCK = None, threading.RLock()
_LIBRARY_SOURCE_BINDING = None
_OPTIONAL_LIBRARIES = {}
_DTYPES = {torch.float32: "f32", torch.float16: "f16", torch.bfloat16: "bf16"}


_COMMON = r"""
inline void ultra_bad(device atomic_uint* error) { atomic_fetch_or_explicit(error,1u,memory_order_relaxed); }
inline uint2 ultra_add_signed(uint2 value,int addition,device atomic_uint* error) {
    uint low=value.x+uint(addition);
    uint high=value.y+(addition<0?0xffffffffu:0u)+uint(low<value.x);
    if ((int(value.y)<0)==(addition<0) && (int(high)<0)!=(addition<0)) ultra_bad(error);
    return uint2(low,high);
}
inline float ultra_integer_float(uint2 value) {
    bool negative=(value.y&0x80000000u)!=0;
    if (negative) { value.x=~value.x+1u; value.y=~value.y+uint(value.x==0); }
    if (!(value.x|value.y)) return 0.;
    uint top=value.y?63u-clz(value.y):31u-clz(value.x);
    uint result;
    if (top<=23) result=as_type<uint>(float(value.x));
    else {
        uint shift=top-23u;
        uint significant=shift>=32?value.y>>(shift-32):((value.x>>shift)|(value.y<<(32-shift)));
        uint bit=shift-1;
        bool midpoint=bit>=32?((value.y>>(bit-32))&1u):((value.x>>bit)&1u);
        bool tail=bit>=32?(value.x!=0 || (bit>32 && (value.y&((1u<<(bit-32))-1u))!=0)):
            (bit!=0 && (value.x&((1u<<bit)-1u))!=0);
        if (midpoint && (tail || (significant&1u))) { ++significant; if (significant==0x1000000u) { significant>>=1; ++top; } }
        result=((top+127u)<<23)|(significant&0x7fffffu);
    }
    return as_type<float>(result|(negative?0x80000000u:0u));
}
kernel void ultra_device_repeat_f32(device float* output,device const float* input,
    device const uint2* endpoints,device const uchar* signs,device const uchar* strengths,
    device const uint* shape,device atomic_uint* error,uint index [[thread_position_in_grid]]) {
    uint width=shape[0],rows=shape[1],samples=shape[2],contacts=shape[3],transposed=shape[4];
    uint returned=transposed?width:rows,incoming=transposed?rows:width;
    if (index>=samples*returned) return;
    uint sample=index/returned,target=index%returned;
    float sum=output[index];
    for(uint p=0;p<contacts;++p) {
        uint2 edge=endpoints[p];
        if((transposed?edge.y:edge.x)!=target) continue;
        int weight=ultra26_weight(signs,strengths,0,p,contacts);
        sum+=input[sample*incoming+(transposed?edge.x:edge.y)]*float(weight);
    }
    if(!isfinite(sum)) ultra_bad(error);
    output[index]=sum;
}
kernel void ultra_device_embedding_base(device uint2* output,device const uchar* signs,
    device const uchar* strengths,device const uint* shape,uint index [[thread_position_in_grid]]) {
    uint width=shape[0],rows=shape[1]; if(index>=width*rows) return;
    int weight=ultra26_weight(signs,strengths,index/width,index%width,width);
    output[index]=uint2(uint(weight),weight<0?0xffffffffu:0u);
}
kernel void ultra_device_embedding_repeat(device uint2* output,device const uint2* endpoints,
    device const uchar* signs,device const uchar* strengths,device const uint* shape,
    device atomic_uint* error,uint index [[thread_position_in_grid]]) {
    uint width=shape[0],rows=shape[1],contacts=shape[2]; if(index>=width*rows) return;
    uint row=index/width,column=index%width; uint2 value=output[index];
    for(uint p=0;p<contacts;++p) {
        uint2 edge=endpoints[p]; if(edge.x!=row || edge.y!=column) continue;
        value=ultra_add_signed(value,ultra26_weight(signs,strengths,0,p,contacts),error);
    }
    output[index]=value;
}
// TensorFold's shared Q/K dispatch (#3079): keep each lane's addresses and
// output, but encode both lanes in one grid before the consuming kernel.
kernel void ultra_device_gather_pair_f32(device float* left_out,device const float* left,
    device const uint* left_offsets,device const uint* left_shape,device float* right_out,device const float* right,
    device const uint* right_offsets,device const uint* right_shape,device atomic_uint* error,
    uint index [[thread_position_in_grid]]) {
    uint boundary=left_shape[0]*left_shape[1];
    bool second=index>=boundary;
    if(second) index-=boundary;
    device const uint* shape=second?right_shape:left_shape;
    device const uint* offsets=second?right_offsets:left_offsets;
    device const float* input=second?right:left;
    device float* output=second?right_out:left_out;
    uint width=shape[0];
    float value=input[offsets[index/width]+(index%width)*shape[2]];
    if(!isfinite(value)) ultra_bad(error); output[index]=value;
}
kernel void ultra_device_gradient(device float* output,device const float* input,
    device const float* gradient,device const uint* shape,device atomic_uint* error,
    uint index [[thread_position_in_grid]]) {
    uint width=shape[0],rows=shape[1],samples=shape[2]; if(index>=rows*width) return;
    uint row=index/width,column=index%width; float sum=output[index];
    for(uint sample=0;sample<samples;++sample) sum+=gradient[sample*rows+row]*input[sample*width+column];
    if(!isfinite(sum)) ultra_bad(error); output[index]=sum;
}
kernel void ultra_device_bias_gradient(device float* output,device const float* gradient,
    device const uint* shape,device atomic_uint* error,uint index [[thread_position_in_grid]]) {
    uint width=shape[0],samples=shape[1]; if(index>=width) return;
    float sum=output[index]; for(uint sample=0;sample<samples;++sample) sum+=gradient[sample*width+index];
    if(!isfinite(sum)) ultra_bad(error); output[index]=sum;
}
kernel void ultra_device_embedding_gradient(device float* output,device const float* gradient,
    device const long* indices,device const long* target,device const uint* shape,
    device atomic_uint* error,uint index [[thread_position_in_grid]]) {
    uint width=shape[0],samples=shape[1]; if(index>=width) return;
    float sum=output[index]; for(uint sample=0;sample<samples;++sample)
        if(indices[sample]==target[0]) sum+=gradient[sample*width+index];
    if(!isfinite(sum)) ultra_bad(error); output[index]=sum;
}
kernel void ultra_device_indices_i32(device long* output,device const int* input,
    device const uint* offsets,uint index [[thread_position_in_grid]]) { output[index]=long(input[offsets[index]]); }
kernel void ultra_device_indices_i64(device long* output,device const long* input,
    device const uint* offsets,uint index [[thread_position_in_grid]]) { output[index]=input[offsets[index]]; }
"""
_CANONICAL_COMMON = _COMMON


def _typed_source():
    source = []
    for suffix, dtype, load, cast in (("f32", "float", "float(input[where])", "value"),
            ("f16", "half", "float(input[where])", "float(half(value))"),
            ("bf16", "ushort", "as_type<float>(uint(input[where])<<16)", "as_type<float>((as_type<uint>(value)+0x7fffu+((as_type<uint>(value)>>16)&1u))&0xffff0000u)")):
        store = "ushort(as_type<uint>(value)>>16)" if suffix == "bf16" else f"{dtype}(value)"
        previous = "as_type<float>(uint(output[target])<<16)" if suffix == "bf16" else "float(output[target])"
        source.append(f"""
kernel void ultra_device_gather_{suffix}(device float* output,device const {dtype}* input,
    device const uint* offsets,device const uint* shape,device atomic_uint* error,
    uint index [[thread_position_in_grid]]) {{
    uint width=shape[0],count=shape[1]; if(index>=width*count) return;
    uint where=offsets[index/width]+(index%width)*shape[2]; float value={load};
    if(!isfinite(value)) ultra_bad(error); output[index]=value;
}}
kernel void ultra_device_store_{suffix}(device {dtype}* output,device const float* input,
    device const uint* shape,device const float* scale,device atomic_uint* error,
    uint index [[thread_position_in_grid]]) {{
    uint width=shape[0],count=shape[1]; if(index>=width*count) return;
    uint target=(shape[2]+index/width)*shape[3]+shape[4]+index%width;
    float value=input[index]*scale[0]; value={cast};
    if(shape[5]) {{ value+={previous}; value={cast}; }}
    if(!isfinite(value)) ultra_bad(error); output[target]={store};
}}
kernel void ultra_device_integer_store_{suffix}(device {dtype}* output,device const uint2* input,
    device const uint* shape,device const float* scale,device atomic_uint* error,
    uint index [[thread_position_in_grid]]) {{
    uint width=shape[0],count=shape[1]; if(index>=width*count) return;
    uint target=(shape[2]+index/width)*shape[3]+shape[4]+index%width;
    uint source=shape[6]?index%width:index;
    float value=ultra_integer_float(input[source])*scale[0]; value={cast};
    if(shape[5]) {{ value+={previous}; value={cast}; }}
    if(!isfinite(value)) ultra_bad(error); output[target]={store};
}}
""")
        source.append(f"""
kernel void ultra_device_direct_project_{suffix}(device float* output,device const {dtype}* input,
    device const uchar* signs,device const uchar* strengths,device const uint* shape,
    device atomic_uint* error,uint index [[thread_position_in_grid]]) {{
    uint width=shape[0],rows=shape[1],samples=shape[2],base=shape[3],stride=shape[4],transposed=shape[5];
    uint returned=transposed?width:rows,incoming=transposed?rows:width;
    if(!returned || index>=samples*returned) return;
    uint sample=index/returned,target=index%returned;
    float sum=0;
    for(uint inner=0;inner<incoming;++inner) {{
        uint where=base+sample*stride+inner; float value={load};
        if(!isfinite(value)) ultra_bad(error);
        int weight=transposed?ultra26_weight(signs,strengths,inner,target,width):ultra26_weight(signs,strengths,target,inner,width);
        sum+=value*float(weight);
    }}
    output[index]=sum;
}}
kernel void ultra_device_direct_repeat_{suffix}(device float* output,device const {dtype}* input,
    device const uint2* endpoints,device const uchar* signs,device const uchar* strengths,
    device const uint* shape,device atomic_uint* error,uint index [[thread_position_in_grid]]) {{
    uint width=shape[0],rows=shape[1],samples=shape[2],contacts=shape[3],transposed=shape[4],base=shape[5],stride=shape[6];
    uint returned=transposed?width:rows;
    if(index>=samples*returned) return;
    uint sample=index/returned,target=index%returned; float sum=output[index];
    for(uint p=0;p<contacts;++p) {{
        uint2 edge=endpoints[p];
        if((transposed?edge.y:edge.x)!=target) continue;
        uint where=base+sample*stride+(transposed?edge.x:edge.y); float value={load};
        if(!isfinite(value)) ultra_bad(error);
        int weight=ultra26_weight(signs,strengths,0,p,contacts);
        sum+=value*float(weight);
    }}
    if(!isfinite(sum)) ultra_bad(error); output[index]=sum;
}}
""")
    return "\n".join(source)


_CANONICAL_TYPED_SOURCE = (_typed_source, _typed_source.__code__)


def allocator_for(owner, device):
    """Exact main-granted allocator; this is also the convolution seam."""
    device = torch.device(device)
    if device.type in {"npu", "tpu", "lpu", "xpu"}:
        from .optional_packed_kernels import native_packed_capability
        if native_packed_capability(device, architecture="ultra26") is None:
            raise UltraTemporalPause("Ultra packed26 device has no actual codec-qualified native receipt")
    elif device.type != "mps":
        raise UltraTemporalPause("Ultra packed26 accelerator execution is qualified only for MPS; no CPU fallback or CUDA claim")
    if device.type == "mps" and (not torch.backends.mps.is_available() or not callable(getattr(torch.mps, "compile_shader", None))):
        raise UltraTemporalPause("the selected runtime lacks actual Ultra MPS shader execution")
    resolver = getattr(owner.resources, "device_allocator", None)
    if not callable(resolver): raise UltraTemporalPause("Ultra MPS execution requires its main-granted device allocation owner")
    from .ultra_device_resources import UltraDeviceResources
    result = resolver()
    if type(result) is not UltraDeviceResources: raise TypeError("Ultra MPS execution requires the exact native device allocator")
    return result


def _library(allocator, device):
    global _LIBRARY, _LIBRARY_SOURCE_BINDING
    with _LIBRARY_LOCK:
        if device.type in {"npu", "tpu", "lpu", "xpu"}:
            from .optional_projection_library import OptionalProjectionLibrary
            name = str(device)
            if name not in _OPTIONAL_LIBRARIES: _OPTIONAL_LIBRARIES[name] = OptionalProjectionLibrary(device)
            return _OPTIONAL_LIBRARIES[name]
        if _LIBRARY is None:
            def compile_and_allocate(target):
                global _LIBRARY, _LIBRARY_SOURCE_BINDING
                text = Path(__file__).with_name("kernels").joinpath("ultra_weighted_ternary.metal").read_text()
                common, typed_factory = _COMMON, _typed_source
                source = text + "\n" + common + typed_factory()
                candidate = torch.mps.compile_shader(source)
                token = torch.empty((1,), dtype=torch.int32, device=target)
                _LIBRARY = candidate
                from .ultra_float_projection_kernel import GROUPED_FLOAT_SHADER_SHA256
                _LIBRARY_SOURCE_BINDING = (id(candidate), hashlib.sha256(source.encode()).hexdigest(),
                    hashlib.sha256(text.encode()).hexdigest() == GROUPED_FLOAT_SHADER_SHA256
                    and common is _CANONICAL_COMMON and typed_factory is _CANONICAL_TYPED_SOURCE[0]
                    and getattr(typed_factory, "__code__", None) is _CANONICAL_TYPED_SOURCE[1])
                return token
            # Compilation is inside an admitted actual allocation window so
            # allocator-wide driver/cache observations can include cold setup.
            token = allocator._allocate(4, device, "Ultra packed26 Metal shader setup", compile_and_allocate)
            del token
        return _LIBRARY


@contextmanager
def _ram(owner, byte_count, purpose, capability):
    lease = owner.resources.acquire(int(byte_count), purpose)
    try:
        yield
    except BaseException as error:
        # Reuse the matrix owner's exact tile retry handoff. A still-held
        # device transfer loan cannot replace the original projection Stop.
        from .ultra_torch import UltraTorchMatrixOwner
        if type(owner) is UltraTorchMatrixOwner:
            owner._release_failed_projection_tile(lease, capability, error)
        else:
            owner._release_lease(lease, capability=capability)
        raise
    else:
        owner._release_lease(lease, capability=capability)


def _cpu_u32(values):
    values = tuple(values)
    if any(type(value) is not int or not 0 <= value <= _U32 for value in values):
        raise UltraTemporalPause("Ultra MPS tile address exceeds its exact uint32 buffer geometry")
    return torch.tensor([value if value < (1 << 31) else value - (1 << 32) for value in values], dtype=torch.int32)


_ORIGINAL_CPU_U32 = (_cpu_u32, _cpu_u32.__code__)


def _u32(allocator, values, device, purpose):
    values = tuple(values)
    result = allocator.from_cpu(_cpu_u32(values), device=device, purpose=purpose)
    if torch.device(device).type in {"npu", "tpu", "lpu", "xpu"}:
        from .optional_projection_library import bind_control_tensor
        bind_control_tensor(result, values)
    return result
def _bytes(allocator, raw, device, purpose):
    value = torch.frombuffer(bytearray(raw or b"\0"), dtype=torch.uint8)
    return allocator.from_cpu(value, device=device, purpose=purpose, transfer_kind="packed")
def _scale(allocator, value, device):
    if not math.isfinite(value) or abs(value) > torch.finfo(torch.float32).max:
        raise ValueError("Ultra MPS scale is not representable as finite float32")
    return allocator.from_cpu(torch.tensor([value], dtype=torch.float32), device=device, purpose="Ultra packed device scale")


def _storage(tensor):
    return tensor.detach().as_strided((tensor.untyped_storage().nbytes() // tensor.element_size(),), (1,), storage_offset=0)


def _unravel(index, shape):
    result = []
    for extent in reversed(shape): result.append(index % extent); index //= extent
    return reversed(result)


def _offsets(tensor, start, count, *, column=None):
    prefix = tensor.shape if column is None else tensor.shape[:-1]
    strides = tensor.stride() if column is None else tensor.stride()[:-1]
    base = tensor.storage_offset() + (0 if column is None else column * tensor.stride(-1))
    return [base + sum(value * stride for value, stride in zip(_unravel(index, prefix), strides))
        for index in range(start, start + count)]


def _gather(allocator, library, tensor, start, count, column, width, error, *, encode=True):
    if tensor.dtype not in _DTYPES: raise ValueError("Ultra MPS activity dtype is unsupported")
    offsets = _u32(allocator, _offsets(tensor, start, count, column=column), tensor.device, "Ultra device activity addresses")
    shape = _u32(allocator, (width, count, tensor.stride(-1)), tensor.device, "Ultra device activity tile geometry")
    output = allocator.empty((count, width), dtype=torch.float32, device=tensor.device, purpose="Ultra device floating activity tile")
    if not encode:
        return output, _storage(tensor), offsets, shape
    getattr(library, "ultra_device_gather_" + _DTYPES[tensor.dtype])(output, _storage(tensor), offsets, shape, error, threads=count * width)
    return output


_DIRECT_ACTIVITY_METHODS = tuple((function, function.__code__) for function in (_gather, _offsets, _storage, _typed_source))


def _gradient_gathers(allocator, library, inputs, gradient, start, count, column, columns, row, rows, error):
    if (acceleration_enabled() and type(inputs) is torch.Tensor and type(gradient) is torch.Tensor and inputs.device.type == "mps"
            and inputs.dtype == gradient.dtype == torch.float32 and _LIBRARY_SOURCE_BINDING is not None
            and _LIBRARY_SOURCE_BINDING[0] == id(library) and _LIBRARY_SOURCE_BINDING[2]
            and _gather is _DIRECT_ACTIVITY_METHODS[0][0] and _gather.__code__ is _DIRECT_ACTIVITY_METHODS[0][1]):
        from .exact_prefix_reuse import _modes_clear
        from .execution_instrumentation import python_callbacks_clear
        from .trusted_backend_extensions import ordinary_native_observers_qualified
        if (ordinary_native_observers_qualified() and _modes_clear() and not torch.autograd._profiler_enabled()
                and python_callbacks_clear((_gather.__code__,))):
            left = _gather(allocator, library, inputs, start, count, column, columns, error, encode=False)
            right = _gather(allocator, library, gradient, start, count, row, rows, error, encode=False)
            library.ultra_device_gather_pair_f32(*left, *right, error, threads=count * (columns + rows))
            return left[0], right[0]
    return (_gather(allocator, library, inputs, start, count, column, columns, error),
            _gather(allocator, library, gradient, start, count, row, rows, error))


def _index_page(allocator, library, tensor, start, count):
    if tensor.dtype not in (torch.int32, torch.int64) or tensor.layout != torch.strided:
        raise ValueError("Ultra MPS embedding indices must be strided int32/int64 activity")
    offsets = _u32(allocator, _offsets(tensor, start, count), tensor.device, "Ultra device embedding index addresses")
    output = allocator.empty((count,), dtype=torch.int64, device=tensor.device, purpose="Ultra device embedding index tile")
    getattr(library, "ultra_device_indices_" + ("i64" if tensor.dtype == torch.int64 else "i32"))(
        output, _storage(tensor), offsets, threads=count)
    return output


def _base(matrix, row, rows, column, columns):
    if acceleration_enabled():
        if type(matrix) is UltraConnectionMatrix:
            from .ultra_packed_slices import resident_base_tile
            return resident_base_tile(matrix, row, rows, column, columns, callback_codes=_PACKED_BASE_CALLBACK_CODES)
        from .ultra_paged_connections import UltraPagedConnectionMatrix, _canonical_packed_slice_source
        if type(matrix) is UltraPagedConnectionMatrix and _canonical_packed_slice_source(matrix,
                callback_codes=_PACKED_BASE_CALLBACK_CODES):
            return matrix._resident_base_tile(row, rows, column, columns, callback_codes=_PACKED_BASE_CALLBACK_CODES)
    def entries(): return (matrix.contact(r, c) for r in range(row, row + rows) for c in range(column, column + columns))
    return UltraConnectionMatrix.from_values(rows, columns, (item.sign for item in entries()),
        (item.strength for item in entries()), (item.resistance for item in entries()))


_PACKED_CACHE_METHODS = (_base, _base.__code__, _bytes, _bytes.__code__)
from .execution_instrumentation import callback_code_tree as _packed_base_code_tree
_PACKED_BASE_CALLBACK_CODES = _packed_base_code_tree((_base.__code__,))


def _pages(matrix, row, rows, column, columns, *, ids=None):
    page = []
    for contact in matrix.parallel.iter_contacts():
        if not column <= contact.column < column + columns: continue
        destinations = ([contact.row - row] if row <= contact.row < row + rows else ()) if ids is None else (
            index for index, identifier in enumerate(ids) if identifier == contact.row)
        for target in destinations:
            page.append((target, contact.column - column, contact.sign, contact.strength, contact.resistance, contact.contact_id))
            if len(page) == _PARALLEL_PAGE: yield page; page = []
    if page: yield page


def _repeat_buffers(allocator, page, device):
    packed = UltraConnectionMatrix.from_values(1, len(page), (entry[2] for entry in page),
        (entry[3] for entry in page), (entry[4] for entry in page))
    endpoints = _u32(allocator, (coordinate for entry in page for coordinate in entry[:2]), device, "Ultra independent device contact endpoints")
    signs = _bytes(allocator, packed.signs, device, "Ultra independent device contact signs")
    strengths = _bytes(allocator, packed.strengths, device, "Ultra independent device contact strengths")
    return endpoints, signs, strengths


def _check(error):
    if int(error.cpu().item()): raise ValueError("Ultra MPS activity/result is nonfinite or integer activity overflows")


def _store(allocator, library, output, incoming, start, count, column, width, scale, error, *, add, integer=False, broadcast=False):
    shape = _u32(allocator, (width, count, start, output.shape[-1], column, int(add), int(broadcast)), output.device,
        "Ultra device output placement")
    name = "ultra_device_integer_store_" if integer else "ultra_device_store_"
    getattr(library, name + _DTYPES[output.dtype])(output, incoming, shape, scale, error, threads=count * width)


def _integer_rows(allocator, library, matrix, ids, column, width, device, error):
    count = len(ids)
    handoff = None
    if acceleration_enabled() and type(matrix) is not UltraConnectionMatrix and device.type == "mps" and count * width >= 512:
        from .ultra_paged_connections import device_embedding_packed_handoff
        handoff = device_embedding_packed_handoff(matrix, ids, column, width)
    signs = (matrix.contact(row, c).sign for row in ids for c in range(column, column + width))
    strengths = (matrix.contact(row, c).strength for row in ids for c in range(column, column + width))
    resistance = (matrix.contact(row, c).resistance for row in ids for c in range(column, column + width))
    packed = (UltraConnectionMatrix.from_values(count, width, signs, strengths, resistance) if handoff is None
        else UltraConnectionMatrix.from_values(count, width, signs, strengths, resistance, _after_first=handoff))
    signs = _bytes(allocator, packed.signs, device, "Ultra device embedding packed signs")
    strengths = _bytes(allocator, packed.strengths, device, "Ultra device embedding packed strengths")
    shape = _u32(allocator, (width, count, 0), device, "Ultra device embedding packed geometry")
    output = allocator.empty((count, width, 2), dtype=torch.int32, device=device, purpose="Ultra device exact integer embedding activity")
    library.ultra_device_embedding_base(output, signs, strengths, shape, threads=count * width)
    for page in _pages(matrix, 0, matrix.rows, column, width, ids=ids):
        endpoints, signs, strengths = _repeat_buffers(allocator, page, device)
        shape = _u32(allocator, (width, count, len(page)), device, "Ultra independent embedding page geometry")
        library.ultra_device_embedding_repeat(output, endpoints, signs, strengths, shape, error, threads=count * width)
    return output


def _calibration_reserve(resources):
    """Offer calibration only with a real RAM hook, through its own wrapper."""
    from .ultra_native_construction import _Resources
    hooks = resources.hooks if type(resources) is _Resources else resources
    if type(hooks) is ResourceHooks and hooks.reserve is not None:
        # Real constructed owners must enter the backend callback phase when
        # acquiring or releasing; do not bypass it via hooks.acquire.
        return resources.acquire
    return None


def project(owner, values, snapshot, *, transpose, use_bias, capability):
    accelerated = acceleration_enabled()
    owner._require_capability(capability)
    allocator = allocator_for(owner, values.device)
    matrix, device = snapshot.matrix, values.device
    if values.dtype not in _DTYPES: raise ValueError("Ultra MPS projection requires float16/bfloat16/float32 activity")
    returned, batch = matrix.columns if transpose else matrix.rows, math.prod(values.shape[:-1])
    output = allocator.empty((*values.shape[:-1], returned), dtype=values.dtype, device=device,
        purpose="Ultra device packed projection output", zero=True)
    if not batch: return output
    library = _library(allocator, device)
    with _ram(owner, 65536 + ROW_TILE * COLUMN_TILE * 112 + _PARALLEL_PAGE * 256,
            "Ultra device packed projection host transfer window", capability):
        reserve_calibration_ram = _calibration_reserve(owner.resources) if accelerated and device.type == "mps" and not transpose else None
        error = allocator.empty((1,), dtype=torch.int32, device=device, purpose="Ultra device projection finite status", zero=True)
        scale = _scale(allocator, snapshot.scale, device)
        for row in range(0, matrix.rows, ROW_TILE):
            rows = min(ROW_TILE, matrix.rows - row)
            for column in range(0, matrix.columns, COLUMN_TILE):
                columns = min(COLUMN_TILE, matrix.columns - column)
                from .ultra_packed_tile_cache import projection_packed_tile
                with projection_packed_tile(owner, snapshot, allocator, device, row, rows, column, columns,
                        base=_base, transfer=_bytes, original=_PACKED_CACHE_METHODS, capability=capability) as (signs, strengths):
                    for start in range(0, batch, BATCH_TILE):
                        count = min(BATCH_TILE, batch - start)
                        known_library = (accelerated and device.type == "mps" and _LIBRARY_SOURCE_BINDING is not None
                            and _LIBRARY_SOURCE_BINDING[0] == id(library) and _LIBRARY_SOURCE_BINDING[2])
                        direct_project = getattr(library, "ultra_device_direct_project_" + _DTYPES[values.dtype], None) if known_library else None
                        direct_repeat = getattr(library, "ultra_device_direct_repeat_" + _DTYPES[values.dtype], None) if known_library else None
                        from .ultra_direct_activity import direct_activity
                        with direct_activity(allocator, values, start, count, row if transpose else column,
                                rows if transpose else columns, storage=_storage,
                                methods=(_gather, _offsets, _storage, _typed_source), original=_DIRECT_ACTIVITY_METHODS,
                                enabled=callable(direct_project) and callable(direct_repeat),
                                current_owner=owner, snapshot=snapshot) as direct:
                            incoming = (_gather(allocator, library, values, start, count, row if transpose else column,
                                rows if transpose else columns, error) if direct is None else direct[0])
                            width = columns if transpose else rows
                            geometry = ((columns, rows, count, direct[1], direct[2], int(transpose))
                                if direct is not None else (columns, rows, count))
                            outputs = None
                            if (accelerated and batch == 1 and not transpose and not use_bias and device.type == "mps" and (rows, columns) == (32, 256)
                                    and matrix.rows % ROW_TILE == 0 and matrix.columns % COLUMN_TILE == 0):
                                from .ultra_projection_tile_batch import maybe_tile_outputs
                                outputs = maybe_tile_outputs(allocator, count, width, geometry, device,
                                    cpu_geometry=_cpu_u32, original=_ORIGINAL_CPU_U32)
                            if outputs is None:
                                result = allocator.empty((count, width), dtype=torch.float32, device=device,
                                    purpose="Ultra device packed projection activity")
                                shape = _u32(allocator, geometry, device, "Ultra direct packed projection geometry"
                                    if direct is not None else "Ultra device packed projection geometry")
                            else:
                                result, shape = outputs
                                del outputs
                            if direct is not None:
                                direct_project(result, incoming, signs, strengths, shape, error, threads=count * width)
                            else:
                                grouped = False
                                if accelerated and not transpose and device.type == "mps" and _LIBRARY_SOURCE_BINDING is not None and _LIBRARY_SOURCE_BINDING[0] == id(library):
                                    from .ultra_float_projection_kernel import maybe_grouped_float_forward
                                    grouped = maybe_grouped_float_forward(result, incoming, signs, strengths, shape,
                                        columns=columns, rows=rows, samples=count, library=library,
                                        library_source_sha=_LIBRARY_SOURCE_BINDING[1], grouped_source_known=_LIBRARY_SOURCE_BINDING[2],
                                        reserve_calibration_ram=reserve_calibration_ram)
                                if not grouped:
                                    getattr(library, "ultra26_input_gradient_f32" if transpose else "ultra26_forward_f32")(
                                        result, incoming, signs, strengths, shape, threads=count * width)
                            for page in _pages(matrix, row, rows, column, columns):
                                endpoints, parallel_signs, parallel_strengths = _repeat_buffers(allocator, page, device)
                                shape_values = (columns, rows, count, len(page), int(transpose))
                                if direct is not None: shape_values += direct[1:]
                                shape = _u32(allocator, shape_values, device, "Ultra device repeated projection geometry")
                                if direct is not None:
                                    direct_repeat(result, incoming, endpoints, parallel_signs, parallel_strengths, shape, error, threads=count * width)
                                else:
                                    library.ultra_device_repeat_f32(result, incoming, endpoints, parallel_signs, parallel_strengths, shape, error,
                                        threads=count * width)
                            _store(allocator, library, output, result, start, count, column if transpose else row, width, scale, error, add=True)
        if use_bias:
            if snapshot.bias is None or snapshot.bias.shape != (1, matrix.rows): raise ValueError("Ultra device bias geometry differs")
            for column in range(0, matrix.rows, COLUMN_TILE):
                width = min(COLUMN_TILE, matrix.rows - column)
                bias = _integer_rows(allocator, library, snapshot.bias, [0], column, width, device, error)
                for start in range(0, batch, BATCH_TILE):
                    _store(allocator, library, output, bias, start, min(BATCH_TILE, batch - start), column, width, scale, error,
                        add=True, integer=True, broadcast=True)
        _check(error)
    return output


def embedding(owner, indices, snapshot, *, dtype, capability):
    owner._require_capability(capability)
    allocator = allocator_for(owner, indices.device)
    if indices.dtype not in (torch.int32, torch.int64) or indices.layout != torch.strided or dtype not in _DTYPES:
        raise ValueError("Ultra MPS embedding requires strided integer indices and a supported float dtype")
    if snapshot.owner_id != owner.owner_id or snapshot.closed: raise ValueError("Ultra device embedding snapshot is foreign/closed")
    matrix, device = snapshot.matrix, indices.device
    output = allocator.empty((*indices.shape, matrix.columns), dtype=dtype, device=device, purpose="Ultra device packed embedding output")
    if not indices.numel() or not matrix.columns: return output
    library = _library(allocator, device)
    with _ram(owner, 65536 + BATCH_TILE * COLUMN_TILE * 112 + _PARALLEL_PAGE * 256,
            "Ultra device packed embedding host transfer window", capability):
        error = allocator.empty((1,), dtype=torch.int32, device=device, purpose="Ultra device embedding finite status", zero=True)
        scale = _scale(allocator, snapshot.scale, device)
        for start in range(0, indices.numel(), BATCH_TILE):
            count = min(BATCH_TILE, indices.numel() - start)
            ids = _index_page(allocator, library, indices, start, count).cpu().tolist()
            if any(row < 0 or row >= matrix.rows for row in ids): raise ValueError("Ultra device embedding index is out of bounds")
            for column in range(0, matrix.columns, COLUMN_TILE):
                width = min(COLUMN_TILE, matrix.columns - column)
                result = _integer_rows(allocator, library, matrix, ids, column, width, device, error)
                _store(allocator, library, output, result, start, count, column, width, scale, error, add=False, integer=True)
        _check(error)
    return output


def learn_projection(owner, inputs, gradient, snapshot, *, use_bias, capability):
    """Differentiate on MPS, then stream only bounded derivatives to codes."""
    owner._require_capability(capability)
    owner._validate_activity(inputs, snapshot.matrix.columns)
    owner._validate_activity(gradient, snapshot.matrix.rows)
    if inputs.device != gradient.device or inputs.shape[:-1] != gradient.shape[:-1]:
        raise ValueError("Ultra device learning activities must share their batch/device geometry")
    batch = math.prod(inputs.shape[:-1])
    if not batch: return owner._empty_learning_in_phase(snapshot, capability=capability)
    allocator, device = allocator_for(owner, inputs.device), inputs.device
    error = allocator.empty((1,), dtype=torch.int32, device=device, purpose="Ultra device learning finite status", zero=True)
    library = _library(allocator, device)
    def tiles():
        for row in range(0, snapshot.matrix.rows, ROW_TILE):
            rows = min(ROW_TILE, snapshot.matrix.rows - row)
            for column in range(0, snapshot.matrix.columns, COLUMN_TILE):
                columns = min(COLUMN_TILE, snapshot.matrix.columns - column)
                with _ram(owner, 65536 + rows * columns * 32 + BATCH_TILE * (rows + columns) * 24,
                        "Ultra device derivative transfer tile", capability):
                    combined = allocator.empty((rows, columns), dtype=torch.float32, device=device,
                        purpose="Ultra device packed-contact derivative tile", zero=True)
                    for start in range(0, batch, BATCH_TILE):
                        count = min(BATCH_TILE, batch - start)
                        incoming, outgoing = _gradient_gathers(allocator, library, inputs, gradient,
                            start, count, column, columns, row, rows, error)
                        shape = _u32(allocator, (columns, rows, count), device, "Ultra device derivative geometry")
                        library.ultra_device_gradient(combined, incoming, outgoing, shape, error, threads=rows * columns)
                    _check(error)
                    yield row, column, combined.cpu().to(dtype=torch.float64)
    def biases():
        if snapshot.bias is None or snapshot.bias.shape != (1, snapshot.matrix.rows):
            raise ValueError("Ultra device learning bias companion differs from its output geometry")
        for column in range(0, snapshot.matrix.rows, COLUMN_TILE):
            width = min(COLUMN_TILE, snapshot.matrix.rows - column)
            with _ram(owner, 65536 + BATCH_TILE * width * 24, "Ultra device bias derivative transfer tile", capability):
                combined = allocator.empty((1, width), dtype=torch.float32, device=device,
                    purpose="Ultra device packed-bias derivative tile", zero=True)
                for start in range(0, batch, BATCH_TILE):
                    count = min(BATCH_TILE, batch - start)
                    outgoing = _gather(allocator, library, gradient, start, count, column, width, error)
                    shape = _u32(allocator, (width, count), device, "Ultra device bias derivative geometry")
                    library.ultra_device_bias_gradient(combined, outgoing, shape, error, threads=width)
                _check(error)
                yield 0, column, combined.cpu().to(dtype=torch.float64)
    return owner._learn_tiles_in_phase(snapshot, tiles(), bias_tiles=biases() if use_bias else None, capability=capability)


def learn_embedding(owner, indices, gradient, snapshot, *, padding_idx, capability):
    owner._require_capability(capability)
    if (not isinstance(indices, torch.Tensor) or not isinstance(gradient, torch.Tensor)
            or indices.layout != torch.strided or indices.dtype not in (torch.int32, torch.int64)
            or indices.device != gradient.device):
        raise ValueError("Ultra device embedding learning requires integer indices on the gradient device")
    owner._validate_activity(gradient, snapshot.matrix.columns)
    if gradient.shape[:-1] != indices.shape: raise ValueError("Ultra device embedding gradient geometry differs")
    if padding_idx is not None and (type(padding_idx) is not int or not 0 <= padding_idx < snapshot.matrix.rows):
        raise ValueError("Ultra device embedding padding row is invalid")
    if not indices.numel(): return owner._empty_learning_in_phase(snapshot, capability=capability)
    allocator, device = allocator_for(owner, indices.device), indices.device
    error = allocator.empty((1,), dtype=torch.int32, device=device, purpose="Ultra device embedding learning finite status", zero=True)
    library = _library(allocator, device)
    def tiles():
        with _ram(owner, 65536 + indices.numel() * 128, "Ultra sparse device embedding row identities", capability):
            touched = set()
            for start in range(0, indices.numel(), BATCH_TILE):
                ids = _index_page(allocator, library, indices, start, min(BATCH_TILE, indices.numel() - start)).cpu().tolist()
                if any(row < 0 or row >= snapshot.matrix.rows for row in ids): raise ValueError("Ultra device embedding index is out of bounds")
                touched.update(ids)
            for row in sorted(touched):
                if row == padding_idx: continue
                target = allocator.from_cpu(torch.tensor([row], dtype=torch.int64), device=device,
                    purpose="Ultra device embedding target identity")
                for column in range(0, snapshot.matrix.columns, COLUMN_TILE):
                    width = min(COLUMN_TILE, snapshot.matrix.columns - column)
                    with _ram(owner, 65536 + BATCH_TILE * width * 24, "Ultra device sparse embedding derivative transfer", capability):
                        combined = allocator.empty((1, width), dtype=torch.float32, device=device,
                            purpose="Ultra device sparse embedding derivative tile", zero=True)
                        for start in range(0, indices.numel(), BATCH_TILE):
                            count = min(BATCH_TILE, indices.numel() - start)
                            ids = _index_page(allocator, library, indices, start, count)
                            outgoing = _gather(allocator, library, gradient, start, count, column, width, error)
                            shape = _u32(allocator, (width, count), device, "Ultra device sparse embedding derivative geometry")
                            library.ultra_device_embedding_gradient(combined, outgoing, ids, target, shape, error, threads=width)
                        _check(error)
                        yield row, column, combined.cpu().to(dtype=torch.float64)
    return owner._learn_tiles_in_phase(snapshot, tiles(), capability=capability)


__all__ = ["allocator_for", "project", "embedding", "learn_projection", "learn_embedding"]
from .exact_prefix_reuse import register_native_pure_helpers as _register_direct_native_helpers
_register_direct_native_helpers(globals())
