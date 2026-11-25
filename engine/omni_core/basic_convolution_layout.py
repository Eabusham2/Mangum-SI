"""Closed convolution DATA/geometry for Basic's separate CPU ABI6 slice.

No Torch, factory, view, live issuer, learned bytes, allocation or execution
authority. Numeric zero padding only; the declaration cannot claim whole-brain
coverage. Compression groups are flat128, independent of convolution groups.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import struct

from .basic_ternary_codec import iter_pack_scales
from .basic_ternary_layout import BasicOwnerLayout, MAX_SAFE_INTEGER


BASIC_CONVOLUTION_ABI = 6
BASIC_CONVOLUTION_GEOMETRY_VERSION = 1
BASIC_CONVOLUTION_GEOMETRY_WORDS = 25
CONVOLUTION_KINDS = tuple("conv" + ("-transpose" if transposed else "") + str(dimensions) + "d"
    for transposed in (False, True) for dimensions in (1, 2, 3))


def _integer(value, label, minimum=0):
    if type(value) is not int or not minimum <= value <= MAX_SAFE_INTEGER:
        raise ValueError("Basic convolution " + label + " must be an exact safe integer")
    return value


def _sum(left, right, label):
    return _integer(left + right, label)


def _product(values, label):
    result = 1
    for value in values:
        result = _integer(result * value, label)
    return result


def _spatial(value, dimensions, label, minimum=0):
    if type(value) is int:
        values = (value,) * dimensions
    elif type(value) in (tuple, list) and len(value) == dimensions:
        values = tuple(value)
    else:
        raise ValueError("Basic convolution " + label + " needs its exact numeric spatial axes")
    return tuple(_integer(item, label, minimum) for item in values)


def _name(value):
    if (type(value) is not str or not value or len(value) > 480
            or any(not part or not (part.isidentifier() or part.isdecimal()) for part in value.split("."))):
        raise ValueError("Basic convolution needs an exact qualified module path")
    return value


@dataclass(frozen=True)
class BasicConvolutionDeclaration:
    module_name: str
    dimensions: int
    transposed: bool
    in_channels: int
    out_channels: int
    kernel_size: object
    stride: object = 1
    padding: object = 0
    dilation: object = 1
    groups: int = 1
    bias: bool = True
    output_padding: object = 0
    shared_scale: float | None = None
    padding_mode: str = "zeros"

    def __post_init__(self):
        _name(self.module_name)
        if type(self.dimensions) is not int or self.dimensions not in (1, 2, 3):
            raise ValueError("Basic convolution dimensions must be exactly1,2 or3")
        if type(self.transposed) is not bool or type(self.bias) is not bool:
            raise ValueError("Basic convolution transpose/bias must be exact booleans")
        for name in ("in_channels", "out_channels", "groups"):
            _integer(getattr(self, name), name, 1)
        if self.in_channels % self.groups or self.out_channels % self.groups:
            raise ValueError("Basic convolution channels must divide into their exact groups")
        if type(self.padding_mode) is not str or self.padding_mode != "zeros":
            raise ValueError("Basic convolution ABI6 supports numeric zero padding only")
        for name, minimum in (("kernel_size", 1), ("stride", 1), ("padding", 0),
                ("dilation", 1), ("output_padding", 0)):
            object.__setattr__(self, name, _spatial(getattr(self, name), self.dimensions, name, minimum))
        if (not self.transposed and any(self.output_padding)
                or self.transposed and any(extra >= max(step, rate)
                    for extra, step, rate in zip(self.output_padding, self.stride, self.dilation))):
            raise ValueError("Basic convolution has unsupported output padding geometry")
        layout = self.weight_layout
        scale = math.sqrt(3.0 / (layout.rows + layout.columns)) if self.shared_scale is None else self.shared_scale
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            raise ValueError("Basic convolution shared scale must be finite and positive")
        encoded = b"".join(iter_pack_scales((scale,), 1, chunk_bytes=2))
        object.__setattr__(self, "shared_scale", struct.unpack("<e", encoded)[0])

    @property
    def kind(self):
        return "conv" + ("-transpose" if self.transposed else "") + str(self.dimensions) + "d"

    @property
    def kernel_count(self):
        return _product(self.kernel_size, "kernel volume")

    @property
    def weight_layout(self):
        kernel = self.kernel_count
        return (BasicOwnerLayout(_product((self.out_channels, kernel), "transposed rows"), self.in_channels // self.groups)
            if self.transposed else BasicOwnerLayout(self.out_channels,
                _product((self.in_channels // self.groups, kernel), "standard columns")))

    @property
    def owner_name(self):
        return self.module_name + ".owner"

    @property
    def bias_owner_name(self):
        return self.module_name + ".bias_values.owner" if self.bias else None


def validate_convolution_declaration(value):
    if type(value) is not BasicConvolutionDeclaration:
        raise TypeError("Basic convolution declaration needs its exact immutable DATA type")
    # Revalidate fields instead of treating a frozen object as live authority.
    expected = BasicConvolutionDeclaration(value.module_name, value.dimensions, value.transposed,
        value.in_channels, value.out_channels, value.kernel_size, value.stride, value.padding, value.dilation,
        value.groups, value.bias, value.output_padding, value.shared_scale, value.padding_mode)
    if value != expected:
        raise ValueError("Basic convolution declaration changed its canonical normalized DATA")
    return value.owner_name, value.weight_layout, b"".join(iter_pack_scales((value.shared_scale,), 1, chunk_bytes=2))


def convolution_bias_declaration(value):
    """Derived existing table DATA only; this does not construct a table/view."""
    validate_convolution_declaration(value)
    if not value.bias:
        return None
    from .basic_table_layout import BasicTableDeclaration
    return BasicTableDeclaration(value.module_name + ".bias_values", "embedding", 1,
        value.out_channels, value.shared_scale, initial_level=0)


def convolution_declaration_from_constructor(module_name, dimensions, transposed, arguments, keywords):
    """Parse the six real signatures as DATA; no configurable native backend."""
    if type(transposed) is not bool or type(arguments) is not tuple or type(keywords) is not dict:
        raise TypeError("Basic convolution needs its exact original constructor arguments")
    fields = (("in_channels", "out_channels", "kernel_size", "stride", "padding", "output_padding",
        "groups", "bias", "dilation", "padding_mode") if transposed else
        ("in_channels", "out_channels", "kernel_size", "stride", "padding", "dilation", "groups", "bias", "padding_mode"))
    if len(arguments) > len(fields):
        raise TypeError("Basic convolution has too many positional constructor fields")
    values = dict(zip(fields, arguments))
    allowed = fields + ("scale", "online_learning_rate") + (() if transposed else ("_output_padding",))
    for name, item in keywords.items():
        if name not in allowed or name in values:
            raise TypeError("Basic convolution has unknown or duplicate constructor fields")
        values[name] = item
    if not {"in_channels", "out_channels", "kernel_size"} <= set(values):
        raise TypeError("Basic convolution is missing its actual constructor dimensions")
    rate = values.pop("online_learning_rate", 1.0)
    if type(rate) not in (int, float) or rate != 1.0:
        raise ValueError("Basic convolution learning belongs to the actual enclosing Step")
    values["shared_scale"] = values.pop("scale", None)
    if "_output_padding" in values:
        values["output_padding"] = values.pop("_output_padding")
    return BasicConvolutionDeclaration(module_name, dimensions, transposed, **values)


@dataclass(frozen=True)
class BasicConvolutionGeometry:
    declaration: BasicConvolutionDeclaration
    batch: int
    input_shape: tuple
    output_shape: tuple = field(init=False)
    input_elements: int = field(init=False)
    output_elements: int = field(init=False)

    def __post_init__(self):
        declaration = self.declaration
        validate_convolution_declaration(declaration)
        _integer(self.batch, "batch")
        shape = _spatial(self.input_shape, declaration.dimensions, "input shape", 1)
        object.__setattr__(self, "input_shape", shape)
        output = []
        for size, kernel, step, pad, rate, extra in zip(shape, declaration.kernel_size,
                declaration.stride, declaration.padding, declaration.dilation, declaration.output_padding):
            reach = _product((rate, kernel - 1), "dilated kernel")
            twice_pad = _product((2, pad), "double padding")
            if declaration.transposed:
                expanded = _sum(_sum(_sum(_product((size - 1, step), "expanded input"), reach,
                    "expanded kernel"), extra, "output padding"), 1, "transposed extent")
                extent = expanded - twice_pad
            else:
                padded = _sum(size, twice_pad, "padded input")
                extent = (padded - reach - 1) // step + 1 if padded > reach else 0
            output.append(_integer(extent, "positive output extent", 1))
        object.__setattr__(self, "output_shape", tuple(output))
        input_positions = _product(shape, "input spatial volume")
        output_positions = _product(output, "output spatial volume")
        input_row = _product((declaration.in_channels, input_positions), "input channel volume")
        output_row = _product((declaration.out_channels, output_positions), "output channel volume")
        object.__setattr__(self, "input_elements", _product((self.batch, input_row), "input elements"))
        object.__setattr__(self, "output_elements", _product((self.batch, output_row), "output elements"))
        _product((4, self.input_elements), "input bytes")
        _product((4, self.output_elements), "output bytes")

    def words(self):
        """Version,dims,transpose,batch,Cin,Cout,G then I,K,S,P,D,OP x3.

        Inactive spatial axes are exactly1 except P/OP, which are exactly0.
        Output axes are derived and independently checked by the native ABI.
        """
        declaration = self.declaration
        axes = lambda values, fill: tuple(values) + (fill,) * (3 - declaration.dimensions)
        return (BASIC_CONVOLUTION_GEOMETRY_VERSION, declaration.dimensions, int(declaration.transposed),
            self.batch, declaration.in_channels, declaration.out_channels, declaration.groups,
            *axes(self.input_shape, 1), *axes(declaration.kernel_size, 1), *axes(declaration.stride, 1),
            *axes(declaration.padding, 0), *axes(declaration.dilation, 1), *axes(declaration.output_padding, 0))


def convolution_view_record(value):
    validate_convolution_declaration(value)
    return {"kind": value.kind, "modulePath": value.module_name, "ownerPath": value.owner_name,
        "biasOwnerPath": value.bias_owner_name, "inChannels": value.in_channels, "outChannels": value.out_channels,
        "kernel": list(value.kernel_size), "stride": list(value.stride), "padding": list(value.padding),
        "dilation": list(value.dilation), "groups": value.groups, "bias": value.bias,
        "paddingMode": value.padding_mode, "outputPadding": list(value.output_padding)}


def parse_convolution_view(value, *, shared_scale):
    fields = {"kind", "modulePath", "ownerPath", "biasOwnerPath", "inChannels", "outChannels", "kernel",
        "stride", "padding", "dilation", "groups", "bias", "paddingMode", "outputPadding"}
    if type(value) is not dict or set(value) != fields or type(value["kind"]) is not str or value["kind"] not in CONVOLUTION_KINDS:
        raise ValueError("Basic convolution view has another closed DATA schema")
    if type(shared_scale) not in (int, float):
        raise ValueError("Basic convolution restore needs its actual authenticated owner scale, not a default")
    kind = value["kind"]
    result = BasicConvolutionDeclaration(value["modulePath"], int(kind[-2]), "-transpose" in kind,
        value["inChannels"], value["outChannels"], value["kernel"], value["stride"], value["padding"], value["dilation"],
        value["groups"], value["bias"], value["outputPadding"], shared_scale, value["paddingMode"])
    if value != convolution_view_record(result):
        raise ValueError("Basic convolution DATA changed its canonical geometry or owner namespace")
    return result


__all__ = ["BASIC_CONVOLUTION_ABI", "BASIC_CONVOLUTION_GEOMETRY_VERSION", "BASIC_CONVOLUTION_GEOMETRY_WORDS",
    "CONVOLUTION_KINDS", "BasicConvolutionDeclaration", "BasicConvolutionGeometry", "validate_convolution_declaration",
    "convolution_declaration_from_constructor", "convolution_bias_declaration", "convolution_view_record", "parse_convolution_view"]
