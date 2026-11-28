"""Keep compact checkpoint bytes out of the unchanged native kernel ABI."""
from .mini_littlebit import MiniLayout, expand_payload


def kernel_layout(layout):
    if layout.scale_group == 1:
        return layout
    return MiniLayout(layout.rows, layout.cols, layout.ranks)


def kernel_payload(layout, payload):
    return payload if layout.scale_group == 1 else expand_payload(layout, payload)
