from collections.abc import Callable
from functools import cached_property
from typing import Any

from vstools import core, vs

from ...abstract import Bobber, ComplexKernel
from ...types import LeftShift, TopShift

__all__ = [
    "ZimgBobber",
    "ZimgComplexKernel",
    "ZimgComplexKernelLike",
]


class _ZimgFunction:
    def __init__(self, name: str) -> None:
        self._name = name

    def __call__(self, clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:
        resize2_only = self._resize2_only_args

        if any(kwargs.get(k) is not None for k in resize2_only):
            return getattr(core.resize2, self._name)(clip, *args, **kwargs)

        for k in resize2_only:
            kwargs.pop(k, None)

        return getattr(core.resize, self._name)(clip, *args, **kwargs)

    def __repr__(self) -> str:
        return f"<_ZimgFunction {self._name}>"

    @cached_property
    def _resize2_only_args(self) -> frozenset[str]:
        resize_params = frozenset(getattr(core.resize, self._name).__signature__.parameters)
        resize2_params = frozenset(getattr(core.resize2, self._name).__signature__.parameters)
        return resize2_params - resize_params


class ZimgBobber(Bobber):
    """
    Abstract scaler class that applies bob deinterlacing using a zimg-based resizer.
    """

    bob_function: Callable[..., vs.VideoNode] = _ZimgFunction("Bob")
    """Bob function called internally when performing bobbing operations."""

    def get_bob_args(
        self,
        clip: vs.VideoNode,
        shift: tuple[TopShift, LeftShift] = (0, 0),
        **kwargs: Any,
    ) -> dict[str, Any]:
        """
        Generate the keyword arguments used for bobbing.

        Args:
            clip: The source clip.
            shift: Subpixel shift (top, left).
            **kwargs: Extra parameters to merge.

        Returns:
            Final dictionary of keyword arguments for the bob function.
        """
        return (
            {"filter": self.__class__.__name__.lower(), "src_top": shift[0], "src_left": shift[1]}
            | self.kwargs
            | kwargs
        )


class ZimgComplexKernel(ComplexKernel, ZimgBobber):
    """
    Combined kernel class that supports complex scaling operations and zimg-based bob deinterlacing.

    This class integrates the full functionality of [ComplexKernel][vskernels.ComplexKernel]—including scaling,
    descaling, resampling, and linear light/aspect ratio handling—with the bobbing capabilities
    of [ZimgBobber][vskernels.ZimgBobber].
    """


type ZimgComplexKernelLike = str | type[ZimgComplexKernel] | ZimgComplexKernel
"""
Type alias for anything that can resolve to a ZimgComplexKernel.

This includes:

- A string identifier.
- A class type subclassing [ZimgComplexKernel][vskernels.ZimgComplexKernel].
- An instance of a [ZimgComplexKernel][vskernels.ZimgComplexKernel].
"""
