from __future__ import annotations

import math
from collections.abc import Callable
from contextlib import suppress
from functools import wraps
from types import GenericAlias
from typing import TYPE_CHECKING, Any, ClassVar, Concatenate, Self, TypeIs, TypeVar, get_origin

from jetpytools import CustomRuntimeError, CustomTypeError, CustomValueError, FuncExcept, classproperty

from vstools import (
    HoldsVideoFormat,
    Matrix,
    MatrixLike,
    Range,
    RangeLike,
    Transfer,
    TransferLike,
    UndefinedTransferError,
    UnsupportedColorFamilyError,
    UnsupportedMatrixError,
    UnsupportedSubsamplingError,
    VideoFormatLike,
    VSFunctionNoArgs,
    core,
    get_video_format,
    vs,
)

from .abstract import (
    Bobber,
    BobberLike,
    ComplexDescaler,
    ComplexDescalerLike,
    ComplexKernel,
    ComplexKernelLike,
    ComplexScaler,
    ComplexScalerLike,
    CustomComplexKernel,
    CustomComplexKernelLike,
    Descaler,
    DescalerLike,
    Kernel,
    KernelLike,
    Resampler,
    ResamplerLike,
    Scaler,
    ScalerLike,
)
from .abstract.base import BaseScaler, BaseScalerMeta, abstract_kernels, partial_abstract_kernels
from .kernels import Catrom
from .types import Center, LeftShift, Slope, TopShift

__all__ = [
    "BaseMixedScaler",
    "BaseScalerSpecializer",
    "LinearLight",
    "MixedScalerProcess",
    "NoScale",
    "NoScaleLike",
    "ScalerSpecializer",
    "is_complex_descaler_like",
    "is_complex_kernel_like",
    "is_complex_scaler_like",
    "is_custom_complex_kernel_like",
    "is_descaler_like",
    "is_kernel_like",
    "is_noscale_like",
    "is_resampler_like",
    "is_scaler_like",
]


class BaseScalerSpecializerMeta(BaseScalerMeta):
    """
    Meta class for BaseScalerSpecializer to handle specialization logic.
    """

    __specializer__: type[BaseScaler]

    def __new__[MetaSelf: BaseScalerSpecializerMeta](  # noqa: PYI019
        mcls: type[MetaSelf],
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        /,
        *,
        specializer: type[BaseScaler] | None = None,
        **kwargs: Any,
    ) -> MetaSelf:
        if specializer:
            bases = (*bases, specializer)
            namespace["__orig_bases__"] = (*namespace["__orig_bases__"], specializer)

            name += f"[{specializer.__name__}]"

            with suppress(KeyError):
                del namespace["kernel_radius"]

        obj = super().__new__(mcls, name, bases, namespace, **kwargs)

        if specializer:
            obj.__specializer__ = specializer

        return obj

    @property
    def __isspecialized__(self) -> bool:
        return hasattr(self, "__specializer__")


class BaseScalerSpecializer[DefaultScalerT: BaseScaler](BaseScaler, metaclass=BaseScalerSpecializerMeta, abstract=True):
    """
    An abstract base class to provide specialization logic for BaseScaler-like classes.
    """

    __scaler_type_param_name__: ClassVar[str] = "DefaultScalerT"

    if not TYPE_CHECKING:

        def __new__(cls, *args: Any, **kwargs: Any) -> Self:
            if not cls.__isspecialized__:
                cls = get_origin(cls[cls.default_scaler])  # noqa: PLW0642

            return super().__new__(cls, *args, **kwargs)

    def __init__(self, **kwargs: Any) -> None:
        super().__init__()

        for k in kwargs.copy():
            if hasattr(self, k):
                setattr(self, k, kwargs.pop(k))

        self.kwargs = kwargs

    def __class_getitem__(cls, base_scaler: Any) -> GenericAlias:
        """
        Specialize this class with a given scaler kernel.

        Args:
            base_scaler: A BaseScaler type used to specialize this class.

        Returns:
            A new subclass using the provided kernel.
        """
        if isinstance(base_scaler, TypeVar):
            return GenericAlias(cls, (base_scaler,))

        specialized_scaler = BaseScalerSpecializerMeta(
            cls.__name__,
            (cls,),
            cls.__dict__.copy(),
            specializer=base_scaler,
            partial_abstract=base_scaler in partial_abstract_kernels,
            abstract=base_scaler in abstract_kernels,
        )

        return GenericAlias(specialized_scaler, (base_scaler,))

    @property
    def specializer(self) -> type[DefaultScalerT]:
        """
        Returns the effective specializer.

        Returns:
            The effective specializer.
        """
        return self.__class__.__specializer__  # type: ignore[return-value]

    @classproperty.cached
    @classmethod
    def default_scaler(cls) -> type[DefaultScalerT]:
        """
        Retrieve the default scaler type associated with this class.

        This method looks up the type parameter that matches `cls.__scaler_type_param_name__`
        in the class's type parameters (`__type_params__`) or, if not found, in the MRO.

        If no default scaler type is defined, an error is raised.

        Raises:
            CustomRuntimeError: If neither the class nor any of its bases define a type parameter matching
                `__scaler_type_param_name__`.
            CustomRuntimeError: If the type parameter exists but does not specify a default scaler type.

        Returns:
            The default scaler type defined for the class.
        """
        type_param = next(
            (t for t in cls.__dict__.get("__type_params__", ()) if t.__name__ == cls.__scaler_type_param_name__), None
        )

        if type_param is None:
            for base in cls.__mro__:
                type_param = next(
                    (t for t in base.__type_params__ if t.__name__ == cls.__scaler_type_param_name__), None
                )

                if type_param is not None:
                    break
            else:
                raise CustomRuntimeError(
                    f"At least one base class of '{cls.__name__}' must define a "
                    f"default scaler type parameter named '{cls.__scaler_type_param_name__}'.",
                    cls,
                )

        if not isinstance(type_param, TypeVar):
            raise CustomTypeError(f"Expected a TypeVar for scaler type parameter, got {type(type_param).__name__}", cls)

        if type_param.has_default():
            return type_param.__default__

        raise CustomRuntimeError(
            f"'{cls.__name__}' does not define a default scaler type and cannot be instantiated.", cls
        )


class ScalerSpecializer[DefaultScalerT: Scaler](BaseScalerSpecializer[DefaultScalerT], Scaler, abstract=True):
    """
    An abstract base class to provide specialization logic for Scaler-like classes.
    """


class NoScale[DefaultScalerT: Scaler = Catrom](ScalerSpecializer[DefaultScalerT]):
    """
    A utility scaler class that performs no scaling on the input clip.

    If used without a specified scaler, it defaults to inheriting from `Catrom`.
    """

    def scale(
        self,
        clip: vs.VideoNode,
        width: int | None = None,
        height: int | None = None,
        shift: tuple[TopShift, LeftShift] = (0, 0),
        **kwargs: Any,
    ) -> vs.VideoNode:
        """
        Return the input clip unscaled, validating that the dimensions are consistent.

        Args:
            clip: The source clip.
            width: Optional width to validate against the clip's width.
            height: Optional height to validate against the clip's height.
            shift: Subpixel shift (top, left).
            **kwargs: Additional arguments forwarded to the scale function.

        Raises:
            CustomValueError: If `width` or `height` differ from the clip's dimensions.
        """
        width, height = self._wh_norm(clip, width, height)

        if width != clip.width or height != clip.height:
            raise CustomValueError(
                "When using NoScale, `width` and `height` must match the clip's dimensions.",
                self.__class__,
                (width, height),
            )

        if not any(shift) and not kwargs and not self.kwargs:
            return clip

        return super().scale(clip, width, height, shift, **kwargs)

    @classmethod
    def from_scaler(cls, scaler: ScalerLike) -> type[NoScale[Scaler]]:
        """
        Create a specialized NoScale class using a specific scaler.

        Args:
            scaler: A Scaler instance, type or string used as a base for specialization.

        Returns:
            A dynamically created NoScale subclass based on the given scaler.
        """
        return NoScale[Scaler.from_param(scaler)]  # type: ignore[return-value,misc]


type NoScaleLike[_ScalerT: Scaler = Scaler] = str | type[NoScale[_ScalerT]] | NoScale[_ScalerT]
"""
Type alias for anything that can resolve to a NoScale scaler.

This includes:

- A string identifier.
- A class type subclassing [NoScale][vskernels.NoScale].
- An instance of [NoScale][vskernels.NoScale].
"""


class BaseMixedScalerMeta[*BaseScalerTs](BaseScalerSpecializerMeta):
    """
    Meta class for BaseMixedScaler to handle mixed scaling logic.
    """

    __others__: tuple[*BaseScalerTs]

    def __new__(
        mcls,
        name: str,
        bases: tuple[type, ...],
        namespace: dict[str, Any],
        *others: *BaseScalerTs,
        specializer: type[BaseScaler] | None = None,
        **kwargs: Any,
    ) -> BaseMixedScalerMeta[*BaseScalerTs]:
        obj = super().__new__(mcls, name, bases, namespace, specializer=specializer, **kwargs)

        if others:
            obj.__others__ = others
        else:
            for t in namespace["__orig_bases__"]:
                if (os := getattr(t, "__others__", ())) or (
                    isinstance(t, GenericAlias) and (os := getattr(t.__origin__, "__others__", ()))
                ):
                    obj.__others__ = os
                    break
            else:
                obj.__others__ = ()  # type: ignore[assignment]

        return obj


class BaseMixedScaler[DefaultScalerT: BaseScaler, *BaseScalerTs](
    BaseScalerSpecializer[DefaultScalerT], metaclass=BaseMixedScalerMeta, abstract=True
):
    """
    An abstract base class to provide mixed or chained scaling for BaseScaler-like classes.
    """

    @classproperty
    @classmethod
    def _others(cls) -> tuple[*BaseScalerTs]:
        # Workaround as we can't specify the bound values of a TypeVarTuple yet
        return tuple(o() for o in cls.__others__)  # type: ignore[operator]

    def __class_getitem__(cls, scalers: Any) -> GenericAlias:
        """
        Specialize this class with a given scaler kernel.

        Args:
            base_scaler: A BaseScaler type(s) used to specialize this class.

        Returns:
            A new subclass using the provided kernel.
        """
        if isinstance(scalers, tuple):
            specializer, *others = scalers
        else:
            specializer = scalers
            others = ()

        if isinstance(specializer, TypeVar):
            cls.__others__ = tuple(others) or cls.__others__
            return GenericAlias(cls, (specializer, *cls.__others__))

        mixed_spe = BaseMixedScalerMeta(
            cls.__name__,
            (cls,),
            cls.__dict__.copy(),
            *others,
            specializer=specializer,
            partial_abstract=specializer in partial_abstract_kernels,
            abstract=specializer in abstract_kernels,
        )

        return GenericAlias(mixed_spe, (specializer, *others))


class MixedScalerProcess[DefaultScalerT: Scaler, *BaseScalerTs](
    BaseMixedScaler[DefaultScalerT, *BaseScalerTs], Scaler, abstract=True
):
    """
    An abstract class for chained scaling with an additional processing step.
    """

    def __init__(self, *, function: VSFunctionNoArgs, **kwargs: Any) -> None:
        """
        Initialize the MixedScalerProcess.

        Args:
            function: A function to apply on the scaling pipeline.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(**kwargs)

        self.function = function


class LinearLight:
    """
    Process a clip in linear light, with an optional sigmoid curve.

    - The way in (`linearize`) reads the transfer, range and matrix of the input from its frame props.
      Frames without a usable `_Transfer` prop use `transfer`, and YUV frames without `_Matrix` use `matrix`.
    - The way back (`delinearize`) uses the `transfer` given here, and `matrix` for YUV outputs.

    Supported formats are GRAY, RGB and YUV 4:4:4.
    Subsampled YUV is refused, because the chroma planes would be resampled twice.

    Usage:
        ```py
        ll = LinearLight(Transfer.BT709, sigmoid=True)

        # One call: linearize, run the function, and go back to the input format.
        out = ll.apply(clip, Lanczos().scale, 1920, 1080)

        # Manual steps
        linear = ll.linearize(clip)
        linear = some_filter(linear)
        out = ll.delinearize(linear, clip)


        # Decorator
        @LinearLight(Transfer.BT709)
        def my_filter(clip: vs.VideoNode, strength: float) -> vs.VideoNode: ...
        ```
    """

    __slots__ = ("matrix", "range", "sigmoid", "transfer")

    DEFAULT_SIGMOID: ClassVar[tuple[Slope, Center]] = (6.5, 0.75)
    """Sigmoid (slope, center) used when `sigmoid=True`."""

    def __init__(
        self,
        transfer: TransferLike,
        sigmoid: bool | tuple[Slope, Center] = False,
        *,
        matrix: MatrixLike | None = None,
        range: RangeLike | None = None,
    ) -> None:
        """
        Initialize the linear light configuration.

        Args:
            transfer: Transfer of the source clip.
                It is used for the output clip, and on the way in for frames without a usable `_Transfer` prop.
            sigmoid: Whether to use a sigmoid curve on top of the linear transfer.
                Can be True, False, or a tuple of (slope, center). `True` uses (6.5, 0.75).
                The slope must be in range 1.0-20.0 and the center in range 0.0-1.0 (both inclusive).
            matrix: Matrix of the source clip, for YUV 4:4:4. Required for YUV outputs,
                and used on the way in for frames without a usable `_Matrix` prop.
            range: Range of the output clip.
                If None, GRAY and RGB clips keep the range of the input, and YUV clips are limited range.

        Raises:
            UndefinedTransferError: If `transfer` is unspecified.
            UnsupportedMatrixError: If `matrix` is RGB or unspecified.
            CustomValueError: If the sigmoid slope or center is out of range.
        """
        self.transfer = Transfer.from_param(transfer, self.__class__)
        self.matrix = None if matrix is None else Matrix.from_param(matrix, self.__class__)
        self.range = None if range is None else Range.from_param(range, self.__class__)

        if self.transfer.is_unspecified:
            raise UndefinedTransferError("`transfer` can't be unspecified.", self.__class__, self.transfer)

        if self.matrix is not None and (self.matrix.is_unspecified or self.matrix is Matrix.RGB):
            raise UnsupportedMatrixError("`matrix` must be a YUV matrix.", self.__class__, self.matrix)

        match sigmoid:
            case False:
                self.sigmoid = None
            case True:
                self.sigmoid = self.DEFAULT_SIGMOID
            case (slope, center):
                if not 1.0 <= slope <= 20.0:
                    raise CustomValueError(
                        "sigmoid slope has to be in range 1.0-20.0 (inclusive).", self.__class__, slope
                    )
                if not 0.0 <= center <= 1.0:
                    raise CustomValueError(
                        "sigmoid center has to be in range 0.0-1.0 (inclusive).", self.__class__, center
                    )
                self.sigmoid = sigmoid

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(transfer={self.transfer!r}, sigmoid={self.sigmoid!r}, "
            f"matrix={self.matrix!r}, range={self.range!r})"
        )

    def __call__[**P](
        self, func: Callable[Concatenate[vs.VideoNode, P], vs.VideoNode], /
    ) -> Callable[Concatenate[vs.VideoNode, P], vs.VideoNode]:
        """
        The decorated function receives the linear clip, and its result is converted back to the input format.

        Args:
            func: Function to run in linear light. The first argument must be the clip.

        Returns:
            The wrapped function.
        """

        @wraps(func)
        def wrapped(clip: vs.VideoNode, /, *args: P.args, **kwargs: P.kwargs) -> vs.VideoNode:
            return self.apply(clip, func, *args, **kwargs)

        return wrapped

    def apply[**P](
        self,
        clip: vs.VideoNode,
        func: Callable[Concatenate[vs.VideoNode, P], vs.VideoNode],
        /,
        *args: P.args,
        **kwargs: P.kwargs,
    ) -> vs.VideoNode:
        """
        Linearize a clip, run a function on it, and convert the result back to the format of the input clip.

        Args:
            clip: Source clip.
            func: Function to run in linear light. It receives the linear clip as its first argument.
            *args: Positional arguments forwarded to `func`.
            **kwargs: Keyword arguments forwarded to `func`.

        Returns:
            The processed clip, in the format of the input clip.
        """
        return self.delinearize(func(self.linearize(clip), *args, **kwargs), clip)

    def linearize(self, clip: vs.VideoNode) -> vs.VideoNode:
        """
        Convert a clip to linear light, then apply the sigmoid curve if enabled.

        The transfer, range and matrix of the input are read from the frame props by resize.
        Frame props win over the fallbacks below:

        - `transfer` is used for frames without a usable `_Transfer` prop.
        - For YUV, `matrix` is used for frames without a usable `_Matrix` prop.
        - For GRAY, the `_Matrix` prop is removed and BT.709 is used.
          zimg needs a YUV matrix to apply a transfer to GRAY, and every YUV matrix gives the same result.

        Args:
            clip: Source clip. GRAY, RGB or YUV 4:4:4.

        Returns:
            32-bit float GRAY (for GRAY inputs) or RGB (for RGB and YUV inputs) clip in linear light.
        """
        self._check_linear_light_format(clip.format, self.linearize)

        # resize reads the frame props first.
        # The *_in values are only used when a prop is missing.
        if clip.format.color_family is vs.GRAY:
            gray = clip.std.RemoveFrameProps("_Matrix")

            if gray.gpu_resident:
                # core.resize's GPU path doesn't support transfer conversions that don't pass through RGB.
                rgb = core.std.ShufflePlanes([gray, gray, gray], [0, 0, 0], vs.RGB)
                linear = core.resize.Point(
                    rgb,
                    format=vs.RGBS,
                    transfer_in=self.transfer,
                    transfer=Transfer.LINEAR,
                    range_in=Range.LIMITED,
                )
                linear = core.std.ShufflePlanes(linear, 0, vs.GRAY)
            else:
                linear = core.resize.Point(
                    gray,
                    format=vs.GRAYS,
                    transfer_in=self.transfer,
                    transfer=Transfer.LINEAR,
                    matrix_in=Matrix.BT709,
                    matrix=Matrix.BT709,
                )
        else:
            matrix_in = dict[str, Any]()
            if clip.format.color_family is vs.YUV and self.matrix is not None:
                matrix_in["matrix_in"] = self.matrix

            linear = core.resize.Point(
                clip,
                format=vs.RGBS,
                transfer_in=self.transfer,
                transfer=Transfer.LINEAR,
                **matrix_in,
            )

        if self.sigmoid:
            slope, center, offset, scale = self._sigmoid_coefs(self.sigmoid)
            linear = core.zexpr.Expr(linear, f"{center} 1 {slope} / 1 x 0 1 clamp {scale} * {offset} + / 1 - log * -")

        return linear

    def delinearize(self, clip: vs.VideoNode, format: int | VideoFormatLike | HoldsVideoFormat, /) -> vs.VideoNode:
        """
        Remove the sigmoid curve if enabled, then convert a linear clip to `transfer`.

        Args:
            clip: Linear clip returned by `linearize`, after processing.
            format: Output format. Usually the source clip.
                It must be GRAY if `clip` is GRAY, and RGB or YUV 4:4:4 otherwise.

        Returns:
            The clip in the given format, with `transfer`, and `matrix` for YUV outputs.
            GRAY outputs copy the `_Matrix` prop of `format` when it is a clip or a frame,
            and have no `_Matrix` prop otherwise.
        """
        func = self.delinearize
        fmt = get_video_format(format)

        UnsupportedColorFamilyError.check(clip, (vs.GRAY, vs.RGB), func)
        self._check_linear_light_format(fmt, func)

        if (clip.format.color_family is vs.GRAY) != (fmt.color_family is vs.GRAY):
            raise UnsupportedColorFamilyError(
                func,
                fmt,
                clip,
                "The output format must be {correct} like the linear clip, not {wrong}.",
            )

        if fmt.color_family is vs.YUV:
            if self.matrix is None:
                raise CustomValueError("`matrix` must be passed for YUV outputs.", func)
            matrix_args: dict[str, Any] = {"matrix": self.matrix}
        elif self.matrix is not None:
            raise CustomValueError("`matrix` can only be used with YUV outputs.", func, self.matrix)
        elif fmt.color_family is vs.GRAY:
            clip = clip.std.RemoveFrameProps("_Matrix")
            matrix_args = {"matrix_in": Matrix.BT709, "matrix": Matrix.BT709}
        else:
            matrix_args = {}

        if self.sigmoid:
            slope, center, offset, scale = self._sigmoid_coefs(self.sigmoid)
            clip = core.zexpr.Expr(clip, f"1 1 {slope} {center} x 0 1 clamp - * exp + / {offset} - {scale} /")

        if fmt.color_family is vs.GRAY and clip.gpu_resident:
            rgb = core.std.ShufflePlanes([clip, clip, clip], [0, 0, 0], vs.RGB)
            out = core.resize.Point(
                rgb,
                format=fmt.replace(color_family=vs.RGB),
                transfer_in=Transfer.LINEAR,
                transfer=self.transfer,
                range_in=Range.LIMITED,
                range=self.range,
            )
            out = core.std.ShufflePlanes(out, 0, vs.GRAY)
        else:
            out = core.resize.Point(
                clip,
                format=fmt,
                transfer_in=Transfer.LINEAR,
                transfer=self.transfer,
                range=self.range,
                **matrix_args,
            )

        if fmt.color_family is vs.GRAY:
            if isinstance(format, vs.VideoNode):
                out = core.std.CopyFrameProps(out, format, "_Matrix")
            elif isinstance(format, vs.VideoFrame):
                out = (
                    out.std.RemoveFrameProps("_Matrix")
                    if (matrix := format.props.get("_Matrix")) is None
                    else out.std.SetFrameProps(_Matrix=matrix)
                )
            else:
                out = out.std.RemoveFrameProps("_Matrix")

        return out

    @staticmethod
    def _sigmoid_coefs(sigmoid: tuple[Slope, Center]) -> tuple[float, float, float, float]:
        slope, center = sigmoid
        offset = 1.0 / (1 + math.exp(slope * center))
        scale = 1.0 / (1 + math.exp(slope * (center - 1))) - offset

        return slope, center, offset, scale

    @staticmethod
    def _check_linear_light_format(fmt: vs.VideoFormat, func: FuncExcept) -> None:
        if (fmt.subsampling_w, fmt.subsampling_h) != (0, 0):
            raise UnsupportedSubsamplingError(
                func,
                fmt,
                "444",
                "Subsampled YUV clips are not supported, the chroma would be resampled twice. "
                "Input clip must be of {correct} subsampling, not {wrong}.",
            )


def _is_base_scaler_like(obj: Any, base_scaler: type[BaseScaler]) -> bool:
    if isinstance(obj, base_scaler) or (isinstance(obj, BaseScalerMeta) and issubclass(obj, base_scaler)):
        return True

    if isinstance(obj, str):
        try:
            base_scaler.from_param(obj)
            return True
        except base_scaler._err_class:
            pass

    return False


def is_scaler_like(obj: Any) -> TypeIs[ScalerLike]:
    """Returns true if obj is a ScalerLike."""
    return _is_base_scaler_like(obj, Scaler)


def is_descaler_like(obj: Any) -> TypeIs[DescalerLike]:
    """Returns true if obj is a DescalerLike."""
    return _is_base_scaler_like(obj, Descaler)


def is_resampler_like(obj: Any) -> TypeIs[ResamplerLike]:
    """Returns true if obj is a ResamplerLike."""
    return _is_base_scaler_like(obj, Resampler)


def is_kernel_like(obj: Any) -> TypeIs[KernelLike]:
    """Returns true if obj is a KernelLike."""
    return _is_base_scaler_like(obj, Kernel)


def is_bobber_like(obj: Any) -> TypeIs[BobberLike]:
    """Returns true if obj is a BobberLike."""
    return _is_base_scaler_like(obj, Bobber)


def is_complex_scaler_like(obj: Any) -> TypeIs[ComplexScalerLike]:
    """Returns true if obj is a ComplexScalerLike."""
    return _is_base_scaler_like(obj, ComplexScaler)


def is_complex_descaler_like(obj: Any) -> TypeIs[ComplexDescalerLike]:
    """Returns true if obj is a ComplexDescalerLike."""
    return _is_base_scaler_like(obj, ComplexDescaler)


def is_complex_kernel_like(obj: Any) -> TypeIs[ComplexKernelLike]:
    """Returns true if obj is a ComplexKernelLike."""
    return _is_base_scaler_like(obj, ComplexKernel)


def is_custom_complex_kernel_like(obj: Any) -> TypeIs[CustomComplexKernelLike]:
    """Returns true if obj is a CustomComplexKernelLike."""
    return _is_base_scaler_like(obj, CustomComplexKernel)


def is_noscale_like[ScalerT: Scaler](obj: Any, specializer: type[ScalerT] = Scaler) -> TypeIs[NoScaleLike[ScalerT]]:  # type: ignore[assignment]
    """
    Returns true if obj is a NoScaleLike.
    """
    if isinstance(obj, NoScale):
        return isinstance(obj.specializer, specializer)

    if isinstance(obj, str):
        try:
            NoScale.from_param(obj)
            return True
        except NoScale._err_class:
            return False

    if isinstance(obj, GenericAlias):
        obj = get_origin(obj)

    if isinstance(obj, BaseScalerSpecializerMeta) and issubclass(obj, NoScale):
        return (obj.__isspecialized__ and issubclass(obj.__specializer__, specializer)) or issubclass(
            obj.default_scaler, specializer
        )

    return False
