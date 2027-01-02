from __future__ import annotations

from math import ceil
from typing import TYPE_CHECKING, Any, ClassVar

from jetpytools import CustomValueError, fallback, to_arr

from vskernels.types import BorderHandling, SampleGridModel
from vstools import Sar, TransferLike, core, get_video_format, vs

from ..abstract import ComplexScaler
from ..types import Center, LeftShift, Slope, TopShift

if TYPE_CHECKING:
    from ..util import LinearLight

__all__ = [
    "EwaBicubic",
    "EwaGinseng",
    "EwaHann",
    "EwaHanning",
    "EwaJinc",
    "EwaLanczos",
    "EwaLanczos4Sharpest",
    "EwaLanczosSharp",
    "EwaRobidoux",
    "EwaRobidouxSharp",
    "Placebo",
]


class Placebo(ComplexScaler, abstract=True):
    """
    Abstract Placebo scaler class.

    This class and its subclasses depend on [vszip.Resample](https://github.com/dnjulek/vapoursynth-zip/wiki/Resample),
    which runs on the Vulkan GPU (`vnode:gpu`).
    """

    _kernel: ClassVar[str]
    """Name of the Placebo kernel."""

    _static_kernel_radius: ClassVar[int] = 2

    scale_function = core.lazy.vszip.Resample

    def __init__(
        self,
        radius: float | None = None,
        b: float | None = None,
        c: float | None = None,
        clamp: float | None = None,
        blur: float | None = None,
        taper: float | None = None,
        antiring: float | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the scaler with optional arguments.

        Keyword arguments passed during initialization are automatically injected here,
        unless explicitly overridden by the arguments provided at call time.
        Only arguments that match named parameters in this method are injected.

        Parameters left as `None` use the filter preset's built-in defaults.

        Args:
            radius: Overrides the filter kernel radius. Has no effect if the filter kernel is not resizeable.
            b: The 'b' parameter for bicubic interpolation (`param1`).
            c: The 'c' parameter for bicubic interpolation (`param2`).
            clamp: Clamping factor for negative weights in range `[0, 1]`.
                `0.0` disables clamping; `1.0` clamps all negative lobes.
            blur: Kernel blur multiplier in range `[0, 100]`. `0.0` resets to neutral `1.0`.
            taper: Kernel taper factor in range `[0, 1]`. Flattens the kernel's center.
            antiring: Anti-ringing strength in range `[0, 1]`.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        self.radius = radius
        self.b = b
        self.c = c
        self.clamp = clamp
        self.blur = blur
        self.taper = taper
        self.antiring = antiring
        super().__init__(**kwargs)

    def scale(
        self,
        clip: vs.VideoNode,
        width: int | None = None,
        height: int | None = None,
        # ComplexScaler adds shift per planes
        shift: tuple[TopShift | list[TopShift], LeftShift | list[LeftShift]] = (0, 0),
        *,
        # `linear` and `sigmoid` from LinearScaler
        linear: TransferLike | LinearLight | None = None,
        sigmoid: bool | tuple[Slope, Center] = False,
        # `border_handling`, `sample_grid_model`, `sar`, and `keep_ar` from KeepArScaler
        border_handling: int = BorderHandling.MIRROR,
        sample_grid_model: int = SampleGridModel.MATCH_EDGES,
        sar: Sar | bool = False,
        keep_ar: bool = False,
        # ComplexScaler adds blur
        blur: float | None = None,
        **kwargs: Any,
    ) -> vs.VideoNode:
        """
        Scale a clip to the given resolution, with aspect ratio and linear light support.

        Keyword arguments passed during initialization are automatically injected here,
        unless explicitly overridden by the arguments provided at call time.
        Only arguments that match named parameters in this method are injected.

        If a `format` is provided, only a change in chroma subsampling is allowed.
        Other format characteristics (bit depth, sample type, color family, etc.) must match the source clip.

        Args:
            clip: The source clip. Must be 8/16-bit integer, 16-bit half float, or 32-bit float (Gray/YUV/RGB).
            width: Target width (defaults to clip width if None).
            height: Target height (defaults to clip height if None).
            shift: Subpixel shift (top, left) applied during scaling. If a tuple is provided, it is used uniformly. If a
                list is given, the shift is applied per plane.
            linear: Transfer of the clip, used to linearize it before scaling.
                Can also be a [LinearLight][vskernels.LinearLight] object,
                which also takes the matrix of a YUV 4:4:4 clip.
                Only GRAY, RGB and YUV 4:4:4 clips can be linearized.
            sigmoid: Whether to use sigmoid transfer curve. Requires `linear`.
                Can be True, False, or a tuple of (slope, center). `True` applies the defaults values (6.5, 0.75).
                Keep in mind sigmoid slope has to be in range 1.0-20.0 (inclusive)
                and sigmoid center has to be in range 0.0-1.0 (inclusive).
            border_handling: Method for handling image borders during sampling.
            sample_grid_model: Model used to align sampling grid.
            sar: Sample aspect ratio to assume.
            keep_ar: Whether to adjust dimensions to preserve aspect ratio.
            blur: Amount of blur to apply during scaling.

        Returns:
            Scaled clip (GPU-resident), optionally aspect-corrected and linearized.
        """
        if fmt := fallback(kwargs.get("format"), self.kwargs.get("format"), False):
            fmt = get_video_format(fmt)

            if (
                clip.format.color_family != fmt.color_family
                or clip.format.num_planes != fmt.num_planes
                or clip.format.sample_type != fmt.sample_type
                or clip.format.bits_per_sample != fmt.bits_per_sample
            ):
                raise CustomValueError("Only YUV subsampling scaling is supported.", self.__class__, fmt.name)

            if fmt != clip.format:
                shift = (to_arr(shift[0]), to_arr(shift[1]))

        return super().scale(
            clip,
            width,
            height,
            shift,
            linear=linear,
            sigmoid=sigmoid,
            border_handling=border_handling,
            sample_grid_model=sample_grid_model,
            sar=sar,
            keep_ar=keep_ar,
            blur=blur,
            **kwargs,
        )

    def get_scale_args(
        self,
        clip: vs.VideoNode,
        shift: tuple[TopShift, LeftShift] = (0, 0),
        width: int | None = None,
        height: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        kwargs.pop("format", None)

        base_args: dict[str, Any] = {
            "sx": kwargs.pop("src_left", shift[1]),
            "sy": kwargs.pop("src_top", shift[0]),
            "width": width,
            "height": height,
            "filter": self._kernel,
            "linearize": False,
            "sigmoidize": False,
        }

        for k, v in (
            ("radius", self.radius),
            ("param1", self.b),
            ("param2", self.c),
            ("clamp", self.clamp),
            ("taper", self.taper),
            ("blur", self.blur),
            ("antiring", self.antiring),
        ):
            if v is not None:
                base_args[k] = v

        return base_args | self.kwargs | kwargs

    @ComplexScaler.cachedproperty
    def kernel_radius(self) -> int:
        if self.radius is not None:
            return ceil(self.radius)

        return self._static_kernel_radius

    def _pretty_string(self, **attrs: Any) -> str:
        params = {
            k: round(v, 3)
            for k, v in (
                ("radius", self.radius),
                ("b", self.b),
                ("c", self.c),
                ("clamp", self.clamp),
                ("blur", self.blur),
                ("taper", self.taper),
                ("antiring", self.antiring),
            )
            if v is not None
        }
        return super()._pretty_string(**params | attrs)


class EwaBicubic(Placebo):
    """
    Ewa Bicubic resizer.
    """

    _kernel = "ewa_robidoux"
    _static_kernel_radius = 2

    def __init__(self, b: float = 0.0, c: float = 0.5, radius: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the scaler with specific 'b' and 'c' parameters and optional arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            b: The 'b' parameter for bicubic interpolation.
            c: The 'c' parameter for bicubic interpolation.
            radius: Overrides the filter kernel radius.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        if radius is None:
            radius = 1 if (b, c) == (0, 0) else 2

        super().__init__(radius, b, c, **kwargs)


class EwaLanczos(Placebo):
    """
    Ewa Lanczos resizer.
    """

    _kernel = "ewa_lanczos"
    _static_kernel_radius = 4

    def __init__(self, radius: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the kernel with an optional radius and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, **kwargs)


class EwaLanczosSharp(Placebo):
    """Ewa Lanczos Sharp resizer."""

    _kernel = "ewa_lanczossharp"
    _static_kernel_radius = 4

    def __init__(self, radius: float | None = None, blur: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the kernel with optional radius, blur, and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            blur: Overrides the kernel blur multiplier. Defaults to the preset blur.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, blur=blur, **kwargs)


class EwaLanczos4Sharpest(Placebo):
    """Ewa Lanczos 4 Sharpest resizer."""

    _kernel = "ewa_lanczos4sharpest"
    _static_kernel_radius = 5

    def __init__(
        self,
        radius: float | None = None,
        blur: float | None = None,
        antiring: float | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Initialize the kernel with optional radius, blur, antiring, and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            blur: Overrides the kernel blur multiplier. Defaults to the preset blur.
            antiring: Overrides the anti-ringing strength. Defaults to the preset anti-ringing.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, blur=blur, antiring=antiring, **kwargs)


class EwaJinc(Placebo):
    """
    Ewa Jinc resizer.
    """

    _kernel = "ewa_jinc"
    _static_kernel_radius = 4

    def __init__(self, radius: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the kernel with an optional radius and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, **kwargs)


class EwaGinseng(Placebo):
    """
    Ewa Ginseng resizer.
    """

    _kernel = "ewa_ginseng"
    _static_kernel_radius = 4

    def __init__(self, radius: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the kernel with an optional radius and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, **kwargs)


class EwaHann(Placebo):
    """
    Ewa Hann resizer.
    """

    _kernel = "ewa_hann"
    _static_kernel_radius = 4

    def __init__(self, radius: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the kernel with an optional radius and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, **kwargs)


class EwaHanning(Placebo):
    """
    Ewa Hanning resizer.
    """

    _kernel = "ewa_hanning"
    _static_kernel_radius = 4

    def __init__(self, radius: float | None = None, **kwargs: Any) -> None:
        """
        Initialize the kernel with an optional radius and keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            radius: Overrides the filter kernel radius. Defaults to the preset radius.
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(radius, None, None, **kwargs)


class EwaRobidoux(Placebo):
    """
    Ewa Robidoux resizer.
    """

    _kernel = "ewa_robidoux"
    _static_kernel_radius = 2

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize the kernel with optional keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(None, None, None, **kwargs)


class EwaRobidouxSharp(Placebo):
    """
    Ewa Robidoux Sharp resizer.
    """

    _kernel = "ewa_robidouxsharp"
    _static_kernel_radius = 2

    def __init__(self, **kwargs: Any) -> None:
        """
        Initialize the kernel with optional keyword arguments.

        These keyword arguments are automatically forwarded to the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs] methods but only if the method explicitly accepts
        them as named parameters.
        If the same keyword is passed to both `__init__` and one of the
        [implemented_funcs][vskernels.BaseScaler.implemented_funcs], the one passed to `func` takes precedence.

        Args:
            **kwargs: Keyword arguments that configure the internal scaling behavior.
        """
        super().__init__(None, None, None, **kwargs)
