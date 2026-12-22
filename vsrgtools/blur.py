from __future__ import annotations

import warnings
from collections.abc import Callable, Generator, Sequence
from contextlib import contextmanager
from functools import partial, reduce
from logging import getLogger
from math import sqrt
from typing import TYPE_CHECKING, Any, Literal, overload

from jetpytools import (
    CustomIntEnum,
    CustomNotImplementedError,
    CustomStrEnum,
    CustomValueError,
    FuncExcept,
    cround,
    normalize_seq,
    to_arr,
)

from vsexprtools import norm_expr
from vskernels import Bilinear, Gaussian, Point, Scaler, ScalerLike
from vstools import (
    ConvMode,
    OneDimConvMode,
    Planes,
    Range,
    SpatialConvMode,
    TempConvMode,
    UnsupportedSampleTypeError,
    VSFunctionNoArgs,
    check_ref_clip,
    core,
    get_plane_sizes,
    gpu_upload,
    join,
    normalize_param_planes,
    normalize_planes,
    split,
    vs,
)

from .enum import BlurMatrix
from .freqs import MeanMode
from .rgtools import vertical_cleaner
from .util import normalize_radius

__all__ = [
    "bilateral",
    "box_blur",
    "flux_smooth",
    "gauss_blur",
    "guided_filter",
    "median_blur",
    "min_blur",
    "sbr",
    "side_box_blur",
]

logger = getLogger(__name__)


def box_blur(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    passes: int = 1,
    mode: OneDimConvMode | TempConvMode = ConvMode.HV,
    planes: Planes = None,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Applies a box blur to the input clip.

    Args:
        clip: Source clip.
        radius: Blur radius (spatial or temporal) Can be a int or a list for per-plane control. Defaults to 1
        passes: Number of times the blur is applied. Defaults to 1
        mode: Convolution mode (horizontal, vertical, both, or temporal). Defaults to HV.
        planes: Planes to process. Defaults to all.

    Raises:
        CustomValueError: If square convolution mode is specified, which is unsupported.

    Returns:
        Blurred clip.
    """
    if isinstance(radius, Sequence):
        return normalize_radius(clip, box_blur, radius, planes, passes=passes, mode=mode, **kwargs)

    if not radius:
        return clip

    if mode == ConvMode.TEMPORAL:
        return BlurMatrix.MEAN(radius, mode=mode)(clip, planes, passes=passes, **kwargs)

    if not TYPE_CHECKING and mode == ConvMode.SQUARE:
        raise CustomValueError("Invalid mode specified", box_blur, mode)

    box_args = (
        planes,
        radius,
        0 if mode == ConvMode.VERTICAL else passes,
        radius,
        0 if mode == ConvMode.HORIZONTAL else passes,
    )

    if clip.gpu_resident:
        return core.std.BoxBlur(clip, *box_args)

    return core.vszip.BoxBlur(clip, *box_args)


def side_box_blur(clip: vs.VideoNode, radius: int = 1, planes: Planes = None) -> vs.VideoNode:
    half_kernel = [(1 if i <= 0 else 0) for i in range(-radius, radius + 1)]

    vrt_filters = [
        partial(core.std.Convolution, matrix=half_kernel, planes=planes, mode=ConvMode.VERTICAL),
        partial(core.std.Convolution, matrix=half_kernel[::-1], planes=planes, mode=ConvMode.VERTICAL),
        partial(box_blur, radius=radius, mode=ConvMode.VERTICAL, planes=planes),
    ]

    hrz_filters = [
        partial(core.std.Convolution, matrix=half_kernel, planes=planes, mode=ConvMode.HORIZONTAL),
        partial(core.std.Convolution, matrix=half_kernel[::-1], planes=planes, mode=ConvMode.HORIZONTAL),
        partial(box_blur, radius=radius, mode=ConvMode.HORIZONTAL, planes=planes),
    ]

    vrt_intermediates = (vrt_flt(clip) for vrt_flt in vrt_filters)
    intermediates = (
        hrz_flt(vrt_intermediate)
        for i, vrt_intermediate in enumerate(vrt_intermediates)
        for j, hrz_flt in enumerate(hrz_filters)
        if not i == j == 2
    )

    return reduce(
        lambda x, y: norm_expr([x, y, clip], "x z - abs y z - abs < x y ?", planes, func=side_box_blur), intermediates
    )


class GaussBlur[**P, R]:
    """
    Class decorator that wraps the [gauss_blur][vsrgtools.blur.gauss_blur] function
    and extends its functionality.

    It is not meant to be used directly.
    """

    type ConcreteBackend = Literal[
        GaussBlur.Backend.CPU, GaussBlur.Backend.GPU, GaussBlur.Backend.CUDA, GaussBlur.Backend.VSFEEL
    ]

    def __init__(self, gauss_blur: Callable[P, R]) -> None:
        self._func = gauss_blur
        self._backend: GaussBlur.ConcreteBackend = GaussBlur.Backend.CPU

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._func(*args, **kwargs)

    class Backend(CustomStrEnum):
        """
        Enum representing available backends on which to run the plugin.
        """

        AUTO = "auto"
        """Select the default backend of the [gauss_blur][vsrgtools.blur.gauss_blur] singleton."""

        CPU = "zimg"
        """Zimg-based Gaussian resizer."""

        GPU = "vszip"
        """Vulkan GPU implementation using `vszip.GaussBlur`. Auto-uploads CPU clips and returns a GPU-resident clip."""

        CUDA = "vszipcu"
        """Deprecated CUDA implementation (`vszipcu`). Use `GaussBlur.Backend.GPU` instead."""

        VSFEEL = "vsfeel"
        """Vulkan GPU implementation using `vsfeel.GaussBlur`."""

        @contextmanager
        def __call__(self) -> Generator[None]:
            """Set this backend for the duration of the context manager."""
            old = gauss_blur.backend
            try:
                gauss_blur.backend = self
                yield
            finally:
                gauss_blur.backend = old

        def resolve(self) -> GaussBlur.ConcreteBackend:
            return gauss_blur.backend if self is GaussBlur.Backend.AUTO else self

    @property
    def backend(self) -> GaussBlur.ConcreteBackend:
        """The default backend for [gauss_blur][vsrgtools.blur.gauss_blur]"""
        return self._backend

    @backend.setter
    def backend(self, value: str) -> None:
        new = GaussBlur.Backend(value)

        if new == GaussBlur.Backend.AUTO:
            raise CustomValueError("Unsupported value as default backend", self, new)

        self._backend = new

    @staticmethod
    def get_sigma(radius: int) -> float:
        """
        Generate a Gaussian sigma value from an intuitive radius.

        This is a shortcut that converts a blur radius to a corresponding sigma value.

        Args:
            radius: Blur radius.

        Returns:
            Gaussian sigma value
        """
        return BlurMatrix.GAUSS.get_sigma(radius)

    @staticmethod
    def from_radius(
        clip: vs.VideoNode,
        radius: int | Sequence[int] = 1,
        mode: OneDimConvMode | TempConvMode = ConvMode.HV,
        planes: Planes = None,
        **kwargs: Any,
    ) -> vs.VideoNode:
        """
        Applies Gaussian blur to a clip from an intuitive radius.

        Args:
            clip: Source clip.
            radius: Size of the kernel in each direction. Automatically determined if not specified.
            mode: Convolution mode (horizontal, vertical, both, or temporal). Defaults to HV.
            planes: Planes to process. Defaults to all.
            **kwargs: Additional arguments passed to the resizer or blur kernel. Specifying `_fast=True` enables fast
                approximation.

        Returns:
            Blurred clip.
        """
        return gauss_blur(clip, [gauss_blur.get_sigma(r) for r in to_arr(radius)], None, mode, planes, **kwargs)

    @staticmethod
    def get_radius(sigma: float) -> int:
        """
        Compute the radius required for a given sigma value.

        Args:
            sigma: Gaussian sigma value.

        Returns:
            Radius.
        """
        return BlurMatrix.GAUSS.get_radius(sigma)


@GaussBlur
def gauss_blur(
    clip: vs.VideoNode,
    sigma: float | Sequence[float] = 0.5,
    radius: int | None = None,
    mode: OneDimConvMode | TempConvMode = ConvMode.HV,
    planes: Planes = None,
    backend: GaussBlur.Backend = GaussBlur.Backend.AUTO,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Applies Gaussian blur to a clip, supporting spatial and temporal modes, and per-plane control.

    Args:
        clip: Source clip.
        sigma: Standard deviation of the Gaussian kernel. Can be a float or a list for per-plane control.
        radius: Size of the kernel in each direction. Automatically determined if not specified.
        mode: Convolution mode (horizontal, vertical, both, or temporal). Defaults to HV.
        planes: Planes to process. Defaults to all.
        backend: The backend to use for processing.
            Set `gauss_blur.backend = gauss_blur.Backend.GPU`
            or use the context manager `with gauss_blur.Backend.GPU(): ...`
            to make the GPU the default backend for all subsequent explicit and implicit calls.
        **kwargs: Additional arguments passed to the backend or blur kernel.
            Specifying `_fast=True` enables fast bilinear approximation.

    Raises:
        CustomValueError: If `mode` is `ConvMode.SQUARE`, which is not supported.
        CustomNotImplementedError: If the GPU backend is selected and `mode` is not `ConvMode.HV`.

    Returns:
        Blurred clip.
    """
    if not TYPE_CHECKING and mode == ConvMode.SQUARE:
        raise CustomValueError("Invalid mode specified", gauss_blur, mode)

    fast = kwargs.pop("_fast", False)
    backend = backend.resolve()
    logger.debug("gauss_blur(): Selecting backend %r", backend)

    if backend != gauss_blur.Backend.CPU:
        if mode != ConvMode.HV:
            raise CustomNotImplementedError(f"GPU-based backends don't support the mode {mode}", gauss_blur)

        nsigma = normalize_param_planes(clip, sigma, planes, 0)

        if backend == gauss_blur.Backend.CUDA:
            warnings.warn(
                "GaussBlur.Backend.CUDA (vszipcu) is deprecated; use GaussBlur.Backend.GPU (vszip.GaussBlur) instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            return core.vszipcu.GaussBlur(clip, nsigma, **{"num_streams": 4} | kwargs)

        if backend == gauss_blur.Backend.VSFEEL:
            return core.vsfeel.GaussBlur(clip, nsigma, **kwargs)

        return core.vszip.GaussBlur(clip, nsigma, **kwargs)

    if isinstance(sigma, Sequence):
        return normalize_radius(clip, gauss_blur, {"sigma": sigma}, planes, radius=radius, mode=mode)

    planes = normalize_planes(clip, planes)

    sigma_constant = 0.9 if fast and not mode.is_temporal else sigma

    if radius is None:
        radius = gauss_blur.get_radius(sigma_constant)

    if not mode.is_temporal:

        def _resize2_blur(plane: vs.VideoNode, sigma: float, taps: int) -> vs.VideoNode:
            resize_kwargs = dict[str, Any]()

            # Downscale approximation can be used by specifying _fast=True
            # Has a big speed gain when taps is large
            if fast:
                wdown, hdown = plane.width, plane.height

                if ConvMode.VERTICAL in mode:
                    hdown = round(max(round(hdown / sigma), 2) / 2) * 2

                if ConvMode.HORIZONTAL in mode:
                    wdown = round(max(round(wdown / sigma), 2) / 2) * 2

                resize_kwargs.update(width=plane.width, height=plane.height)

                plane = core.resize.Bilinear(plane, wdown, hdown)
                sigma = sigma_constant
            else:
                resize_kwargs.update({f"force_{k}": k in mode for k in "hv"})

            return Gaussian(sigma, taps).scale(plane, **resize_kwargs | kwargs)

        if not {*range(clip.format.num_planes)} - {*planes}:
            return _resize2_blur(clip, sigma, radius)

        return join([_resize2_blur(p, sigma, radius) if i in planes else p for i, p in enumerate(split(clip))])

    kernel = BlurMatrix.GAUSS(radius, sigma=sigma, mode=mode, scale_value=1023)

    return kernel(clip, planes, **kwargs)


def min_blur(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    mode: tuple[ConvMode, ConvMode] = (ConvMode.HV, ConvMode.SQUARE),
    planes: Planes = None,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Combines binomial (Gaussian-like) blur and median filtering for a balanced smoothing effect.

    This filter blends the input clip with both a binomial blur and a median blur to achieve
    a "best of both worlds" result — combining the edge-preserving nature of median filtering
    with the smoothness of Gaussian blur. The effect is somewhat reminiscent of a bilateral filter.

    Original concept: <http://avisynth.nl/index.php/MinBlur>

    Args:
        clip: Source clip.
        radius: Radius of blur to apply. Can be a single int or a list for per-plane control.
        mode: A tuple of two convolution modes:

               - First element: mode for binomial blur.
               - Second element: mode for median blur.
            Defaults to (HV, SQUARE).

        planes: Planes to process. Defaults to all.
        **kwargs: Additional arguments passed to the binomial blur.

    Returns:
        Clip with MinBlur applied.
    """
    planes = normalize_planes(clip, planes)

    if isinstance(radius, Sequence):
        return normalize_radius(clip, min_blur, radius, planes)

    mode_blur, mode_median = normalize_seq(mode, 2)

    blurred = BlurMatrix.BINOMIAL(radius, mode=mode_blur)(clip, planes=planes, **kwargs)
    median = median_blur(clip, radius, mode_median, planes=planes)

    return MeanMode.MEDIAN([clip, blurred, median], planes=planes)


def sbr(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    mode: ConvMode = ConvMode.HV,
    blur: BlurMatrix | Sequence[float] | vs.VideoNode | VSFunctionNoArgs = BlurMatrix.BINOMIAL,
    blur_diff: BlurMatrix | Sequence[float] | VSFunctionNoArgs = BlurMatrix.BINOMIAL,
    planes: Planes = None,
    *,
    func: FuncExcept | None = None,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    A helper function for high-pass filtering a blur difference, inspired by an AviSynth script by Didée.

    <https://forum.doom9.org/showthread.php?p=1584186#post1584186>

    Args:
        clip: Source clip.
        radius: Specifies the size of the blur kernels if `blur` or `blur_diff` is a BlurMatrix enum. Default to 1.
        mode: Specifies the convolution mode. Defaults to horizontal + vertical.
        blur: Blur kernel to apply to the original clip. Defaults to binomial.
        blur_diff: Blur kernel to apply to the difference clip. Defaults to binomial.
        planes: Which planes to process. Defaults to all.
        func: Function returned for custom error handling. This should only be set by VS package developers.
        **kwargs: Additional arguments passed to blur kernel call.

    Returns:
        Sbr'd clip.
    """
    func = func or sbr

    if isinstance(radius, Sequence):
        return normalize_radius(clip, sbr, list(radius), planes)

    def _apply_blur(
        clip: vs.VideoNode, blur: BlurMatrix | Sequence[float] | vs.VideoNode | VSFunctionNoArgs
    ) -> vs.VideoNode:
        if isinstance(blur, Sequence):
            return BlurMatrix.custom(blur, mode)(clip, planes, **kwargs)

        if isinstance(blur, BlurMatrix):
            return blur(radius, mode=mode)(clip, planes, **kwargs)

        blurred = blur(clip) if callable(blur) else blur

        return blurred

    planes = normalize_planes(clip, planes)

    blurred = _apply_blur(clip, blur)

    diff = clip.std.MakeDiff(blurred, planes=planes)
    blurred_diff = _apply_blur(diff, blur_diff)

    return norm_expr(
        [clip, diff, blurred_diff],
        "y z - D1! y neutral - D2! D1@ D2@ xor x x D1@ abs D2@ abs < D1@ D2@ ? - ?",
        planes=planes,
        func=func,
    )


@overload
def median_blur(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    mode: SpatialConvMode = ConvMode.SQUARE,
    planes: Planes = None,
    *,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


@overload
def median_blur(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    mode: Literal[ConvMode.SQUARE] = ...,
    planes: Planes = None,
    smart: Literal[True] = ...,
    threshold: float | Sequence[float] | None = None,
    scalep: bool = True,
    *,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


@overload
def median_blur(
    clip: vs.VideoNode,
    radius: int = 1,
    mode: Literal[ConvMode.TEMPORAL] = ...,
    planes: Planes = None,
    *,
    scenechange: bool = False,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


@overload
def median_blur(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    mode: ConvMode = ConvMode.SQUARE,
    planes: Planes = None,
    smart: bool = False,
    threshold: float | Sequence[float] | None = None,
    scalep: bool = True,
    scenechange: bool = False,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


def median_blur(
    clip: vs.VideoNode,
    radius: int | Sequence[int] = 1,
    mode: ConvMode = ConvMode.SQUARE,
    planes: Planes = None,
    smart: bool = False,
    threshold: float | Sequence[float] | None = None,
    scalep: bool = True,
    scenechange: bool = False,
    func: FuncExcept | None = None,
) -> vs.VideoNode:
    """
    Applies a median blur to the clip using spatial or temporal neighborhood.

    - In temporal mode, each pixel is replaced by the median across multiple frames.
    - In spatial modes, each pixel is replaced with the median of its 2D neighborhood.

    Args:
        clip: Source clip.
        radius: Blur radius per plane (list) or uniform radius (int). Only int is allowed in temporal mode.
        mode: Convolution mode. Defaults to SQUARE.
        planes: Planes to process. Defaults to all.
        smart: Enable [Smart Median by zsmooth](https://github.com/adworacz/zsmooth?tab=readme-ov-file#smart-median),
            thresholded based on a modified form of variance.
        threshold: The variance threshold when ``smart=True``. Pixels with a variance under the threshold are smoothed,
            and over the threshold are returned as is.
        scalep: Parameter scaling when ``smart=True``. If True, all threshold values will be automatically scaled
            from 8-bit range (0-255) to the corresponding range of the input clip's bit depth.
        scenechange: If True, avoid averaging frames over scene changes.
            The user must first invoke [sc_detect][vstools.sc_detect].
        func: Function returned for custom error handling. This should only be set by VS package developers.

    Raises:
        CustomValueError: If a list is passed for radius in temporal mode, which is unsupported
            or if smart=True and mode != ConvMode.SQUARE.

    Returns:
        Median-blurred video clip.
    """
    func = func or median_blur

    if mode == ConvMode.TEMPORAL:
        if not isinstance(radius, int):
            raise CustomValueError("A list of radius isn't supported for ConvMode.TEMPORAL!", func, radius)

        return core.zsmooth.TemporalMedian(clip, radius, planes, scenechange)

    radius = normalize_seq(radius, clip.format.num_planes)

    if smart:
        if mode == ConvMode.SQUARE:
            return core.zsmooth.SmartMedian(clip, radius, threshold, scalep, planes)

        raise CustomValueError("When using SmartMedian, mode should be ConvMode.SQUARE!", func, mode)

    if mode == ConvMode.SQUARE and max(radius) <= 3:
        return core.zsmooth.Median(clip, radius, planes)

    if mode == ConvMode.VERTICAL and max(radius) <= 1:
        return vertical_cleaner(clip, radius, planes)

    return MeanMode.MEDIAN.single(clip, radius, mode, planes=planes, func=func)


class Bilateral[**P, R]:
    """
    Class decorator that wraps the [bilateral][vsrgtools.blur.bilateral] function
    and extends its functionality.

    It is not meant to be used directly.
    """

    type ConcreteBackend = Literal[
        Bilateral.Backend.CPU, Bilateral.Backend.GPU, Bilateral.Backend.DIRECT, Bilateral.Backend.VSFEEL
    ]

    def __init__(self, bilateral_func: Callable[P, R]) -> None:
        self._func = bilateral_func
        self._backend: Bilateral.ConcreteBackend = Bilateral.Backend.CPU

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._func(*args, **kwargs)

    class Backend(CustomStrEnum):
        """
        Enum specifying which backend implementation of the bilateral filter to use.
        """

        AUTO = "auto"
        """
        Select the default backend of the [bilateral][vsrgtools.blur.bilateral] singleton.
        """

        CPU = "vszip"
        """
        Uses `vszip.BilateralRecursive` (formerly `vszip.Bilateral`, based on `bilateral.Bilateral`) — a fast,
        CPU-based recursive bilateral approximation written in Zig.

        Note: Produces different output than `GPU` / `DIRECT`, which use a direct 2D kernel.
        """

        GPU = "gpu"
        """
        Uses `vszip.BilateralDirect` (formerly `vszipcl.Bilateral`, based on `BilateralGPU`) — a direct 2D kernel
        running on Vulkan GPU.

        Automatically uploads CPU clips via `std.GPUUpload()` and returns a GPU-resident clip.
        Note: Produces different output than `CPU` (`BilateralRecursive`).
        """

        DIRECT = "direct"
        """
        Uses `vszip.BilateralDirect` (based on `BilateralGPU`) — a direct 2D kernel without automatic upload/download.

        Runs on CPU for CPU-resident clips, or on Vulkan GPU if the input clip(s) were uploaded via `std.GPUUpload()`.
        Note: Produces different output than `CPU` (`BilateralRecursive`).
        """

        VSFEEL = "vsfeel"
        """
        Vulkan GPU implementation using `vsfeel.Bilateral` (direct 2D kernel, based on `BilateralGPU`).

        Note: Produces different output than `CPU` (`BilateralRecursive`).
        """

        @contextmanager
        def __call__(self) -> Generator[None]:
            """Set this backend for the duration of the context manager."""
            old = bilateral.backend
            try:
                bilateral.backend = self
                yield
            finally:
                bilateral.backend = old

        def resolve(self) -> Bilateral.ConcreteBackend:
            return bilateral.backend if self is Bilateral.Backend.AUTO else self

        def Bilateral(self, clip: vs.VideoNode, *args: Any, **kwargs: Any) -> vs.VideoNode:  # noqa: N802
            """
            Applies the bilateral filter using the plugin associated with the selected backend.

            Args:
                clip: Source clip.
                *args: Positional arguments passed to the selected plugin.
                **kwargs: Keyword arguments passed to the selected plugin.

            Returns:
                Bilaterally filtered clip.
            """
            if self is Bilateral.Backend.CPU:
                return core.vszip.BilateralRecursive(clip, *args, **kwargs)

            if self is Bilateral.Backend.VSFEEL:
                return core.vsfeel.Bilateral(clip, *args, **kwargs)

            if self is Bilateral.Backend.GPU:
                clip = gpu_upload(clip)

                if isinstance(ref := kwargs.get("ref"), vs.VideoNode):
                    kwargs["ref"] = gpu_upload(ref)

            return core.vszip.BilateralDirect(clip, *args, **kwargs)

    @property
    def backend(self) -> Bilateral.ConcreteBackend:
        """The default backend for [bilateral][vsrgtools.blur.bilateral]"""
        return self._backend

    @backend.setter
    def backend(self, value: str) -> None:
        new = Bilateral.Backend(value)

        if new == Bilateral.Backend.AUTO:
            raise CustomValueError("Unsupported value as default backend", self, new)

        self._backend = new


@Bilateral
def bilateral(
    clip: vs.VideoNode,
    ref: vs.VideoNode | None = None,
    sigmaS: float | Sequence[float] | None = None,  # noqa: N803
    sigmaR: float | Sequence[float] | None = None,  # noqa: N803
    planes: Planes = None,
    backend: Bilateral.Backend = Bilateral.Backend.AUTO,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Applies a bilateral filter for edge-preserving and noise-reducing smoothing.

    This filter replaces each pixel with a weighted average of nearby pixels based on both spatial distance
    and pixel intensity similarity.
    It can be used for joint (cross) bilateral filtering when a reference clip is given.

    Example:
        ```py
        blurred = bilateral(clip, ref, 3.0, 0.02, backend=bilateral.Backend.CPU)
        ```

    For more details, see:

      - <https://github.com/dnjulek/vapoursynth-zip/wiki/BilateralRecursive>
      - <https://github.com/dnjulek/vapoursynth-zip/wiki/BilateralDirect>
      - <https://github.com/WolframRhodium/VapourSynth-BilateralGPU>

    Args:
        clip: Source clip.
        ref: Optional reference clip for joint bilateral filtering.
        sigmaS: Spatial sigma (controls the extent of spatial smoothing). Can be a float or per-plane list.
        sigmaR: Range sigma (controls sensitivity to intensity differences). Can be a float or per-plane list.
        planes: Planes to process. Defaults to all.
        backend: The backend to use for processing.
            Set `bilateral.backend = bilateral.Backend.GPU`
            or use the context manager `with bilateral.Backend.GPU(): ...`
            to make the GPU the default backend for all subsequent explicit and implicit calls.
        **kwargs: Additional arguments forwarded to the backend-specific implementation.

    Returns:
        Bilaterally filtered clip.
    """

    backend = backend.resolve()
    logger.debug("bilateral(): Selecting backend %r", backend)

    bilateral_args: dict[str, Any] = {"ref": ref}

    if backend == Bilateral.Backend.CPU:
        bilateral_args |= {"sigmaS": sigmaS, "sigmaR": sigmaR, "planes": normalize_planes(clip, planes)}
    else:
        sigmaS = normalize_param_planes(clip, sigmaS, planes, 0) if sigmaS is not None else sigmaS
        sigmaR = normalize_param_planes(clip, sigmaR, planes, 0) if sigmaR is not None else sigmaR
        bilateral_args |= {"sigma_spatial": sigmaS, "sigma_color": sigmaR}

        if backend != Bilateral.Backend.VSFEEL:
            bilateral_args["planes"] = normalize_planes(clip, planes)

    return backend.Bilateral(clip, **bilateral_args | kwargs)


def flux_smooth(
    clip: vs.VideoNode,
    temporal_threshold: float | Sequence[float] = 7.0,
    spatial_threshold: float | Sequence[float] | None = None,
    planes: Planes = None,
    scalep: bool = True,
) -> vs.VideoNode:
    """
    FluxSmoothT examines each pixel and compares it to the corresponding pixel in the previous and next frames.
    Smoothing occurs if both the previous frame's value and the next frame's value are greater,
    or if both are less than the value in the current frame.

    Smoothing is done by averaging the pixel from the current frame with the pixels from the previous
    and/or next frames, if they are within temporal_threshold.

    FluxSmoothST does the same as FluxSmoothT, except the pixel's eight neighbours from the current frame
    are also included in the average, if they are within spatial_threshold.

    The first and last rows and the first and last columns are not processed by FluxSmoothST.

    Args:
        clip: Clip to process.
        temporal_threshold: Temporal neighbour pixels within this threshold from the current pixel are included in the
            average. Can be specified as an array, with values corresponding to each plane of the input clip. A negative
            value (such as -1) indicates that the plane should not be processed and will be copied from the input clip.
        spatial_threshold: Spatial neighbour pixels within this threshold from the current pixel are included in the
            average. A negative value (such as -1) indicates that the plane should not be processed and will be copied
            from the input clip.
        planes: Which planes to process. Default to all.
        scalep: Parameter scaling. If set to true, all threshold values will be automatically scaled from 8-bit range
            (0-255) to the corresponding range of the input clip's bit depth.

    Returns:
        Smoothed clip.
    """
    if spatial_threshold:
        return core.zsmooth.FluxSmoothST(clip, temporal_threshold, spatial_threshold, planes, scalep)

    return core.zsmooth.FluxSmoothT(clip, temporal_threshold, planes, scalep)


class GuidedFilter[**P, R]:
    """
    Class decorator that wraps the [guided_filter][vsrgtools.blur.guided_filter] function
    and extends its functionality.

    It is not meant to be used directly.
    """

    def __init__(self, guided_filter_func: Callable[P, R]) -> None:
        self._func = guided_filter_func

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._func(*args, **kwargs)

    class Mode(CustomIntEnum):
        ORIGINAL = 0
        """
        Original Guided Filter
        """

        WEIGHTED = 1
        """
        Weighted Guided Image Filter
        """

        GRADIENT = 2
        """
        Gradient Domain Guided Image Filter
        """


# ruff: noqa: N806


@GuidedFilter
def guided_filter(
    clip: vs.VideoNode,
    guidance: vs.VideoNode | None = None,
    radius: int | Sequence[int] | None = None,
    thr: float | Sequence[float] = 1 / 3,
    mode: GuidedFilter.Mode = GuidedFilter.Mode.GRADIENT,
    use_gauss: bool = False,
    planes: Planes = None,
    down_ratio: int = 0,
    downscaler: ScalerLike = Point,
    upscaler: ScalerLike = Bilinear,
) -> vs.VideoNode:
    UnsupportedSampleTypeError.check(clip, vs.FLOAT, guided_filter)

    planes = normalize_planes(clip, planes)

    downscaler = Scaler.ensure_obj(downscaler, guided_filter)
    upscaler = Scaler.ensure_obj(upscaler, guided_filter)

    width, height = clip.width, clip.height

    thr = normalize_seq(thr, clip.format.num_planes)

    size = normalize_seq(
        [220, 225, 225] if Range.from_video(clip, func=guided_filter).is_full else 256, clip.format.num_planes
    )

    thr = [t / s for t, s in zip(thr, size)]

    if radius is None:
        radius = [
            round(max((w - 1280) / 160 + 12, (h - 720) / 90 + 12))
            for w, h in [get_plane_sizes(clip, i) for i in range(clip.format.num_planes)]
        ]

    p = clip
    if guidance:
        check_ref_clip(guidance, clip)
        guidance_clip = g = guidance
    else:
        guidance_clip = g = clip

    radius = normalize_seq(radius, clip.format.num_planes)

    if down_ratio:
        down_w, down_h = cround(width / down_ratio), cround(height / down_ratio)

        p = downscaler.scale(p, down_w, down_h)
        g = downscaler.scale(g, down_w, down_h) if guidance is not None else p

        radius = [cround(rad / down_ratio) for rad in radius]

    blur_filter = (
        partial(gauss_blur, sigma=[rad / 2 * sqrt(2) for rad in radius], planes=planes)
        if use_gauss
        else partial(box_blur, radius=[rad + 1 for rad in radius], planes=planes)
    )

    blur_filter_corr = (
        partial(gauss_blur, sigma=1 / 2 * sqrt(2), planes=planes)
        if use_gauss
        else partial(box_blur, radius=2, planes=planes)
    )

    mean_p = blur_filter(p)
    mean_I = blur_filter(g) if guidance is not None else mean_p

    I_square = norm_expr(g, "x dup *", planes, func=guided_filter)
    corr_I = blur_filter(I_square)
    corr_Ip = blur_filter(norm_expr([g, p], "x y *", planes, func=guided_filter)) if guidance is not None else corr_I

    var_I = norm_expr([corr_I, mean_I], "x y dup * -", planes, func=guided_filter)
    cov_Ip = (
        norm_expr([corr_Ip, mean_I, mean_p], "x y z * -", planes, func=guided_filter) if guidance is not None else var_I
    )

    if mode is GuidedFilter.Mode.ORIGINAL:
        a = norm_expr([cov_Ip, var_I], "x y {thr} + /", planes, thr=thr, func=guided_filter)
    else:
        if set(radius) == {1}:
            var_I_1 = var_I
        else:
            mean_I_1 = blur_filter_corr(g)
            corr_I_1 = blur_filter_corr(I_square)
            var_I_1 = norm_expr([corr_I_1, mean_I_1], "x y dup * -", planes, func=guided_filter)

        if mode is GuidedFilter.Mode.WEIGHTED:
            weight_in = var_I_1
        else:
            weight_in = norm_expr([var_I, var_I_1], "x y * sqrt", planes, func=guided_filter)

        denominator = norm_expr([weight_in], "1 x {eps} + /", planes, eps=1e-06, func=guided_filter)

        denominator = denominator.std.PlaneStats(None, 0)

        weight = norm_expr([weight_in, denominator], "x 1e-06 + y.PlaneStatsAverage *", planes, func=guided_filter)

        if mode is GuidedFilter.Mode.WEIGHTED:
            a = norm_expr([cov_Ip, var_I, weight], "x y {thr} z / + /", planes, thr=thr, func=guided_filter)
        else:
            weight_in = weight_in.std.PlaneStats(None, 0)

            a = norm_expr(
                [cov_Ip, weight_in, weight, var_I],
                "x {thr} 1 1 1 -4 y.PlaneStatsMin y.PlaneStatsAverage 1e-6 - - / "
                "y y.PlaneStatsAverage - * exp + / - * z / + a {thr} z / + /",
                planes,
                thr=thr,
            )

    b = norm_expr([mean_p, a, mean_I], "x y z * -", planes, func=guided_filter)

    mean_a, mean_b = blur_filter(a), blur_filter(b)

    if down_ratio:
        mean_a = upscaler.scale(mean_a, width, height)
        mean_b = upscaler.scale(mean_b, width, height)

    return norm_expr([mean_a, guidance_clip, mean_b], "x y * z +", planes, func=guided_filter)
