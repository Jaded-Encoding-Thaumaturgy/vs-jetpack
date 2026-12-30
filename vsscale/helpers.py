from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache, partial
from logging import getLogger
from math import ceil, floor
from types import NoneType
from typing import TYPE_CHECKING, Any, NamedTuple, Self, overload

from jetpytools import CustomTypeError, CustomValueError, FuncExcept, mod2, mod_x

from vsexprtools import norm_expr
from vskernels import LeftShift, MixedScalerProcess, SampleGridModel, Scaler, ScalerLike, TopShift, is_scaler_like
from vstools import FunctionUtil, Planes, VSFunctionNoArgs, get_w, vs

if TYPE_CHECKING:
    from pyopencl import Device

from .various import ComplexSuperSamplerProcess

__all__ = [
    "CropAbs",
    "CropRel",
    "ScalingArgs",
    "get_gpu",
    "is_gpu_available",
    "pre_ss",
    "pscale_blend",
    "scale_var_clip",
]

logger = getLogger(__name__)


def scale_var_clip(
    clip: vs.VideoNode,
    scaler: Scaler | Callable[[tuple[int, int]], Scaler],
    width: int | Callable[[tuple[int, int]], int] | None,
    height: int | Callable[[tuple[int, int]], int],
    shift: tuple[float, float] | Callable[[tuple[int, int]], tuple[float, float]] = (0, 0),
    debug: bool = False,
) -> vs.VideoNode:
    """
    Scale a variable clip to constant or variable resolution.

    Args:
        clip: Source clip.
        scaler: A scaler instance or a callable that returns a scaler instance.
        width: A width integer or a callable that returns the width. If None, it will be calculated from the height and
            the aspect ratio of the clip.
        height: A height integer or a callable that returns the height.
        shift: Optional top shift, left shift tuple or a callable that returns the shifts. Defaults to no shift.
        debug: If True, the `var_width` and `var_height` props will be added to the clip.

    Returns:
        Scaled clip.
    """
    cached_clips = dict[str, vs.VideoNode]()

    no_accepts_var = list[Scaler]()

    def _eval_scale(f: vs.VideoFrame, n: int) -> vs.VideoNode:
        key = f"{f.width}_{f.height}"

        if key not in cached_clips:
            res = (f.width, f.height)

            norm_scaler = scaler(res) if callable(scaler) else scaler
            norm_shift = shift(res) if callable(shift) else shift
            norm_height = height(res) if callable(height) else height

            if width is None:
                norm_width = get_w(norm_height, f.width / f.height)
            else:
                norm_width = width(res) if callable(width) else width

            part_scaler = partial(norm_scaler.scale, width=norm_width, height=norm_height, shift=norm_shift)

            scaled = clip
            if (scaled.width, scaled.height) != (norm_width, norm_height):
                if norm_scaler not in no_accepts_var:
                    try:
                        scaled = part_scaler(clip)
                    except Exception:  # noqa: BLE001
                        no_accepts_var.append(norm_scaler)

                if norm_scaler in no_accepts_var:
                    const_clip = clip.resize.Point(f.width, f.height)

                    scaled = part_scaler(const_clip)

            if debug:
                scaled = scaled.std.SetFrameProps(var_width=f.width, var_height=f.height)

            cached_clips[key] = scaled

        return cached_clips[key]

    out_clip = clip if callable(width) or callable(height) else clip.std.BlankClip(width, height)

    return out_clip.std.FrameEval(_eval_scale, clip, clip)


type LeftCrop = int
type RightCrop = int
type TopCrop = int
type BottomCrop = int


class CropRel(NamedTuple):
    left: int = 0
    right: int = 0
    top: int = 0
    bottom: int = 0


class CropAbs(NamedTuple):
    width: int
    height: int
    left: int = 0
    top: int = 0

    def to_rel(self, base_clip: vs.VideoNode) -> CropRel:
        return CropRel(
            self.left, base_clip.width - self.width - self.left, self.top, base_clip.height - self.height - self.top
        )


@dataclass(unsafe_hash=True)
class ScalingArgs:
    """Arguments mapped directly 1:1 to `zimg` / `descale` scaling functions."""

    width: int
    """Output width of the target clip, passed directly to `zimg`/`descale`."""
    height: int
    """Output height of the target clip, passed directly to `zimg`/`descale`."""
    src_width: float
    """Width of the source region to (de)scale, passed directly to `zimg`/`descale`."""
    src_height: float
    """Height of the source region to (de)scale, passed directly to `zimg`/`descale`."""
    src_top: float
    """Vertical offset of the source region in pixels, passed directly to `zimg`/`descale`."""
    src_left: float
    """Horizontal offset of the source region in pixels, passed directly to `zimg`/`descale`."""
    mode: str = "hw"
    """
    Scaling axes to include when generating keyword arguments via [kwargs][vsscale.ScalingArgs.kwargs]:

    - `"w"`: only width (`src_width`, `src_left`).
    - `"h"`: only height (`src_height`, `src_top`).
    - `"hw"` or `"wh"`: both width and height.
    """

    def _do(self) -> tuple[bool, bool]:
        return "h" in self.mode.lower(), "w" in self.mode.lower()

    def _up_rate(self, clip: vs.VideoNode | None = None) -> tuple[float, float]:
        if clip is None:
            return 1.0, 1.0

        do_h, do_w = self._do()

        return ((clip.height / self.height) if do_h else 1.0, (clip.width / self.width) if do_w else 1.0)

    def kwargs(self, clip_or_rate: vs.VideoNode | float | None = None, /) -> dict[str, Any]:
        kwargs = dict[str, Any]()

        do_h, do_w = self._do()

        if isinstance(clip_or_rate, (vs.VideoNode, NoneType)):
            up_rate_h, up_rate_w = self._up_rate(clip_or_rate)
        else:
            up_rate_h, up_rate_w = clip_or_rate, clip_or_rate

        if do_h:
            kwargs.update(src_height=self.src_height * up_rate_h, src_top=self.src_top * up_rate_h)

        if do_w:
            kwargs.update(src_width=self.src_width * up_rate_w, src_left=self.src_left * up_rate_w)

        return kwargs

    @overload
    @classmethod
    def from_args(
        cls,
        base_clip: vs.VideoNode,
        height: int,
        width: int | None = None,
        *,
        shift: tuple[TopShift, LeftShift] = ...,
        sample_grid_model: int = SampleGridModel.MATCH_EDGES,
        mode: str = "hw",
    ) -> Self: ...

    @overload
    @classmethod
    def from_args(
        cls,
        base_clip: vs.VideoNode,
        height: float,
        width: float | None = ...,
        base_height: int | None = ...,
        base_width: int | None = ...,
        shift: tuple[TopShift, LeftShift] = ...,
        crop: tuple[LeftCrop, RightCrop, TopCrop, BottomCrop] | CropRel | CropAbs | None = ...,
        sample_grid_model: int = SampleGridModel.MATCH_EDGES,
        mode: str = "hw",
    ) -> Self: ...

    @classmethod
    def from_args(
        cls,
        base_clip: vs.VideoNode,
        height: int | float,  # noqa: PYI041
        width: int | float | None = None,  # noqa: PYI041
        base_height: int | None = None,
        base_width: int | None = None,
        shift: tuple[TopShift, LeftShift] = (0, 0),
        crop: tuple[LeftCrop, RightCrop, TopCrop, BottomCrop] | CropRel | CropAbs | None = None,
        sample_grid_model: int = SampleGridModel.MATCH_EDGES,
        mode: str = "hw",
        **kwargs: Any,
    ) -> Self:
        """
        Compute (de)scaling arguments, centering fractional dimensions within an integer container.

        When fractional dimensions or cropping are used, the target region (`width` x `height`)
        is centered inside `base_width` x `base_height`.

        The resulting `src_top` and `src_left` on the returned `ScalingArgs` start from that centered fractional margin,
        and `shift` is applied as a **relative** offset on top of it (not absolute coordinates).

        Args:
            base_clip: Source clip.
            height: Target (de)scaling height. Casting to float will ensure fractional calculations.
            width: Target (de)scaling width. Casting to float will ensure fractional calculations. If None, it will be
                calculated from the height and the aspect ratio of the base_clip.
            base_height: Integer container height to fit the clip within. If None, defaults to `mod2(ceil(height))`.
            base_width: Integer container width to fit the clip within. If None, defaults to `mod2(ceil(width))`.
            shift: Relative `(top, left)` pixel shift added to the centered fractional margins
                (`margin - floor(margin)`). Values can be negative to shift upward or leftward from center.
            crop: Tuple of cropping values, or relative/absolute crop specification.
            sample_grid_model: Model used to align sampling grid.
            mode: Scaling mode:

                   - "w" means only the width is calculated.
                   - "h" means only the height is calculated.
                   - "hw" or "wh" mean both width and height are calculated.

        Returns:
            ScalingArgs object suitable for scaling functions.
        """
        src_top = kwargs.pop("src_top", None)
        src_left = kwargs.pop("src_left", None)

        if src_top is not None or src_left is not None:
            warnings.warn(
                "`src_top` and `src_left` are deprecated and will be removed in a future version. "
                "Use `shift=(src_top, src_left)` instead.",
                DeprecationWarning,
                stacklevel=2,
            )
            shift = (
                shift[0] if src_top is None else src_top,
                shift[1] if src_left is None else src_left,
            )

        if kwargs:
            raise TypeError(f"{cls.__name__}.from_args() got an unexpected keyword argument {next(iter(kwargs))!r}")

        if crop:
            if isinstance(crop, CropAbs):
                crop = crop.to_rel(base_clip)
            elif not isinstance(crop, CropRel):
                crop = CropRel(*crop)
        else:
            crop = CropRel()

        ratio_height = height / base_clip.height

        if width is None:
            # Integer scaling -> compute width from aspect ratio
            # Fractional scaling -> proportional scaling
            width = get_w(height, base_clip, 2) if isinstance(height, int) else ratio_height * base_clip.width

        ratio_width = width / base_clip.width

        if all(
            [
                isinstance(height, int),
                isinstance(width, int),
                base_height is None,
                base_width is None,
                crop == (0, 0, 0, 0),
                not sample_grid_model,
            ]
        ):
            return cls(int(width), int(height), int(width), int(height), *shift, mode)

        if base_height is None:
            base_height = mod2(ceil(height))

        if base_width is None:
            base_width = mod2(ceil(width))

        y_shift, x_shift = shift

        # half of (container - target), plus cropped portion
        margin_left = (base_width - width) / 2 + ratio_width * crop.left
        margin_right = (base_width - width) / 2 + ratio_width * crop.right
        # Cropped output = container minus floored margins
        cropped_width = base_width - floor(margin_left) - floor(margin_right)

        margin_top = (base_height - height) / 2 + ratio_height * crop.top
        margin_bottom = (base_height - height) / 2 + ratio_height * crop.bottom
        cropped_height = base_height - floor(margin_top) - floor(margin_bottom)

        # Compute src width/height after crop and scaling

        if isinstance(width, int) and crop.left == crop.right == 0:
            # Fully integer width + no crop = source width equals cropped container width
            cropped_src_width = float(cropped_width)
        else:
            # Otherwise scale from cropped source region
            cropped_src_width = ratio_width * (base_clip.width - crop.left - crop.right)

        # Horizontal source offset: fractional remainder + user offset
        cropped_src_left = margin_left - floor(margin_left) + x_shift

        if isinstance(height, int) and crop.top == crop.bottom == 0:
            cropped_src_height = float(cropped_height)
        else:
            cropped_src_height = ratio_height * (base_clip.height - crop.top - crop.bottom)

        cropped_src_top = margin_top - floor(margin_top) + y_shift

        if sample_grid_model:
            sgm = SampleGridModel.from_param(sample_grid_model, cls.from_args)

            # sample_grid_model() adjusts sampling grid and may modify src_top/left and src dimensions
            kw, (cropped_src_top, cropped_src_left) = sgm(
                cropped_src_width,
                cropped_src_height,
                base_clip.width - crop.left - crop.right,
                base_clip.height - crop.top - crop.bottom,
                (cropped_src_top, cropped_src_left),
                {},
            )
            cropped_src_width, cropped_src_height = kw["src_width"], kw["src_height"]

        return cls(
            cropped_width,
            cropped_height,
            cropped_src_width,
            cropped_src_height,
            cropped_src_top,
            cropped_src_left,
            mode,
        )


def pscale_blend(
    clip: vs.VideoNode,
    processed: vs.VideoNode,
    unprocessed: vs.VideoNode | Callable[[], vs.VideoNode],
    pscale: float = 0.0,
    planes: Planes = None,
    func: FuncExcept | None = None,
) -> vs.VideoNode:
    """
    Apply pscale-based error correction/scaling expression.

    This function calculates a blend of the processed clip, the original clip,
    and an unprocessed, re-scaled and downscaled clip to correct downscaling artifacts/ringing.

    The formula evaluated is:
        `y + (1 - pscale) * (x - z)`

    Where:
        - `x` is `clip` (original input clip)
        - `y` is `processed` (processed and downscaled clip)
        - `z` is `unprocessed` (unprocessed and downscaled clip)

    - Behavior of `pscale`:
        - `1.0`: No correction is applied (`y` is returned).
        - `0.5`: The scaling change is blended back at half strength.
        - `0.0`: The scaling change is blended back at full strength.
        - `> 1.0`: Subtracts scaling changes (acts as a low-pass/blur).
        - `< 0.0`: Amplifies scaling changes (acts as a low-quality sharpen).

    Args:
        clip: Original input clip (x).
        processed: Processed and resampled/downscaled clip (y).
        unprocessed: Unprocessed resampled/downscaled clip or a callable that returns it (z).
        pscale: Scale factor/correction strength.
        planes: Planes to process.
        func: Function returned for custom error handling.
    Returns:
        The blended/corrected clip.
    """
    func = func or pscale_blend

    if pscale == 1.0:
        return processed

    if callable(unprocessed):
        unprocessed = unprocessed()

    return norm_expr([clip, processed, unprocessed], f"x z - {1.0 - pscale} * y +", planes, func=func)


@overload
def pre_ss(
    clip: vs.VideoNode,
    function: VSFunctionNoArgs,
    rfactor: float = 2.0,
    sp: type[MixedScalerProcess[Any, Any]] = ComplexSuperSamplerProcess,
    *,
    mod: int = 4,
    pscale: float = 1.0,
    planes: Planes = None,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


@overload
def pre_ss(
    clip: vs.VideoNode,
    *,
    rfactor: float = 2.0,
    sp: MixedScalerProcess[Any, Any],
    mod: int = 4,
    pscale: float = 1.0,
    planes: Planes = None,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


@overload
def pre_ss(
    clip: vs.VideoNode,
    function: VSFunctionNoArgs,
    rfactor: float = 2.0,
    *,
    supersampler: ScalerLike | Callable[[vs.VideoNode, int, int], vs.VideoNode],
    downscaler: ScalerLike | Callable[[vs.VideoNode, int, int], vs.VideoNode],
    mod: int = 4,
    pscale: float = 1.0,
    planes: Planes = None,
    func: FuncExcept | None = None,
) -> vs.VideoNode: ...


def pre_ss(
    clip: vs.VideoNode,
    function: VSFunctionNoArgs | None = None,
    rfactor: float = 2.0,
    sp: type[MixedScalerProcess[Any, Any]] | MixedScalerProcess[Any, Any] = ComplexSuperSamplerProcess,
    supersampler: ScalerLike | Callable[[vs.VideoNode, int, int], vs.VideoNode] | None = None,
    downscaler: ScalerLike | Callable[[vs.VideoNode, int, int], vs.VideoNode] | None = None,
    mod: int = 4,
    pscale: float = 1.0,
    planes: Planes = None,
    func: FuncExcept | None = None,
) -> vs.VideoNode:
    """
    Supersamples the input clip, applies a given function to the higher-resolution version, and then downscales it back to the original resolution.

    This function generalizes the behavior of
    [SuperSamplerProcess][vsaa.deinterlacers.SuperSamplerProcess] and
    [ComplexSuperSamplerProcess][vsscale.various.ComplexSuperSamplerProcess].

    - Examples:
        ```py
        out = pre_ss(clip, lambda clip: cool_function(clip, ...), planes=0)
        ```

        - Passing NNEDI3 as a supersampler:
        ```py
        from vsaa import SuperSamplerProcess

        out = pre_ss(clip, lambda clip: cool_function(clip, ...), SuperSamplerProcess)
        ```
        - This works too:
        ```py
        from vsaa import SuperSamplerProcess

        out = pre_ss(clip, sp=SuperSamplerProcess(function=lambda clip: cool_function(clip, ...)))
        ```

        - Specifying `supersampler` and `downscaler`:
        ```py
        from vskernels import Point

        out = pre_ss(clip, lambda clip: cool_function(clip, ...), supersampler=Point, downscaler=Point, planes=0)
        ```

    Args:
        clip: Source clip.
        function: A function to apply on the supersampled clip.
        rfactor: Scaling factor for supersampling. Defaults to 2.
        sp: A [MixedScalerProcess][vskernels.MixedScalerProcess] instance or class.
            Default is [ComplexSuperSamplerProcess[Lanczos]][vsscale.ComplexSuperSamplerProcess].
            It upscales with [Lanczos][vskernels.Lanczos] and downscales with [Point][vskernels.Point].
        supersampler: Scaler used to upscale the input clip if `sp` is not specified.
        downscaler: Downscaler used for undoing the upscaling done by the supersampler if `sp` is not specified.
        mod: Ensures the supersampled resolution is a multiple of this value. Defaults to 4.
        pscale: Scaling correction strength.
        planes: Which planes to process.
        func: An optional function to use for error handling.

    Returns:
        A clip with the given function applied at higher resolution, then downscaled back.
    """  # noqa: E501
    func_util = FunctionUtil(clip, func or pre_ss, planes)

    args = (
        func_util.work_clip,
        mod_x(func_util.work_clip.width * rfactor, mod),
        mod_x(func_util.work_clip.height * rfactor, mod),
    )

    if isinstance(sp, MixedScalerProcess):
        if pscale != 1.0:
            raise CustomValueError("pscale is not supported when using a MixedScalerProcess!", func_util.func)
        return func_util.return_clip(sp.scale(*args))

    if supersampler and downscaler and function:
        ss = _get_scaled(supersampler, *args, func_util.func)

        processed = function(ss)

        down = _get_scaled(downscaler, processed, clip.width, clip.height, func_util.func)
        down = pscale_blend(
            func_util.work_clip,
            down,
            lambda: _get_scaled(downscaler, ss, clip.width, clip.height, func_util.func),
            pscale,
            func=func_util.func,
        )

        return func_util.return_clip(down)

    if function:
        return pre_ss(clip, sp=sp(function=function), rfactor=rfactor, mod=mod, pscale=pscale, planes=planes, func=func)

    raise CustomTypeError


def _get_scaled(
    scaler: ScalerLike | Callable[[vs.VideoNode, int, int], vs.VideoNode],
    clip: vs.VideoNode,
    width: int,
    height: int,
    func: FuncExcept,
) -> vs.VideoNode:
    return (
        Scaler.ensure_obj(scaler, func).scale(clip, width, height)
        if is_scaler_like(scaler)
        else scaler(clip, width, height)
    )


@cache
def get_gpu(device_id: int = 0) -> Device | None:
    """
    Return the GPU available for the requested device id.
    """
    from pyopencl import device_type, get_platforms

    if not (platforms := get_platforms()):
        logger.debug("No OpenCL platforms found.")
        return None

    try:
        # platform also resolves any software/cpu targets
        # but it doesn't seem like any one platform can have multiple devices
        gpus = [device for device in [pl.get_devices()[0] for pl in platforms] if device.type == device_type.GPU]
    except Exception as e:
        logger.debug(e, exc_info=e)
        return None

    try:
        return gpus[device_id]
    except KeyError:
        raise CustomValueError(f"No GPU found for device_id {device_id}!") from None


def is_gpu_available(device_id: int = 0) -> bool:
    """
    Check if a GPU is available for the requested device id.
    """
    return get_gpu(device_id) is not None
