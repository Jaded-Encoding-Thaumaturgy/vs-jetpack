from __future__ import annotations

from collections.abc import Callable, Sequence
from logging import getLogger
from types import MappingProxyType
from typing import Any, Literal, assert_never

from jetpytools import (
    CustomRuntimeError,
    CustomStrEnum,
    CustomValueError,
    cachedproperty,
    fallback,
    normalize_seq,
)

from vsexprtools import norm_expr
from vskernels import Point
from vstools import (
    BackendEnum,
    Planes,
    Range,
    UnsupportedColorFamilyError,
    UnsupportedVideoFormatError,
    core,
    depth,
    join,
    normalize_param_planes,
    vs,
)

__all__ = ["bm3d", "wnnm"]

logger = getLogger(__name__)


def wnnm(
    clip: vs.VideoNode,
    sigma: float | Sequence[float] = 3.0,
    tr: int | None = None,
    ref: vs.VideoNode | None = None,
    block_size: int | None = None,
    block_step: int | None = None,
    group_size: int | None = None,
    bm_range: int | None = None,
    ps_num: int | None = None,
    ps_range: int | None = None,
    residual: bool | None = None,
    adaptive_aggregation: bool | None = None,
    refine: int = 0,
    merge_factor: float = 0.1,
    planes: Planes = None,
) -> vs.VideoNode:
    """
    WNNM is a denoising algorithm based on block-matching and weighted nuclear norm minimization.

    Block matching, which is popularized by BM3D, finds similar blocks and then stacks together in a 3-D group.
    The similarity between these blocks allows details to be preserved during denoising.

    In contrast to BM3D, which denoises the 3-D group based on frequency domain filtering,
    WNNM utilizes weighted nuclear norm minimization, a kind of low rank matrix approximation.
    Because of this, WNNM exhibits less blocking and ringing artifact compared to BM3D,
    but the computational complexity is much higher. This stage is called collaborative filtering in BM3D.

    For more information:
        - https://github.com/WolframRhodium/VapourSynth-WNNM
        - https://github.com/dnjulek/vapoursynth-zip/wiki/WNNM

    Args:
        clip: The input clip. Must be of 32 bit float format. Each plane is denoised separately.
        sigma: Denoising strength of each plane. Larger values remove more noise but may smooth fine details.
            Accepts either a single float (applied to all planes) or a per-plane sequence.
            The valid range is [0, +inf), though practical values usually fall between **0.35 and 1.0**.
            Values above 4.0 are rarely useful.
        tr: The temporal radius for denoising, valid range [1, 16].
            For each processed frame, (radius * 2 + 1) frames will be requested,
            Increasing radius only increases tiny computational cost in block-matching and aggregation,
            and will not affect collaborative filtering, but the memory consumption can grow quadratically.
            Thus, feel free to use large radius as long as your RAM is large enough.
        ref: Reference clip for block matching. Must be of the same dimensions and format as `clip`.
        block_size: The size of a block is block_size x block_size (the 1st and the 2nd dimension), valid range [1,64].
            A block is the basic processing unit of WNNM, representing a local patch.
            Generally, larger block will be slower, especially in the DCT/IDCT part. While at the same time,
            larger block_size allows you to set larger block_step, resulting in less block to be processed.
            8 is a well-balanced value, both for quality and speed.
        block_step: Sliding step to process every next reference block, valid range [1,block_size].
            Total number of reference blocks to be processed can be calculated approximately by
            (width / block_step) * (height / block_step).
            Smaller step results in processing more reference blocks, and is slower.
        group_size: Maximum number of similar blocks in each group (the 3rd dimension), valid range [1,256].
            Larger value allows more blocks in a single group. Thus, the sparsity in a transformed group raises,
            the filtering will be stronger, and also slower in the DCT/IDCT part.
            When set to 1, no block-matching will be performed and each group only consists of the
            reference block.
        bm_range: Length of the side of the search neighborhood for block-matching, valid range [1, +inf).
            The size of search window is (bm_range * 2 + 1) x (bm_range * 2 + 1).
            Larger is slower, with more chances to find similar patches.
        ps_num: The number of matched locations used for predictive search, valid range [1, group_size].
            Larger value increases the possibility to match more similar blocks,
            with tiny increasing in computational cost.
        ps_range: Length of the side of the search neighborhood for predictive-search block-matching,
            valid range [1, +inf)
        residual: Whether to center blocks before collaborative filtering. Default: False.
        adaptive_aggregation: Whether to aggregate blocks adaptively. Default: True.
        refine: Number of additional refinement iterations to perform.

            A value of 0 corresponds to a single WNNM pass (equivalent to `num_iterations=1`
            in the original implementation).
            Each increment adds another iterative regularization step using the previously denoised result.

            Valid range is [0, +inf).
        merge_factor: Blend factor for merging the last and current iteration during iterative regularization.
        planes: Which planes to process. Default to all.

    Returns:
        Denoised clip.
    """

    sigma = normalize_param_planes(clip, sigma, planes, 0)
    kwargs = dict[str, Any](
        sigma=sigma,
        block_size=block_size,
        block_step=block_step,
        group_size=group_size,
        bm_range=bm_range,
        radius=tr,
        ps_num=ps_num,
        ps_range=ps_range,
        residual=residual,
        adaptive_aggregation=adaptive_aggregation,
        rclip=ref,
    )

    previous = clip
    denoised = core.vszip.WNNM(clip, **kwargs)

    for i in range(refine):
        if i == 0:
            previous = denoised
        else:
            previous = norm_expr([clip, previous, denoised], f"x y - {merge_factor} * z +", planes, func=wnnm)

        denoised = core.vszip.WNNM(previous, **kwargs)

    return denoised


def _clean_keywords(kwargs: dict[str, Any], function: vs.Function) -> dict[str, Any]:
    return {k: v for k, v in kwargs.items() if k in function.__signature__.parameters}


class UnsupportedProfileError(CustomValueError):
    """
    Raised when an unsupported profile is passed.
    """


class BM3D[**P, R]:
    """
    Class decorator that wraps the [bm3d][vsdenoise.blockmatch.bm3d] function
    and extends its functionality.

    It is not meant to be used directly.
    """

    def __init__(self, bm3d_func: Callable[P, R]) -> None:
        self._func = bm3d_func
        self.__name__ = bm3d_func.__name__
        self.__wrapped__ = bm3d_func

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self._func(*args, **kwargs)

    class Backend(BackendEnum):
        """
        Enum representing the available backends for running the BM3D plugin.
        """

        AUTO = "auto"
        """
        Uses the default backend set via `bm3d.Backend.set_default()`.

        When the default is also set to `AUTO`, selects the best available backend in priority order:
        `VULKAN` → `VSZIP_GPU` → `VSZIP_CPU` → `OLD`.
        """

        VULKAN = "bm3dvk2"
        """
        GPU implementation using Vulkan compute from `bm3dvk2` (`vnode:gpu`).

        Supports Gray, RGB, and YUV (including subsampled formats) in 16/32-bit float.
        Automatically uploads CPU clips via `std.GPUUpload()` and returns a GPU-resident clip.
        """

        VSZIP = "vszip"
        """
        Uses `vszip.BM3D` without automatic upload/download.

        Runs on CPU for CPU-resident clips, or on Vulkan GPU if the input clip(s) were uploaded via `std.GPUUpload()`.
        """

        VSZIP_GPU = "vszip_gpu"
        """
        Vulkan GPU implementation using `vszip.BM3D`.

        Automatically uploads CPU clips via `std.GPUUpload()` and returns a GPU-resident clip.
        """

        VSZIP_CPU = "vszip_cpu"
        """
        CPU-based implementation using `vszip.BM3D`.

        Automatically downloads GPU clips via `std.GPUDownload()` and returns a CPU-resident clip.
        """

        OLD = "bm3d"
        """
        Reference `VapourSynth-BM3D` CPU implementation (`bm3d`).

        Automatically downloads GPU clips via `std.GPUDownload()` and returns a CPU-resident clip.
        """

        def resolve(
            self,
        ) -> Literal[
            BM3D.Backend.VULKAN,
            BM3D.Backend.VSZIP,
            BM3D.Backend.VSZIP_GPU,
            BM3D.Backend.VSZIP_CPU,
            BM3D.Backend.OLD,
        ]:
            """
            Resolves the appropriate BM3D backend to use.

            If the current instance is not [AUTO][vsdenoise.blockmatch.BM3D.Backend.AUTO], it returns itself.
            Otherwise, it resolves against the active default backend or selects the best available backend.

            Raises:
                CustomRuntimeError: If no supported BM3D implementation is available on the system.

            Returns:
                The resolved BM3D.Backend to use for processing.
            """
            backend = super().resolve()

            if backend is BM3D.Backend.AUTO:
                has_vulkan = any(device["usable"] for device in core.vulkan_devices)

                if has_vulkan and hasattr(core, "bm3dvk2"):
                    logger.debug("%s: Auto selecting 'BM3D.Backend.VULKAN'", BM3D.Backend.resolve)
                    return BM3D.Backend.VULKAN

                selected = BM3D.Backend.VSZIP_GPU if has_vulkan else BM3D.Backend.VSZIP_CPU
                logger.debug("%s: Auto selecting 'BM3D.Backend.%s'", BM3D.Backend.resolve, selected.name)
                return selected  # type: ignore[return-value]

            return backend

    class Profile(CustomStrEnum):
        """
        Enum representing the available BM3D profiles, each with default parameter settings.

        For more detailed information on these profiles,
        refer to the original [documentation](https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D#profile-default).
        """

        FAST = "fast"
        """
        A profile optimized for maximum processing speed.
        """

        LOW_COMPLEXITY = "lc"
        """
        A profile designed for content with low-complexity noise.
        """

        NORMAL = "np"
        """
        A neutral profile.
        """

        HIGH = "high"
        """
        A profile focused on achieving high-precision denoising.
        """

        VERY_NOISY = "vn"
        """
        A profile tailored for handling very noisy content.
        """

        @cachedproperty
        def config(self) -> MappingProxyType[str, MappingProxyType[str, MappingProxyType[str, Any]]]:
            """
            Retrieves the configuration for each BM3D profile.
            """

            def freeze_dict(d: dict[str, Any]) -> Any:
                """
                Recursively convert all dictionaries into MappingProxyType.
                """
                return MappingProxyType({k: freeze_dict(v) if isinstance(v, dict) else v for k, v in d.items()})

            config = {
                BM3D.Profile.FAST: {
                    "basic": {
                        "spatial": {
                            "block_step": 8,
                            "bm_range": 9,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 8,
                        },
                        "temporal": {
                            "bm_range": 7,
                            "radius": 1,
                            "ps_range": 4,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                    "final": {
                        "spatial": {
                            "block_step": 7,
                            "bm_range": 9,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 8,
                        },
                        "temporal": {
                            "bm_range": 7,
                            "radius": 1,
                            "ps_range": 5,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                },
                BM3D.Profile.LOW_COMPLEXITY: {
                    "basic": {
                        "spatial": {
                            "block_step": 6,
                            "bm_range": 9,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 16,
                        },
                        "temporal": {
                            "bm_range": 9,
                            "radius": 2,
                            "ps_range": 4,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                    "final": {
                        "spatial": {
                            "block_step": 5,
                            "bm_range": 9,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 16,
                        },
                        "temporal": {
                            "bm_range": 9,
                            "radius": 2,
                            "ps_range": 5,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                },
                BM3D.Profile.NORMAL: {
                    "basic": {
                        "spatial": {
                            "block_step": 4,
                            "bm_range": 16,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 16,
                        },
                        "temporal": {
                            "bm_range": 12,
                            "radius": 3,
                            "ps_range": 5,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                    "final": {
                        "spatial": {
                            "block_step": 3,
                            "bm_range": 16,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 32,
                        },
                        "temporal": {
                            "bm_range": 12,
                            "radius": 3,
                            "ps_range": 6,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                },
                BM3D.Profile.HIGH: {
                    "basic": {
                        "spatial": {
                            "block_step": 3,
                            "bm_range": 16,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 16,
                        },
                        "temporal": {
                            "bm_range": 16,
                            "radius": 4,
                            "ps_range": 7,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                    "final": {
                        "spatial": {
                            "block_step": 2,
                            "bm_range": 16,
                            # Only available in OLD and VULKAN
                            "block_size": 8,
                            "group_size": 32,
                        },
                        "temporal": {
                            "bm_range": 16,
                            "radius": 4,
                            "ps_range": 8,
                            # Only available in OLD and VULKAN
                            "group_size": 8,
                        },
                    },
                },
                # Not available in wolfram implementation
                BM3D.Profile.VERY_NOISY: {
                    "basic": {
                        "spatial": {
                            "block_step": 4,
                            "bm_range": 16,
                            "block_size": 8,
                            "group_size": 32,
                        },
                        "temporal": {
                            "bm_range": 12,
                            "radius": 4,
                            "ps_range": 5,
                            # Only available in OLD and VULKAN
                            "group_size": 16,
                        },
                    },
                    "final": {
                        "spatial": {
                            "block_step": 6,
                            "bm_range": 16,
                            "block_size": 11,
                            "group_size": 32,
                        },
                        "temporal": {
                            "bm_range": 12,
                            "radius": 4,
                            "ps_range": 6,
                            # Only available in OLD and VULKAN
                            "group_size": 16,
                        },
                    },
                },
            }
            return freeze_dict(config[self])

        def _get_args(self, radius: int | None, estimate_step: str) -> dict[str, Any]:
            config = self.config[estimate_step]

            args = config["spatial"].copy()

            if radius is None or radius > 0:
                args.update(config["temporal"])

                if radius:
                    args.update(radius=radius)
            else:
                args.update(radius=radius)

            return args

        def basic_args(self, radius: int | None) -> dict[str, Any]:
            """
            Retrieves the arguments for the basic estimate step based on the specified radius.

            Args:
                radius: The temporal radius for denoising. If None, a default value is used.

            Returns:
                A dictionary of arguments for the basic denoising step.
            """
            return self._get_args(radius, "basic")

        def final_args(self, radius: int | None) -> dict[str, Any]:
            """
            Retrieves the arguments for the final estimate step based on the specified radius.

            Args:
                radius: The temporal radius for denoising. If None, a default value is used.

            Returns:
                A dictionary of arguments for the final denoising step.
            """
            return self._get_args(radius, "final")

    matrix_rgb2opp: tuple[float, ...] = (
        1 / 3,
        1 / 3,
        1 / 3,
        1 / 2,
        0,
        -1 / 2,
        1 / 4,
        -1 / 2,
        1 / 4,
    )
    """
    Matrix to convert RGB color space to OPP (Opponent) color space.
    """

    matrix_opp2rgb: tuple[float, ...] = (1, 1, 2 / 3, 1, 0, -4 / 3, 1, -1, 2 / 3)
    """
    Matrix to convert OPP (Opponent) color space back to RGB color space.
    """


@BM3D
def bm3d(
    clip: vs.VideoNode,
    sigma: float | Sequence[float] = 0.5,
    tr: int | Sequence[int | None] | None = None,
    refine: int = 1,
    profile: BM3D.Profile = BM3D.Profile.FAST,
    pre: vs.VideoNode | None = None,
    ref: vs.VideoNode | None = None,
    backend: BM3D.Backend = BM3D.Backend.AUTO,
    basic_args: dict[str, Any] | None = None,
    final_args: dict[str, Any] | None = None,
    planes: Planes = None,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Block-Matching and 3D filtering (BM3D) is a state-of-the-art algorithm for image denoising.

    More information at:
        - https://github.com/HomeOfVapourSynthEvolution/VapourSynth-BM3D/
        - https://github.com/dnjulek/vapoursynth-zip/wiki/BM3D
        - https://github.com/HolyWu/VapourSynth-bm3dvk2

    Example:
        ```py
        denoised = bm3d(clip, 1.25, 1, profile=bm3d.Profile.NORMAL, backend=bm3d.Backend.VULKAN, ...)
        ```

    Args:
        clip: The clip to process. If using BM3D.Backend.OLD, the clip format must be YUV444, RGB, or GRAY,
            as filtering is performed in the OPPonent color space for color formats.
            If using BM3D.Backend.VULKAN (`bm3dvk2`), Gray, RGB, and YUV (including subsampled formats) in
            16/32-bit float are supported natively.
            If using another backend and the clip format is:

               - RGB       -> Processed in OPP format (BM3D algorithm, aka `chroma=False`).
               - YUV444    -> Processed in YUV444 format (CBM3D algorithm, aka `chroma=True`).
               - GRAY      -> Processed as-is.
               - YUVXXX    -> Each plane is processed separately.
        sigma: Strength of denoising. Valid range is [0, +inf). A sequence of up to 3 elements can be used to set
            different sigma values for the Y, U, and V channels. If fewer than 3 elements are given, the last value is
            repeated. Defaults to 0.5.
        tr: The temporal radius for denoising. Valid range is [1, 16]. Defaults to the radius defined by the profile.
        refine: Number of refinement steps.

               * 0 means basic estimate only.
               * 1 means basic estimate with one final estimate.
               * n means basic estimate refined with a final estimate n times.
        profile: The preset profile. Defaults to BM3D.Profile.FAST.
        pre: A pre-filtered clip for the basic estimate. It should be more suitable for block-matching than the input
            clip, and must be of the same format and dimensions. Either `pre` or `ref` can be specified, not both.
            Only supported with BM3D.Backend.OLD. Defaults to None.
        ref: A clip to be used as the basic estimate. It replaces BM3D's internal basic estimate and serves as the
            reference for the final estimate. Must be of the same format and dimensions as the input clip. Either `ref`
            or `pre` can be specified, not both. Defaults to None.
        backend: The backend to use for processing.
            Call `bm3d.Backend.set_default(bm3d.Backend.VULKAN)`
            or use the context manager `with bm3d.Backend.VULKAN(): ...`
            to change the default backend for all subsequent explicit and implicit calls.
        basic_args: Additional arguments to pass to the basic estimate step. Defaults to None.
        final_args: Additional arguments to pass to the final estimate step. Defaults to None.
        planes: Planes to process. Default to all.
        **kwargs: Internal keyword arguments for testing purposes.

    Raises:
        CustomValueError: If both `pre` and `ref` are specified at the same time,
            or if `pre` is used with a backend other than BM3D.Backend.OLD.
        UnsupportedProfileError: If the VERY_NOISY profile is not supported by the selected device type.
        UnsupportedVideoFormatError: If the video format is not supported when using BM3D.Backend.OLD.

    Returns:
        Denoised clip.
    """
    func = kwargs.pop("func", None) or bm3d

    radius_basic, radius_final = normalize_seq(tr, 2)
    nsigma = normalize_param_planes(clip, sigma, planes, 0)

    nbackend = backend.resolve()
    nbasic_args = fallback(basic_args, {})
    nfinal_args = fallback(final_args, {})

    matrix_rgb2opp = kwargs.pop("matrix_rgb2opp", BM3D.matrix_rgb2opp)
    matrix_opp2rgb = kwargs.pop("matrix_opp2rgb", BM3D.matrix_opp2rgb)

    plugins_args = dict[str, Any](
        nsigma=nsigma,
        refine=refine,
        profile=profile,
        radius_basic=radius_basic,
        radius_final=radius_final,
        nbasic_args=nbasic_args,
        nfinal_args=nfinal_args,
    )

    fmt = clip.format

    if ref and pre:
        raise CustomValueError("You cannot specify both 'pre' and 'ref' at the same time.", func)

    if pre is not None and nbackend != BM3D.Backend.OLD:
        raise CustomValueError("The 'pre' argument is only supported with BM3D.Backend.OLD.", func)

    match nbackend:
        case BM3D.Backend.VULKAN:
            if fmt.sample_type != vs.FLOAT or (ref and ref.format.sample_type != vs.FLOAT):
                raise CustomRuntimeError(
                    f"The backend {nbackend} only supports float input.",
                    func,
                    (fmt, ref.format) if ref else fmt,
                )
        case BM3D.Backend.VSZIP | BM3D.Backend.VSZIP_GPU | BM3D.Backend.VSZIP_CPU:
            if profile == BM3D.Profile.VERY_NOISY:
                raise UnsupportedProfileError(
                    "The VERY_NOISY profile is only supported with BM3D.Backend.OLD and BM3D.Backend.VULKAN.", func
                )
            if fmt.bits_per_sample != 32 or (ref and ref.format.bits_per_sample != 32):
                raise CustomRuntimeError(
                    f"The backend {nbackend} only supports 32 bit float input.",
                    func,
                    (fmt, ref.format) if ref else fmt,
                )
        case BM3D.Backend.OLD:
            pass
        case _ as never:
            assert_never(never)

    match nbackend, fmt.color_family:
        # We can pass directly to OLD backend when it's RGB or GRAY input.
        case BM3D.Backend.OLD, vs.RGB | vs.GRAY:
            return _bm3d_old(clip, pre, ref, **plugins_args, **kwargs)

        # bm3dvk2 natively supports Gray, RGB, and YUV (including subsampled formats).
        case BM3D.Backend.VULKAN, vs.RGB | vs.GRAY | vs.YUV:
            return _bm3d_vulkan(clip, ref, **plugins_args, **kwargs)

        # When input is YUV444, we convert to RGB and call the function again.
        # Convert back to YUV after processing.
        case BM3D.Backend.OLD, vs.YUV if fmt.subsampling_w == fmt.subsampling_h == 0:
            point = Point()

            denoised = bm3d(
                point.resample(clip, fmt.replace(color_family=vs.RGB)),
                sigma,
                (radius_basic, radius_final),
                refine,
                profile,
                point.resample(pre, pre.format.replace(color_family=vs.RGB)) if pre else pre,
                point.resample(ref, ref.format.replace(color_family=vs.RGB)) if ref else ref,
                nbackend,
                basic_args,
                final_args,
                **kwargs,
            )

            final = point.resample(denoised, clip, clip)

            if 0 in nsigma:
                orig = clip.std.GPUDownload()
                final = join({p: orig if s == 0 else final for p, s in zip(range(3), nsigma)}, vs.YUV)

            return final

        # Raise format error if we are on OLD backend and it is subsampled YUV.
        case BM3D.Backend.OLD, vs.YUV:
            raise UnsupportedVideoFormatError(
                func,
                clip,
                fmt.replace(subsampling_w=0, subsampling_h=0),
                f"Subsampled YUV formats are not supported with {nbackend}.",
            )

        case BM3D.Backend.OLD | BM3D.Backend.VULKAN, _:
            raise UnsupportedColorFamilyError(func, clip, (vs.RGB, vs.GRAY, vs.YUV))

        # When input is RGB, vszip needs manual conversion to OPP.
        # Convert back to RGB after processing.
        case BM3D.Backend.VSZIP | BM3D.Backend.VSZIP_GPU | BM3D.Backend.VSZIP_CPU, vs.RGB:

            def apply_matrix(clip: vs.VideoNode, matrix: Sequence[float], col_fam: vs.ColorFamily) -> vs.VideoNode:
                return norm_expr(
                    [core.std.ShufflePlanes(clip, [i, i, i], col_fam) for i in range(3)],
                    "x {a} * y {b} * + z {c} * +",
                    a=matrix[0::3],
                    b=matrix[1::3],
                    c=matrix[2::3],
                    func=func,
                )

            clip_opp = apply_matrix(clip, matrix_rgb2opp, vs.YUV)
            ref_opp = apply_matrix(ref, matrix_rgb2opp, vs.YUV) if ref else ref

            denoised = _bm3d_vszip(clip_opp, ref_opp, **plugins_args, backend=nbackend, **kwargs)
            return apply_matrix(denoised, matrix_opp2rgb, vs.RGB)

        # YUVXXX and GRAY inputs.
        # `chroma=True` when YUV444, otherwise it's False.
        case BM3D.Backend.VSZIP | BM3D.Backend.VSZIP_GPU | BM3D.Backend.VSZIP_CPU, _:
            return _bm3d_vszip(
                clip,
                ref,
                **plugins_args,
                backend=nbackend,
                chroma=fmt.subsampling_w == fmt.subsampling_h == 0 and fmt.color_family == vs.YUV,
                **kwargs,
            )

        case _ as never, _:
            assert_never(never)


def _bm3d_old(
    preclip: vs.VideoNode,
    pre: vs.VideoNode | None,
    ref: vs.VideoNode | None,
    nsigma: list[float],
    refine: int,
    profile: BM3D.Profile,
    radius_basic: int | None,
    radius_final: int | None,
    nbasic_args: dict[str, Any],
    nfinal_args: dict[str, Any],
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Internal function for old implementation.
    """
    preclip = preclip.std.GPUDownload()
    if pre is not None:
        pre = pre.std.GPUDownload()
    if ref is not None:
        ref = ref.std.GPUDownload()

    preclip = (
        core.bm3d.RGB2OPP(preclip, preclip.format.sample_type)
        if preclip.format.color_family != vs.GRAY
        else depth(preclip, range_out=Range.FULL)
    )

    if pre:
        pre = (
            core.bm3d.RGB2OPP(pre, pre.format.sample_type)
            if pre.format.color_family != vs.GRAY
            else depth(pre, range_out=Range.FULL)
        )

    if ref:
        ref = (
            core.bm3d.RGB2OPP(ref, ref.format.sample_type)
            if ref.format.color_family != vs.GRAY
            else depth(ref, range_out=Range.FULL)
        )

    if not ref:
        b_args = profile.basic_args(radius_basic) | nbasic_args | kwargs
        r = b_args.get("radius", 0)

        if r > 0:
            basic = core.bm3d.VBasic(preclip, pre, profile, nsigma, matrix=100, **b_args).bm3d.VAggregate(
                r, preclip.format.sample_type
            )
        else:
            b_args.pop("radius", None)
            basic = core.bm3d.Basic(preclip, pre, profile, nsigma, matrix=100, **b_args)
    else:
        basic = ref

    if not refine:
        final = basic
    else:
        f_args = profile.final_args(radius_final) | nfinal_args | kwargs
        r = f_args.get("radius", 0)

        final = basic

        for _ in range(refine):
            if r > 0:
                final = core.bm3d.VFinal(preclip, final, profile, nsigma, matrix=100, **f_args).bm3d.VAggregate(
                    r, preclip.format.sample_type
                )
            else:
                f_args.pop("radius", None)
                final = core.bm3d.Final(preclip, final, profile, nsigma, matrix=100, **f_args)

    if 0 in nsigma:
        final = join({p: preclip if s == 0 else final for p, s in zip(range(3), nsigma)}, vs.YUV)

    return (
        core.bm3d.OPP2RGB(final, preclip.format.sample_type)
        if preclip.format.color_family != vs.GRAY
        else depth(final, range_out=preclip)
    )


def _bm3d_vszip(
    preclip: vs.VideoNode,
    ref: vs.VideoNode | None,
    nsigma: list[float],
    refine: int,
    profile: BM3D.Profile,
    radius_basic: int | None,
    radius_final: int | None,
    backend: Literal[BM3D.Backend.VSZIP, BM3D.Backend.VSZIP_GPU, BM3D.Backend.VSZIP_CPU],
    nbasic_args: dict[str, Any],
    nfinal_args: dict[str, Any],
    chroma: bool = False,
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Internal function for vszip implementation.
    """
    match backend:
        case BM3D.Backend.VSZIP:
            pass
        case BM3D.Backend.VSZIP_GPU:
            preclip = preclip.std.GPUUpload()
            ref = ref if ref is None else ref.std.GPUUpload()
        case BM3D.Backend.VSZIP_CPU:
            preclip = preclip.std.GPUDownload()
            ref = ref if ref is None else ref.std.GPUDownload()
        case _ as never:
            assert_never(never)

    function = core.vszip.BM3D

    if not ref:
        b_args = _clean_keywords(profile.basic_args(radius_basic), function) | nbasic_args | kwargs
        b_args.update(chroma=chroma)

        basic = function(preclip, None, nsigma, **b_args)
    else:
        basic = ref

    if not refine:
        final = basic
    else:
        f_args = _clean_keywords(profile.final_args(radius_final), function) | nfinal_args | kwargs
        f_args.update(chroma=chroma)

        final = basic

        for _ in range(refine):
            final = function(preclip, final, nsigma, **f_args)

    return final


def _bm3d_vulkan(
    preclip: vs.VideoNode,
    ref: vs.VideoNode | None,
    nsigma: list[float],
    refine: int,
    profile: BM3D.Profile,
    radius_basic: int | None,
    radius_final: int | None,
    nbasic_args: dict[str, Any],
    nfinal_args: dict[str, Any],
    **kwargs: Any,
) -> vs.VideoNode:
    """
    Internal function for bm3dvk2 implementation.
    """
    preclip = preclip.std.GPUUpload()
    ref = ref if ref is None else ref.std.GPUUpload()

    function = core.bm3dvk2.BM3D

    if not ref:
        b_args = _clean_keywords(profile.basic_args(radius_basic), function) | nbasic_args | kwargs
        basic = function(preclip, profile=profile.value, sigma=nsigma, **b_args)
    else:
        basic = ref

    if not refine:
        return basic

    f_args = _clean_keywords(profile.final_args(radius_final), function) | nfinal_args | kwargs
    final = basic

    for _ in range(refine):
        final = function(preclip, ref=final, profile=profile.value, sigma=nsigma, **f_args)

    return final
