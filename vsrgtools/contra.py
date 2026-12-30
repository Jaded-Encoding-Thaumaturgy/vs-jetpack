from __future__ import annotations

from vsexprtools import norm_expr
from vstools import GenericVSFunction, Planes, check_ref_clip, core, vs

from .blur import median_blur, min_blur
from .enum import BlurMatrix
from .rgtools import Repair, repair

__all__ = ["contrasharpening", "contrasharpening_dehalo"]


def contrasharpening(
    flt: vs.VideoNode,
    src: vs.VideoNode,
    radius: int = 1,
    sharp: vs.VideoNode | GenericVSFunction | None = None,
    mode: int | Repair.Mode = repair.Mode.MINMAX_SQUARE3,
    planes: Planes = 0,
) -> vs.VideoNode:
    """
    contra-sharpening: sharpen the denoised clip, but don't add more to any pixel than what was previously removed.
    Script by Didée, at the [VERY GRAINY thread](http://forum.doom9.org/showthread.php?p=1076491#post1076491).

    Args:
        flt: Filtered clip
        src: Source clip
        radius: Spatial radius for sharpening.
        sharp: Optional pre-sharpened clip or function to use.
        mode: Mode of Repair to limit the difference
        planes: Planes to process, defaults to None

    Returns:
        Contrasharpened clip
    """
    check_ref_clip(src, flt, contrasharpening)

    # Damp down remaining spots of the denoised clip
    if sharp:
        sharp = sharp(flt) if callable(sharp) else sharp
        diff_blur = core.std.MakeDiff(sharp, flt, planes)
    else:
        # Difference of a simple kernel blur
        damp = min_blur(flt, radius, planes=planes)
        blurred = BlurMatrix.BINOMIAL(radius)(damp, planes=planes)
        diff_blur = core.std.MakeDiff(damp, blurred, planes)

    # Difference achieved by the filtering
    diff_flt = src.std.MakeDiff(flt, planes)

    # Limit the difference to the max of what the filtering removed locally
    limit = repair(diff_blur, diff_flt, mode, planes)

    # abs(diff) after limiting may not be bigger than before
    # Apply the limited difference (sharpening is just inverse blurring)
    return norm_expr(
        [flt, limit, diff_blur],
        "x y neutral - z neutral - dup1 abs dup1 abs > swap2 ? +",
        planes,
        func=contrasharpening,
    )


def contrasharpening_dehalo(
    flt: vs.VideoNode, src: vs.VideoNode, level: float = 1.4, planes: Planes = 0
) -> vs.VideoNode:
    """
    Contrasharpening for dehalo.

    Args:
        flt: Dehaloed clip
        src: Source clip
        level: Strength level

    Returns:
        Contrasharpened clip
    """
    check_ref_clip(src, flt, contrasharpening_dehalo)

    blur = BlurMatrix.BINOMIAL()(flt, planes)
    blur2 = repair.Mode.MINMAX_SQUARE1(blur, repair.Mode.MINMAX_SQUARE1(blur, median_blur(blur, 2, planes=planes)))

    return norm_expr(
        [flt, src, blur, blur2],
        "x z a - {level} * + x y min x y max clamp",
        planes,
        level=level * 2.5,
        func=contrasharpening_dehalo,
    )
