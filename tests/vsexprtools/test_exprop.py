import math
from collections.abc import Iterable, Sequence
from typing import Any

import pytest
from jetpytools import clamp

from vsexprtools import ExprOp, ExprToken, expr_func, norm_expr
from vstools import Range, core, get_lowest_value, get_peak_value, scale_delta, scale_mask, scale_value, vs


def get_clip_yuv_limited() -> vs.VideoNode:
    return Range.LIMITED.apply(core.std.BlankClip(width=2, height=2, format=vs.YUV420P8))


def test_expr_token_getitem() -> None:
    assert ExprToken.PlaneMax[2] == "z:plane_max"
    assert ExprToken.PlaneMax[26] == "src26:plane_max"


def test_expr_token_legacy_syntax() -> None:
    clip_a = core.std.BlankClip(width=2, height=2, format=vs.GRAYS, color=[0.5], length=1)
    clip_b = core.std.BlankClip(width=2, height=2, format=vs.GRAY8, color=[0], length=1)
    with pytest.warns(DeprecationWarning, match=r"mask_max_y.*y:mask_max"):
        out = norm_expr([clip_a, clip_b], "x mask_max_y *", format=vs.GRAY8)
    assert out.get_frame(0)[0][0, 0] == 128


def test_expr_list() -> None: ...


def test_tuple_expr_list() -> None: ...


def get_clip_int8(color: list[int]) -> vs.VideoNode:
    return core.std.BlankClip(None, 10, 10, vs.YUV420P8, length=10, color=color, keep=True)


def get_clip_fp32(color: list[float]) -> vs.VideoNode:
    return core.std.BlankClip(None, 10, 10, vs.YUV420PS, length=10, color=color, keep=True)


@pytest.mark.parametrize(["color", "expected"], [([0.0, 0.0, 0.0], 0), ([-0.5, -0.5, -0.5], -1), ([0.5, 0.5, 0.5], 1)])
def test_expr_op_str_sgn(color: list[float], expected: Any) -> None:
    clip = get_clip_fp32(color)
    clip = expr_func(clip, f"x {ExprOp.SGN}")

    for f in clip.frames(close=True):
        assert f[0][0, 0] == expected


@pytest.mark.parametrize("color", [[0.0, 0.0, 0.0], [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
def test_expr_op_str_neg(color: list[float]) -> None:
    input_clip = get_clip_fp32(color)
    clip = expr_func(input_clip, f"x {ExprOp.NEG}")

    for f, f_in in zip(clip.frames(close=True), input_clip.frames(close=True)):
        assert f[0][0, 0] == -f_in[0][0, 0]


@pytest.mark.parametrize("color", [[0.0, 0.0, 0.0], [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
def test_expr_op_str_tan(color: list[float]) -> None:
    input_clip = get_clip_fp32(color)
    clip = expr_func(input_clip, f"x {ExprOp.TAN}")

    for f, f_in in zip(clip.frames(close=True), input_clip.frames(close=True)):
        assert f[0][0, 0] == pytest.approx(math.tan(f_in[0][0, 0]))


@pytest.mark.parametrize("color", [[0.0, 0.0, 0.0], [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
def test_expr_op_str_atan(color: list[float]) -> None:
    input_clip = get_clip_fp32(color)
    clip = expr_func(input_clip, f"x {ExprOp.ATAN}")

    for f, f_in in zip(clip.frames(close=True), input_clip.frames(close=True)):
        assert f[0][0, 0] == pytest.approx(math.atan(f_in[0][0, 0]))


@pytest.mark.parametrize("color", [[0.0, 0.0, 0.0], [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
def test_expr_op_str_asin(color: list[float]) -> None:
    input_clip = get_clip_fp32(color)
    clip = expr_func(input_clip, f"x {ExprOp.ASIN}")

    for f, f_in in zip(clip.frames(close=True), input_clip.frames(close=True)):
        assert f[0][0, 0] == pytest.approx(math.asin(f_in[0][0, 0]))


@pytest.mark.parametrize("color", [[0.0, 0.0, 0.0], [-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]])
def test_expr_op_str_acos(color: list[float]) -> None:
    input_clip = get_clip_fp32(color)
    clip = expr_func(input_clip, f"x {ExprOp.ACOS}")

    for f, f_in in zip(clip.frames(close=True), input_clip.frames(close=True)):
        assert f[0][0, 0] == pytest.approx(math.acos(f_in[0][0, 0]))


def test_expr_op_str_ceil(input_clip: vs.VideoNode | None = None) -> None:
    if input_clip is None:
        input_clip = get_clip_fp32([0.5, 0.25, 0.25])
    clip = expr_func(input_clip, f"x {ExprOp.CEIL}")

    for f, f_in in zip(clip.frames(close=True), input_clip.frames(close=True)):
        assert f[0][0, 0] == math.ceil(f_in[0][0, 0])


@pytest.mark.parametrize(
    ["is_float", "color_a", "color_b", "color_mask"],
    [
        (
            True,
            [0.7451596557797295, -0.0897083306063644, -0.04091666168431174],
            [0.07807297537748636, -0.1883522041103517, 0.4003913983861609],
            [0.7994040706646394, 0.41575462854726997, 0.2803351038958446],
        ),
        (
            False,
            [146, 52, 213],
            [73, 125, 111],
            [17, 213, 77],
        ),
    ],
)
def test_expr_op_str_mmg(is_float: bool, color_a: list[Any], color_b: list[Any], color_mask: list[Any]) -> None:
    get_clip = get_clip_fp32 if is_float else get_clip_int8
    clip_a = get_clip(color_a)
    clip_b = get_clip(color_b)
    mask = get_clip(color_mask)
    expr = norm_expr([clip_a, clip_b, mask], f"x y z {ExprOp.MMG}")
    std = core.std.MaskedMerge(clip_a, clip_b, mask)

    for f_expr, f_std in zip(expr.frames(close=True), std.frames(close=True)):
        for i in range(f_expr.format.num_planes):
            assert f_expr[i][0, 0] == pytest.approx(f_std[i][0, 0], 1e-7)


@pytest.mark.parametrize(
    ["is_float", "color_a", "color_b", "t"],
    [
        (
            True,
            [0.4376836998088198, -0.19098552065281704, 0.3494137182200806],
            [0.8609435397529109, -0.2693605227534943, -0.055274461226768934],
            0.595053469921834,
        ),
        (
            False,
            [25, 196, 106],
            [209, 58, 143],
            0.3852455650184188,
        ),
    ],
)
def test_expr_op_str_lerp(is_float: bool, color_a: list[Any], color_b: list[Any], t: float) -> None:
    get_clip = get_clip_fp32 if is_float else get_clip_int8
    clip_a = get_clip(color_a)
    clip_b = get_clip(color_b)

    def lerp(x: float, y: float, z: float) -> float:
        return (1 - z) * x + z * y

    expr = norm_expr([clip_a, clip_b], f"x y {t} {ExprOp.LERP}")

    for f_expr, f_clip_a, f_clip_b in zip(
        expr.frames(close=True), clip_a.frames(close=True), clip_b.frames(close=True)
    ):
        for i in range(f_expr.format.num_planes):
            result = f_expr[i][0, 0]
            expected = lerp(f_clip_a[i][0, 0], f_clip_b[i][0, 0], t)

            if expr.format.sample_type == vs.INTEGER:
                assert result == round(expected)
            else:
                assert result == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize(
    ["is_float", "color"],
    [
        (True, [0.2024082058502097, 0.11259670650840858, 0.11218903003990488]),
        (False, [25, 196, 106]),
    ],
)
@pytest.mark.parametrize(
    "coeffs",
    [
        [0.1463919616766296],
        [0.14764535441465032, 0.965697950149093],
        [0.5570375595288257, 0.46977481882228445, 0.17221700360247472],
        [0.823899580102139, 0.7176968019631801, 0.6786482169639257, 0.6262636707945298],
        [0.8470205375508597, 0.38407658280419255, 0.7566795503906608, 0.864981682467755, 0.023258137939439538],
        [
            0.13305974216840277,
            0.2768862621336875,
            0.5298824793762182,
            0.8059777592358868,
            0.9658320530651453,
            0.6593204600411745,
        ],
        [
            0.35397591567412223,
            0.2834925813867277,
            0.6198089162255391,
            0.4480158015911534,
            0.12853861477001016,
            0.011699127591215053,
            0.40144166883328813,
        ],
        [
            0.944126740128473,
            0.5613240631030031,
            0.2474108674169353,
            0.47631948030552884,
            0.4076605262025096,
            0.0022524594624114824,
            0.6833393252457135,
            0.7070468102173155,
        ],
        [
            0.9977651120275278,
            0.04279406564480259,
            0.4192512258573716,
            0.1960337949462796,
            0.040689767058342374,
            0.2633260527420662,
            0.327978750589612,
            0.7351580817827231,
            0.9421296510839722,
        ],
        [8],
        [3, 14],
        [252, 77, 158],
        [117, 206, 41, 94],
    ],
)
def test_expr_op_str_polyval(is_float: bool, color: list[Any], coeffs: Sequence[float]) -> None:
    get_clip = get_clip_fp32 if is_float else get_clip_int8
    input_clip = get_clip(color)

    def polyval(coeffs: Iterable[float], x: float) -> float:
        result = 0.0
        for coeff in coeffs:
            result = result * x + coeff
        return result

    expr = expr_func(input_clip, ExprOp.polyval("x", *coeffs).to_str())

    for f_expr, f_in in zip(expr.frames(close=True), input_clip.frames(close=True)):
        for i in range(f_expr.format.num_planes):
            expected = polyval(coeffs, f_in[i][0, 0])

            if expr.format.sample_type == vs.INTEGER:
                clamped = clamp(
                    expected,
                    get_lowest_value(input_clip, range_in=Range.FULL),
                    get_peak_value(input_clip, range_in=Range.FULL),
                )
                assert f_expr[i][0, 0] == round(clamped)
            else:
                assert f_expr[i][0, 0] == pytest.approx(expected, rel=1e-7)


def test_expr_op_clamp() -> None:
    assert ExprOp.clamp(c="x").to_str() == "x range_min range_max clamp"


def test_expr_op_scale_formatting() -> None:
    assert ExprOp.SCALE_DELTA(8) == "scale_delta:8"
    assert ExprOp.SCALE_DELTA(8, None) == "scale_delta:8"
    assert ExprOp.SCALE_DELTA(8, "y") == "scale_delta:8:y"
    assert ExprOp.SCALE_DELTA(src="8l") == "scale_delta:8l"
    assert ExprOp.SCALE_DELTA(src="8l", dst="16f") == "scale_delta:8l:16f"
    assert ExprOp.SCALE_VALUE(32) == "scale_value:32"
    assert ExprOp.SCALE_VALUE("x", "dst") == "scale_value:x:dst"
    assert ExprOp.SCALE_MASK(32) == "scale_mask:32"
    assert ExprOp.SCALE_MASK("x", "dst") == "scale_mask:x:dst"

    assert ExprOp.scale_delta(10, 8).to_str() == "10 scale_delta:8"
    assert ExprOp.scale_delta(10, 8, "y").to_str() == "10 scale_delta:8:y"
    assert ExprOp.scale_value("x", "x", "16f").to_str() == "x scale_value:x:16f"
    assert ExprOp.scale_mask("x", 32, "dst").to_str() == "x scale_mask:32:dst"

    with pytest.raises(KeyError):
        ExprOp.SCALE_DELTA()


@pytest.mark.parametrize("fmt", [vs.YUV420P8, vs.YUV420P10, vs.YUV420P16, vs.YUV420PS])
@pytest.mark.parametrize("range_in", [Range.LIMITED, Range.FULL])
def test_expr_op_scale_runtime(fmt: vs.PresetVideoFormat, range_in: Range) -> None:
    if fmt == vs.YUV420PS and range_in == Range.LIMITED:
        return

    clip = range_in.apply(core.std.BlankClip(width=2, height=2, format=fmt, length=1))

    delta_out = norm_expr(clip, ExprOp.scale_delta(10, 8))
    expected_delta = scale_delta(10, 8, clip)
    assert delta_out.get_frame(0)[0][0, 0] == pytest.approx(expected_delta, rel=1e-6)

    val_out = norm_expr(clip, ExprOp.scale_value(64, 8))
    expected_val_y = scale_value(64, 8, clip, chroma=False)
    expected_val_uv = scale_value(64, 8, clip, chroma=True)
    f_val = val_out.get_frame(0)
    assert f_val[0][0, 0] == pytest.approx(expected_val_y, rel=1e-6)
    assert f_val[1][0, 0] == pytest.approx(expected_val_uv, rel=1e-6)

    mask_out = norm_expr(clip, ExprOp.scale_mask(0.5, 32))
    expected_mask = scale_mask(0.5, 32, clip)
    assert mask_out.get_frame(0)[0][0, 0] == pytest.approx(expected_mask, rel=1e-6)
