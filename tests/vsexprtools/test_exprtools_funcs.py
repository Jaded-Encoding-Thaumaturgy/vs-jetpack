from collections.abc import Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from vsexprtools import combine, expr_func, norm_expr
from vsexprtools.funcs import _is_std_expr_compatible
from vstools import Planes, core, vs


def get_params() -> Iterator[dict[str, Any]]:
    yield {"format": vs.YUV420P8, "color": [128, 64, 64]}
    yield {"format": vs.YUV420PS, "color": [0.5, 0.25, 0.25]}


@pytest.fixture(params=get_params(), ids=str)
def clip(request: pytest.FixtureRequest) -> vs.VideoNode:
    return core.std.BlankClip(None, 2, 2, length=1, keep=True, **request.param)


def test_expr_func(clip: vs.VideoNode) -> None:
    expr_func(clip, "x dup *")


def test_combine(clip: vs.VideoNode) -> None:
    combine([clip, clip])


@pytest.mark.parametrize("planes", [0, [1, 2], [2]])
def test_norm_expr(clip: vs.VideoNode, planes: Planes) -> None:
    norm_expr(clip, "x", planes)


@pytest.mark.parametrize(
    ("exprs", "num_clips", "expected"),
    [
        (["x dup *"], 1, True),
        (["x y + 2 /", "", ""], 2, True),
        (["x y - abs z * 0.5 + 1e-3 max -2.5 min"], 3, True),
        (["x dup0 dup2 + swap swap1 swap2 -"], 1, True),
        (["x sin cos exp log sqrt pow"], 1, True),
        (["x y > x y < and x y = or x y >= xor not x y <= ?"], 2, True),
        (["a b +"], 5, True),
        # Out-of-range clip variables or >26 clips
        (["x y +"], 1, False),
        (["x"], 27, False),
        # akarin-exclusive operators, variables, literals, and pixel access
        (["x 0 255 clamp"], 1, False),
        (["x dup drop"], 1, False),
        (["x dup drop2"], 1, False),
        (["x y z sort3"], 3, False),
        (["x tmp! tmp@ 2 *"], 1, False),
        (["x[1,0] x[-1,0] + 2 /"], 1, False),
        (["x[0,1]:c"], 1, False),
        (["x X + Y + N +"], 1, False),
        (["x width / height *"], 1, False),
        (["src0 src1 +"], 2, False),
        (["x.PlaneStatsAverage x +"], 1, False),
        (["x pi *"], 1, False),
        (["x 0x10 +"], 1, False),
        (["x 2 **"], 1, False),
        (["x 2 %"], 1, False),
        (["x tan"], 1, False),
        (["x round"], 1, False),
        (["x trunc"], 1, False),
        (["x floor"], 1, False),
        (["x ceil"], 1, False),
        (["x 1 bitand"], 1, False),
        (["x swap0"], 1, False),
    ],
)
def test_is_std_expr_compatible(exprs: list[str], num_clips: int, expected: bool) -> None:
    assert _is_std_expr_compatible(exprs, num_clips) is expected


def test_expr_func_gpu_std_fallback() -> None:
    gpu_clip = MagicMock(spec=vs.VideoNode)
    gpu_clip.gpu_resident = True
    gpu_clip.width = 16
    gpu_clip.height = 16

    cpu_clip = MagicMock(spec=vs.VideoNode)
    cpu_clip.gpu_resident = False
    cpu_clip.width = 16
    cpu_clip.height = 16

    with patch("vsexprtools.funcs.core") as mock_core:
        # GPU-resident clip + compatible expr -> std.Expr
        expr_func(gpu_clip, "x dup *")
        mock_core.std.Expr.assert_called_once_with([gpu_clip], "x dup *", None)
        mock_core.akarin.Expr.assert_not_called()

        mock_core.reset_mock()

        # GPU-resident clip + format -> passes format id to std.Expr
        expr_func(gpu_clip, "x 2 *", format=vs.GRAY16)
        mock_core.std.Expr.assert_called_once_with([gpu_clip], "x 2 *", vs.GRAY16.value)
        mock_core.akarin.Expr.assert_not_called()

        mock_core.reset_mock()

        # GPU-resident clip + opt=True -> stays on akarin.Expr
        expr_func(gpu_clip, "x dup *", opt=True)
        mock_core.std.Expr.assert_not_called()
        mock_core.akarin.Expr.assert_called_once()

        mock_core.reset_mock()

        # GPU-resident clip + akarin-exclusive expr -> stays on akarin.Expr
        expr_func(gpu_clip, "x 0 255 clamp")
        mock_core.std.Expr.assert_not_called()
        mock_core.akarin.Expr.assert_called_once()

        mock_core.reset_mock()

        # Mixed CPU + GPU clips -> stays on akarin.Expr
        expr_func([gpu_clip, cpu_clip], "x y +")
        mock_core.std.Expr.assert_not_called()
        mock_core.akarin.Expr.assert_called_once()

        mock_core.reset_mock()

        # CPU-resident clip + compatible expr -> stays on akarin.Expr
        expr_func(cpu_clip, "x dup *")
        mock_core.std.Expr.assert_not_called()
        mock_core.akarin.Expr.assert_called_once()
