from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import pytest
from jetpytools import CustomTypeError, CustomValueError

from vskernels import Catrom, LinearLight
from vstools import Matrix, Range, Transfer, UnsupportedSubsamplingError, core, vs

BT709 = Transfer.BT709
SRGB = Transfer.IEC_61966_2_1


def _blank(fmt: vs.PresetVideoFormat, color: list[float], **props: Any) -> vs.VideoNode:
    return core.std.BlankClip(format=fmt, width=16, height=16, length=1, color=color).std.SetFrameProps(**props)


def _pixel(clip: vs.VideoNode, n: int = 0, plane: int = 0) -> float:
    with clip.get_frame(n) as f:
        return float(f[plane][0, 0])


def _prop(clip: vs.VideoNode, key: str, n: int = 0) -> Any:
    with clip.get_frame(n) as f:
        return f.props[key]


@pytest.mark.parametrize(
    ("make_clip", "ll"),
    [
        (partial(_blank, vs.GRAY16, [30000], _Transfer=BT709), LinearLight(BT709)),
        (partial(_blank, vs.GRAY16, [30000], _Transfer=BT709), LinearLight(BT709, sigmoid=True)),
        (partial(_blank, vs.RGB48, [30000, 20000, 10000], _Transfer=SRGB), LinearLight(SRGB)),
        (
            partial(
                _blank, vs.YUV444P16, [30000, 30000, 36000], _Matrix=Matrix.BT709, _Transfer=BT709, _Range=Range.FULL
            ),
            LinearLight(BT709, matrix=Matrix.BT709, range=Range.FULL),
        ),
    ],
    ids=["gray", "gray-sigmoid", "rgb", "yuv444-full"],
)
def test_round_trip(make_clip: Callable[[], vs.VideoNode], ll: LinearLight) -> None:
    clip = make_clip()
    linear = ll.linearize(clip)
    out = ll.delinearize(linear, clip)

    assert linear.format.id == (vs.GRAYS if clip.format.color_family is vs.GRAY else vs.RGBS)
    assert out.format.id == clip.format.id
    assert _prop(out, "_Transfer") == _prop(clip, "_Transfer")

    for plane in range(clip.format.num_planes):
        assert _pixel(out, plane=plane) == pytest.approx(_pixel(clip, plane=plane), abs=8)

    if clip.format.color_family is vs.YUV:
        assert _prop(out, "_Matrix") == Matrix.BT709
        assert _prop(out, "_Range") == Range.FULL


def test_props_read_per_frame() -> None:
    gray = core.std.BlankClip(format=vs.GRAY16, width=16, height=16, length=2, color=[30000])
    frames = [(BT709, Range.LIMITED), (SRGB, Range.FULL)]
    clip = core.std.Splice([gray[n].std.SetFrameProps(_Transfer=t, _Range=r) for n, (t, r) in enumerate(frames)])

    ll = LinearLight(BT709)
    linear = ll.linearize(clip)
    out = ll.delinearize(linear, clip)

    for n, (transfer, range_in) in enumerate(frames):
        expected = core.resize2.Point(
            gray[n],
            format=vs.GRAYS,
            matrix_in=Matrix.BT709,
            transfer_in=transfer,
            transfer=Transfer.LINEAR,
            range_in=range_in,
        )
        assert _pixel(linear, n) == pytest.approx(_pixel(expected), abs=1e-6)
        assert _prop(out, "_Range", n) == range_in


@pytest.mark.parametrize(
    ("fmt", "ll", "error"),
    [
        (vs.YUV420P16, LinearLight(BT709, matrix=Matrix.BT709), UnsupportedSubsamplingError),
        (vs.YUV444P16, LinearLight(BT709), CustomValueError),
        (vs.RGB48, LinearLight(SRGB, matrix=Matrix.BT709), CustomValueError),
    ],
    ids=["subsampled", "yuv-without-matrix", "rgb-with-matrix"],
)
def test_refused(fmt: vs.PresetVideoFormat, ll: LinearLight, error: type[Exception]) -> None:
    clip = _blank(fmt, [30000, 32768, 32768], _Transfer=BT709, _Matrix=Matrix.BT709)

    with pytest.raises(error):
        ll.apply(clip, lambda c: c)


def test_scaler_linear() -> None:
    clip = _blank(vs.GRAY16, [30000], _Transfer=BT709)

    out = Catrom().scale(clip, 32, 32, linear=BT709)

    assert (out.width, out.height, out.format.id) == (32, 32, vs.GRAY16)
    assert _pixel(out) == pytest.approx(30000, abs=4)

    # `True == 1 == Transfer.BT709`, so a bool must not be read as a transfer.
    with pytest.raises(CustomTypeError):
        Catrom().scale(clip, 32, 32, linear=True)

    with pytest.raises(CustomValueError, match="needs the transfer"):
        Catrom().scale(clip, 32, 32, sigmoid=True)
