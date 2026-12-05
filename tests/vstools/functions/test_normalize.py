from collections.abc import Iterable
from fractions import Fraction
from typing import Any

from vstools import flatten, invert_ranges, normalize_ranges, vs


def test_flatten() -> None:
    result: Iterable[Any] = flatten(["a", "b", ["c", "d", ["e"]]])
    assert list(result) == ["a", "b", "c", "d", "e"]


def test_normalize_ranges() -> None:
    clip = vs.core.std.BlankClip(length=1000)

    # exclusive=False
    assert normalize_ranges(clip, (None, None)) == [(0, 999)]
    assert normalize_ranges(clip, (24, -24)) == [(24, 975)]
    assert normalize_ranges(clip, [(24, 100), (80, 150)]) == [(24, 150)]
    assert normalize_ranges(clip, [100, 500]) == [(100, 100), (500, 500)]
    assert normalize_ranges(clip, (-100, 950)) == [(900, 950)]

    # exclusive=True
    assert normalize_ranges(clip, (None, None), True) == [(0, 1000)]
    assert normalize_ranges(clip, (24, -24), True) == [(24, 976)]
    assert normalize_ranges(clip, [(24, 100), (80, 150)], True) == [(24, 150)]
    assert normalize_ranges(clip, [100, 500], True) == [(100, 101), (500, 501)]
    assert normalize_ranges(clip, (-100, 950), True) == [(900, 950)]


def test_normalize_ranges_audio() -> None:
    num_frames = 1000
    fps = Fraction(24000, 1001)
    audio = vs.core.std.BlankAudio(samplerate=48000, length=round(num_frames / fps * 48000))
    fps = Fraction(24000, 1001)

    assert normalize_ranges(audio, (None, None)) == [(0, audio.num_frames - 1)]
    assert normalize_ranges(audio, (None, None), True) == [(0, audio.num_frames)]

    # exclusive=False
    assert normalize_ranges(audio, (None, None), ref_fps=fps) == [(0, 2002 * 1000 - 1)]
    assert normalize_ranges(audio, (24, -24), ref_fps=fps) == [(24 * 2002, 976 * 2002 - 1)]
    assert normalize_ranges(audio, [(24, 100), (80, 150)], ref_fps=fps) == [(24 * 2002, 151 * 2002 - 1)]
    assert normalize_ranges(audio, [100, 500], ref_fps=fps) == [
        (100 * 2002, 101 * 2002 - 1),
        (500 * 2002, 501 * 2002 - 1),
    ]
    assert normalize_ranges(audio, (-100, 950), ref_fps=fps) == [(900 * 2002, 951 * 2002 - 1)]

    # exclusive=True
    assert normalize_ranges(audio, (None, None), True, ref_fps=fps) == [(0, 2002 * 1000)]
    assert normalize_ranges(audio, (24, -24), True, ref_fps=fps) == [(24 * 2002, 976 * 2002)]
    assert normalize_ranges(audio, [(24, 100), (80, 150)], True, ref_fps=fps) == [(24 * 2002, 150 * 2002)]
    assert normalize_ranges(audio, [100, 500], True, ref_fps=fps) == [
        (100 * 2002, 101 * 2002),
        (500 * 2002, 501 * 2002),
    ]
    assert normalize_ranges(audio, (-100, 950), True, ref_fps=fps) == [(900 * 2002, 950 * 2002)]


def test_normalize_ranges_audio_partial_frame() -> None:
    audio = vs.core.std.BlankAudio(samplerate=48000, length=21000)
    fps = Fraction(24)

    assert normalize_ranges(audio, (None, None), True, ref_fps=fps) == [(0, 21000)]
    assert normalize_ranges(audio, (-1, None), True, ref_fps=fps) == [(20000, 21000)]
    assert normalize_ranges(audio, (None, None), ref_fps=fps) == [(0, 20999)]


def test_invert_ranges_ranges() -> None:
    clip_a = vs.core.std.BlankClip(length=1000)
    # clip_b = vs.core.std.BlankClip(length=500)

    # exclusive=False
    assert invert_ranges(clip_a, None, (None, None)) == []
    assert invert_ranges(clip_a, None, (24, -24)) == [(0, 23), (976, 999)]
    assert invert_ranges(clip_a, None, [100, 500]) == [(0, 99), (101, 499), (501, 999)]
    assert invert_ranges(clip_a, None, [(24, 100), (80, 150)]) == [(0, 23), (151, 999)]

    assert invert_ranges(clip_a, None, (-100, 950)) == [(0, 899), (951, 999)]

    # exclusive=True
    assert invert_ranges(clip_a, None, (None, None), True) == []
    assert invert_ranges(clip_a, None, (24, -24), True) == [(0, 24), (976, 1000)]
    assert invert_ranges(clip_a, None, [100, 500], True) == [(0, 100), (101, 500), (501, 1000)]
    assert invert_ranges(clip_a, None, [(24, 100), (80, 150)], True) == [(0, 24), (150, 1000)]

    assert invert_ranges(clip_a, None, (-100, 950), True) == [(0, 900), (950, 1000)]
