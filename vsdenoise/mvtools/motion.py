from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from itertools import chain
from typing import cast, override

from jetpytools import normalize_seq, to_arr

from vstools import VSObject, vs

__all__ = ["MotionVectors"]


class MotionVectors(VSObject, dict[int, vs.VideoNode]):
    """
    Class for storing and managing motion vectors for a video clip.

    Contains both backward and forward motion vectors.
    """

    def __init__(
        self,
        *args: Mapping[int, vs.VideoNode] | Iterable[tuple[int, vs.VideoNode]],
        blksize: int | tuple[int, int] | None = None,
        overlap: int | tuple[int, int] | None = None,
        pad: int | tuple[int, int] | None = None,
        pel: int | None = None,
        prefix: str = "MVTools",
        **kwargs: vs.VideoNode,
    ) -> None:
        super().__init__(*args, **kwargs)

        self.blksize = blksize
        self.overlap = overlap
        self.pad = pad
        self.pel = pel
        self.prefix = prefix

    @property
    def blksize(self) -> tuple[int, int] | None:
        return self._blksize

    @blksize.setter
    def blksize(self, value: int | tuple[int, int] | None) -> None:
        self._blksize = cast(tuple[int, int], tuple(normalize_seq(value, 2))) if value is not None else value

    @property
    def overlap(self) -> tuple[int, int] | None:
        return self._overlap

    @overlap.setter
    def overlap(self, value: int | tuple[int, int] | None) -> None:
        self._overlap = cast(tuple[int, int], tuple(normalize_seq(value, 2))) if value is not None else value

    @property
    def pad(self) -> tuple[int, int] | None:
        return self._pad

    @pad.setter
    def pad(self, value: int | tuple[int, int] | None) -> None:
        self._pad = cast(tuple[int, int], tuple(normalize_seq(value, 2))) if value is not None else value

    @override
    def clear(self) -> None:
        """
        Clear all stored motion vectors.
        """

        super().clear()

        self.blksize = None
        self.overlap = None
        self.pad = None
        self.pel = None

    def get_vectors(
        self, tr: int | None = None, delta: int | Sequence[int] | None = None
    ) -> tuple[list[vs.VideoNode], list[vs.VideoNode]]:
        """
        Get the backward and forward vectors.

        Args:
            tr: The number of frames to get the vectors for.
            delta: Specific delta(s) of motion vectors to use.

        Returns:
            A tuple containing two lists of motion vectors.
            The first list contains backward vectors and the second contains forward vectors.
        """

        if delta:
            ndelta = to_arr(delta)
        elif tr:
            ndelta = chain(range(1, tr + 1), range(-tr, 0))
        else:
            ndelta = self.keys()

        vectors_backward = list[vs.VideoNode]()
        vectors_forward = list[vs.VideoNode]()

        for d in sorted(ndelta, key=abs):
            if d > 0:
                vectors_backward.append(self[d])
            elif d < 0:
                vectors_forward.append(self[d])

        return (vectors_backward, vectors_forward)
