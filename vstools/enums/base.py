from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from functools import wraps
from string import capwords
from typing import Any, ClassVar, Self, overload

from jetpytools import (
    CustomIntEnum,
    CustomOverflowError,
    CustomStrEnum,
    CustomValueError,
    EnumABCMeta,
    FuncExcept,
    NotFoundEnumValueError,
    cachedproperty,
    classproperty,
    fallback,
)

from ..vs_proxy import vs

__all__ = ["BackendEnum", "PropEnum"]


class BackendEnum(CustomStrEnum):
    """
    Base class for backend enumerations supporting a context-local default backend
    and context-manager scoping via `ContextVar`.
    """

    _default_var: ClassVar[ContextVar[Self | None]]

    def __init_subclass__(cls) -> None:
        super().__init_subclass__()
        cls._default_var = ContextVar(f"{cls.__qualname__}.default", default=None)

    @contextmanager
    def __call__(self) -> Generator[None]:
        """Set this backend as the default for the duration of the context manager."""
        token = type(self)._default_var.set(self)
        try:
            yield
        finally:
            type(self)._default_var.reset(token)

    def resolve(self) -> Self:
        """Resolve `AUTO` against the active default backend."""
        return type(self).get_default() if self is type(self)["AUTO"] else self

    @classmethod
    def get_default(cls) -> Self:
        """
        Get the default backend for this enum.

        Returns:
            The active default backend, or `AUTO` if none is explicitly set.
        """
        return cls._default_var.get() or cls["AUTO"]

    @classmethod
    def set_default(cls: type[Self], value: str) -> None:
        """
        Set the default backend for this enum.

        Args:
            value: The backend member or its string value.
        """
        cls._default_var.set(cls(value))


class PropEnum(CustomIntEnum, metaclass=EnumABCMeta):
    """
    Base class for enumerations representing frame or clip properties in VapourSynth.
    """

    def __new__(cls, value: Any, *_: str | None) -> Self:
        obj = int.__new__(cls, value)
        obj._value_ = value
        return obj

    def __init__(self, _: Any, string: str | None = None, pretty_string: str | None = None) -> None:
        self._string = fallback(string, self._name_.lower())
        self._pretty_string = fallback(pretty_string, capwords(self._string.replace("_", " ")))

    @overload
    def __call__(self, clip: vs.VideoNode, /) -> vs.VideoNode: ...
    @overload
    def __call__[**P](self, func: Callable[P, vs.VideoNode], /) -> Callable[P, vs.VideoNode]: ...
    @overload
    def __call__[**P](self, func: Callable[P, Sequence[vs.VideoNode]], /) -> Callable[P, Sequence[vs.VideoNode]]: ...
    @overload
    def __call__[**P](
        self, func: Callable[P, vs.VideoNode | Sequence[vs.VideoNode]], /
    ) -> Callable[P, vs.VideoNode | Sequence[vs.VideoNode]]: ...
    def __call__[**P](
        self, param: vs.VideoNode | Callable[P, vs.VideoNode | Sequence[vs.VideoNode]]
    ) -> vs.VideoNode | Callable[P, vs.VideoNode | Sequence[vs.VideoNode]]:
        """
        Applies the property to the VideoNode or to the output(s) of the decorated function.
        """
        if isinstance(param, vs.VideoNode):
            return self.apply(param)

        func = param

        @wraps(func)
        def wrapper(*args: P.args, **kwargs: P.kwargs) -> vs.VideoNode | Sequence[vs.VideoNode]:
            result = func(*args, **kwargs)

            if isinstance(result, vs.VideoNode):
                return self(result)

            seq_type = tuple[vs.VideoNode] if isinstance(result, tuple) else list[vs.VideoNode]

            return seq_type(self(r) for r in result)

        return wrapper

    @classmethod
    def _missing_(cls, value: object) -> Self | None:
        if isinstance(value, (vs.VideoNode, vs.VideoFrame, Mapping)):
            return cls.from_video(value, func=cls)

        if isinstance(value, str):
            return cls.from_string(value, func=cls)

        return None

    @property
    def is_unspecified(self) -> bool:
        """
        Whether the value is unspecified.
        """
        return False

    @cachedproperty
    def pretty_string(self) -> str:
        """
        Get a pretty, displayable string of the enum member.
        """
        return self._pretty_string

    @cachedproperty
    def string(self) -> str:
        """
        Get the string representation used in resize plugin/encoders.
        """
        return self._string

    @classproperty
    @classmethod
    def prop_key(cls) -> str:
        """
        The key used in props to store the enum.
        """
        return f"_{cls.__name__}"

    def apply(self, clip: vs.VideoNode) -> vs.VideoNode:
        """
        Applies the property to the VideoNode.
        """
        return clip.std.SetFrameProp(self.prop_key, self.value)

    @classmethod
    @abstractmethod
    def from_res(cls, frame: vs.VideoNode | vs.VideoFrame) -> Self:
        """
        Get an enum member from the video resolution with heuristics.
        """

    @classmethod
    @abstractmethod
    def from_video(
        cls, src: vs.VideoNode | vs.VideoFrame | Mapping[str, Any], strict: bool = False, func: FuncExcept | None = None
    ) -> Self:
        """
        Get an enum member from the frame properties or optionally fall back to resolution when strict=False.
        """

    @overload
    @classmethod
    def from_param_with_fallback(cls, value: Any, fallback: None = None) -> Self | None: ...
    @overload
    @classmethod
    def from_param_with_fallback[T](cls, value: Any, fallback: T) -> Self | T: ...
    @classmethod
    def from_param_with_fallback[T](cls, value: Any, fallback: T | None = None) -> Self | T | None:
        """
        Attempts to obtain an enum member from a parameter value, returning a fallback if the value cannot be converted
        or represents an unspecified enum member.

        Args:
            value: The input value to convert into an enum member.
            fallback: The value to return if the input cannot be converted. Defaults to `None`.

        Returns:
            The corresponding enum member if conversion succeeds, otherwise the provided `fallback` value.
        """
        with suppress(NotFoundEnumValueError, CustomValueError):
            # Will raise a NotFoundEnumValueError if the value can't be casted
            casted = cls.from_param(value)

            # If unspecified, fallbacks to `fallback` value
            if casted.is_unspecified:
                raise CustomValueError

            return casted

        return fallback

    @classmethod
    def from_param_or_video(
        cls,
        value: Any,
        src: vs.VideoNode | vs.VideoFrame | Mapping[str, Any],
        strict: bool = False,
        func_except: FuncExcept | None = None,
    ) -> Self:
        """
        Get the enum member from a value that can be casted to this prop value or grab it from frame properties.

        If `strict=False`, gather the heuristics using the clip's size or format.

        Args:
            value: Value to cast.
            src: Clip to get prop from.
            strict: Be strict about the frame properties. Default: False.
            func_except: Function returned for custom error handling.
        """
        prop = cls.from_param_with_fallback(value, None)

        # Delay the `from_video` call here to avoid unnecessary frame rendering
        if prop is None:
            return cls.from_video(src, strict, func_except)

        return prop

    @classmethod
    def from_string(cls, string: str, func: FuncExcept | None = None) -> Self:
        """
        Get the enum member whose `string` attribute matches the given value.

        Args:
            string: The string to match against the enum members `string` attribute.

        Raises:
            NotFoundEnumValueError: If no enum member has a `string` value equal to the provided one.
            CustomOverflowError: If multiple enum members share the same `string` value, making the lookup ambiguous.

        Returns:
            The matching enum member.
        """

        matched_strings = [m for m in cls if m.string == string]

        if not matched_strings:
            raise NotFoundEnumValueError(f"No enum member found with string value {string!r}.", func)

        if len(matched_strings) > 1:
            raise CustomOverflowError(
                f"Multiple enum members found with string value {string!r}; expected exactly one.", func
            )

        return matched_strings.pop()


def _base_from_video[PropEnumT: PropEnum](
    cls: type[PropEnumT],
    src: vs.VideoNode | vs.VideoFrame | Mapping[str, Any],
    exception: type[CustomValueError],
    strict: bool,
    func: FuncExcept | None = None,
) -> PropEnumT:
    from ..utils import get_prop

    func = func or cls.from_video

    value = get_prop(src, cls, int, cast=cls, default=None, func=func)

    if value is None or value.is_unspecified:
        if strict:
            raise exception(f"{cls.__name__} is undefined.", func, value)

        if isinstance(src, Mapping):
            raise exception("Can't determine {class_name} from FrameProps.", func, class_name=cls)

        value = cls.from_res(src)

    return value
