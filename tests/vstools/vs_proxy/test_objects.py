from __future__ import annotations

import gc
from collections.abc import Callable, Iterator
from itertools import count, cycle
from typing import Any, ClassVar, override

import pytest
from vsengine import ManagedEnvironment

from vstools import VSObject, core, vs
from vstools.vs_proxy.objects import _iterative_check


class _CustomIterable:
    def __init__(self, items: list[Any]) -> None:
        self.items = items

    def __iter__(self) -> Iterator[Any]:
        return iter(self.items)


def _self_ref_list() -> list[Any]:
    a: list[Any] = []
    a.append(a)
    return a


def _dict_list_cycle() -> dict[str, Any]:
    b: dict[str, Any] = {}
    b["c"] = [b]
    return b


def _self_ref_list_with_core() -> list[Any]:
    a = _self_ref_list()
    a.append(core.core)
    return a


# Values are built by factories inside the test, because each test runs with its own core.
@pytest.mark.parametrize(
    ("factory", "expected"),
    [
        # Containers
        pytest.param(lambda: [core.core], True, id="core-in-list"),
        pytest.param(lambda: {123: "value"}, False, id="int-key"),
        pytest.param(lambda: {core.core: "value"}, True, id="core-key"),
        pytest.param(lambda: _CustomIterable([core.core]), True, id="custom-iterable"),
        # VapourSynth enums
        pytest.param(lambda: vs.MATRIX_BT709, False, id="int-enum"),
        pytest.param(lambda: vs.YUV420P16, False, id="preset-format"),
        pytest.param(lambda: vs.CoreCreationFlags.ENABLE_GRAPH_INSPECTION, False, id="int-flag"),
        pytest.param(lambda: {"matrix": vs.MATRIX_BT709, "range": vs.RANGE_LIMITED}, False, id="enum-values"),
        pytest.param(lambda: {vs.CHROMA_LEFT: [vs.GRAY, vs.INTEGER]}, False, id="enum-key"),
        pytest.param(lambda: {"matrix": vs.MATRIX_BT709, "node": core.std.BlankClip()}, True, id="enum-and-node"),
        # Classes
        pytest.param(lambda: vs.VideoNode, False, id="vs-class"),
        pytest.param(lambda: {vs.VideoNode: vs.VideoFrame}, False, id="vs-class-key"),
        pytest.param(lambda: vs.MatrixCoefficients, False, id="vs-enum-class"),
        # Reference cycles
        pytest.param(_self_ref_list, False, id="self-ref-list"),
        pytest.param(_dict_list_cycle, False, id="dict-list-cycle"),
        pytest.param(_self_ref_list_with_core, True, id="self-ref-list-with-core"),
    ],
)
def test_iterative_check(factory: Callable[[], Any], expected: bool) -> None:
    assert _iterative_check(factory()) is expected


@pytest.mark.parametrize(
    ("factory", "first"),
    [
        pytest.param(lambda: (x for x in [1, 2, 3]), 1, id="generator"),
        pytest.param(lambda: map(str, [1]), "1", id="map"),
        pytest.param(count, 0, id="count"),
        pytest.param(lambda: cycle([5]), 5, id="cycle"),
    ],
)
def test_iterative_check_skips_iterators(factory: Callable[[], Iterator[Any]], first: Any) -> None:
    it = factory()
    assert not _iterative_check(it)
    # The iterator was not consumed.
    assert next(it) == first


@pytest.mark.vpy("no-core")
def test_safe_vs_object_del_keeps_vs_enums(vpy_env_factory: Callable[[], ManagedEnvironment]) -> None:
    class EnumHolder(VSObject):
        def __init__(self) -> None:
            self.kwargs = {"matrix": vs.MATRIX_BT709, "format": vs.YUV420P16}
            self.node = core.std.BlankClip()

    with vpy_env_factory() as env, env.use():
        obj = EnumHolder()

    assert obj.kwargs == {"matrix": vs.MATRIX_BT709, "format": vs.YUV420P16}
    assert not hasattr(obj, "node")

    with vpy_env_factory() as env, env.use():

        class ClassEnumHolder(VSObject):
            table: ClassVar[dict[str, vs.MatrixCoefficients]] = {"m": vs.MATRIX_BT709}
            node_type: ClassVar[type[vs.VideoNode]] = vs.VideoNode

    assert ClassEnumHolder.table == {"m": vs.MATRIX_BT709}
    assert ClassEnumHolder.node_type is vs.VideoNode


@pytest.mark.vpy("no-core")
def test_safe_vs_object_del(vpy_env_factory: Callable[[], ManagedEnvironment]) -> None:
    # dict attribute cleanup
    class CustomVSObj(VSObject):
        def __init__(self) -> None:
            self.node = core.std.BlankClip()

    with vpy_env_factory() as env, env.use():
        obj = CustomVSObj()
        assert hasattr(obj, "node")
    assert not hasattr(obj, "node")

    # slots attribute cleanup
    class CustomVSObjSlots(VSObject):
        __slots__ = ("node", "other_val")

        def __init__(self) -> None:
            self.node = core.core.std.BlankClip()
            self.other_val = 123

    with vpy_env_factory() as env, env.use():
        obj_slots = CustomVSObjSlots()
        assert hasattr(obj_slots, "node")

    assert not hasattr(obj_slots, "node")
    assert obj_slots.other_val == 123


def test_register_vs_del_dead_weakref(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(5, logger="vstools.vs_proxy.objects")

    cbs = list[Any]()
    monkeypatch.setattr("vstools.vs_proxy.objects.register_on_creation", lambda cb: None)
    monkeypatch.setattr("vstools.vs_proxy.objects.register_on_destroy", cbs.append)

    class TempVSObj(VSObject): ...

    temp_obj = TempVSObj()
    reg_cb = getattr(temp_obj, "__vsdel_register")
    reg_cb(0)

    assert len(cbs) == 1
    destroy_cb = cbs[0]

    # Explicitly delete references to allow garbage collection
    del temp_obj
    del reg_cb
    gc.collect()

    # Calling destroy_cb should exit cleanly without raising an error because the weakref is dead
    destroy_cb()

    assert any("Dead object, skipping cleanup." in record.message for record in caplog.records)


def test_register_vs_del_success_logging(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(5, logger="vstools.vs_proxy.objects")

    cbs = list[Any]()
    monkeypatch.setattr("vstools.vs_proxy.objects.register_on_creation", lambda cb: None)
    monkeypatch.setattr("vstools.vs_proxy.objects.register_on_destroy", cbs.append)

    # Standard dunder
    class LoggingVSObj(VSObject): ...

    obj = LoggingVSObj()
    reg_cb = getattr(obj, "__vsdel_register")
    reg_cb(0)

    assert len(cbs) == 1
    destroy_cb = cbs[0]
    destroy_cb()

    assert any(
        "LoggingVSObj" in record.message and "has been freed using" in record.message for record in caplog.records
    )

    # Custom dunder
    class CustomDunderVSObj(VSObject):
        @override
        def __vs_del__(self, core_id: int) -> None:
            pass

    caplog.clear()
    obj_custom = CustomDunderVSObj()
    reg_cb_custom = getattr(obj_custom, "__vsdel_register")
    reg_cb_custom(0)

    assert len(cbs) == 2
    destroy_cb_custom = cbs[1]
    destroy_cb_custom()

    assert any(
        "CustomDunderVSObj" in record.message and "Custom dunder detected!" in record.message
        for record in caplog.records
    )


def test_vsobject_meta_slots_generation() -> None:
    class SlotsBase(VSObject):
        __slots__ = ("base_slot",)

    class SlotsChild(SlotsBase):
        __slots__ = ("child_slot",)

    class SlotsWithWeakref(VSObject):
        __slots__ = ("__weakref__", "some_slot")

    assert "base_slot" in SlotsBase.__slots__
    assert "child_slot" in SlotsChild.__slots__
    assert "some_slot" in SlotsWithWeakref.__slots__


def test_vsobject_new_type_error() -> None:
    class ObjWithArgs(VSObject):
        def __init__(self, a: int, b: int) -> None:
            self.a = a
            self.b = b

    # Instantiating with args triggers TypeError in super().__new__ and falls back
    obj = ObjWithArgs(1, 2)
    assert obj.a == 1
    assert obj.b == 2
