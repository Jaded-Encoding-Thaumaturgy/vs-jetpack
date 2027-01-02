from collections.abc import Generator
from contextvars import copy_context

import pytest

from vstools import BackendEnum


class DummyBackend(BackendEnum):
    AUTO = "auto"
    CPU = "cpu"
    GPU = "gpu"


class TestBackendEnum:
    @pytest.fixture(autouse=True)
    def reset_backends(self) -> Generator[None]:
        yield
        DummyBackend.set_default(DummyBackend.AUTO)

    def test_default_and_context_manager(self) -> None:
        assert DummyBackend.get_default() is DummyBackend.AUTO

        with DummyBackend.GPU():
            assert DummyBackend.get_default() is DummyBackend.GPU

            with DummyBackend.CPU():
                assert DummyBackend.get_default() is DummyBackend.CPU

            assert DummyBackend.get_default() is DummyBackend.GPU

        assert DummyBackend.get_default() is DummyBackend.AUTO

    def test_set_default_and_validation(self) -> None:
        DummyBackend.set_default("gpu")
        assert DummyBackend.get_default() is DummyBackend.GPU

        with pytest.raises(ValueError):
            DummyBackend.set_default("nope")

    def test_contextvar_isolation(self) -> None:
        ctx = copy_context()

        def mutate() -> DummyBackend:
            DummyBackend.set_default(DummyBackend.GPU)
            return DummyBackend.get_default()

        assert ctx.run(mutate) is DummyBackend.GPU
        assert DummyBackend.get_default() is DummyBackend.AUTO

    def test_resolve(self) -> None:
        assert DummyBackend.AUTO.resolve() is DummyBackend.AUTO
        assert DummyBackend.CPU.resolve() is DummyBackend.CPU

        with DummyBackend.GPU():
            assert DummyBackend.AUTO.resolve() is DummyBackend.GPU
            assert DummyBackend.CPU.resolve() is DummyBackend.CPU
