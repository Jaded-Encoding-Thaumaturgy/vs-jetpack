import pytest

from vstools import core, vs


@pytest.hookimpl(tryfirst=True)
def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """Automatically apply the `vpy("initial-core")` marker to all test items that don't already have a `vpy` marker."""
    if metafunc.definition.get_closest_marker("vpy") is None:
        metafunc.definition.add_marker(pytest.mark.vpy("initial-core"))


def pytest_runtest_setup(item: pytest.Item) -> None:
    """Skip tests marked with `vulkan` when no usable Vulkan device is available."""
    if item.get_closest_marker("vulkan") is not None:
        try:
            has_vulkan = any(device["usable"] for device in core.vulkan_devices)
        except vs.Error:
            has_vulkan = False

        if not has_vulkan:
            pytest.skip("No usable Vulkan device available")
