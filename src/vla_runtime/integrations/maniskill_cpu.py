"""CPU/headless compatibility helpers for ManiSkill on unstable CUDA hosts."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import import_module
import os
from pathlib import Path
from typing import Iterator


_LAVAPIPE_CANDIDATES = (
    Path("/usr/share/vulkan/icd.d/lvp_icd.x86_64.json"),
    Path("/usr/share/vulkan/icd.d/lvp_icd.json"),
)


def find_lavapipe_icd() -> str | None:
    for candidate in _LAVAPIPE_CANDIDATES:
        if candidate.exists():
            return str(candidate)
    return None


@contextmanager
def mani_skill_cpu_safe_mode(enabled: bool) -> Iterator[None]:
    """Work around CUDA RNG and Vulkan probing on CPU/headless ManiSkill runs."""

    if not enabled:
        yield
        return

    original_vk_icd = os.environ.get("VK_ICD_FILENAMES")
    if not original_vk_icd:
        lavapipe = find_lavapipe_icd()
        if lavapipe is not None:
            os.environ["VK_ICD_FILENAMES"] = lavapipe

    original_fork_rng = None
    torch = None
    try:
        torch = import_module("torch")
        original_fork_rng = torch.random.fork_rng

        def _cpu_only_fork_rng(*args, **kwargs):
            kwargs["devices"] = []
            return original_fork_rng(*args, **kwargs)

        torch.random.fork_rng = _cpu_only_fork_rng
    except Exception:
        torch = None
        original_fork_rng = None

    try:
        yield
    finally:
        if torch is not None and original_fork_rng is not None:
            torch.random.fork_rng = original_fork_rng
        if original_vk_icd is None:
            os.environ.pop("VK_ICD_FILENAMES", None)
        else:
            os.environ["VK_ICD_FILENAMES"] = original_vk_icd
