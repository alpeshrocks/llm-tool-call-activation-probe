"""Find a back end by name."""

from pathlib import Path

from toolmri.backends.base import Backend
from toolmri.backends.gpt import GPTBackend


def load_backend(name: str, path: Path | None = None) -> Backend:
    if name.startswith("gpt-"):
        return GPTBackend.load(name)
    # Imported late so everything else works without Apple silicon or the mlx extra.
    from toolmri.backends.mlx_qwen import MLXBackend

    return MLXBackend.load(name, path)
