"""Prints the path of the ONNX Runtime library, for the Rust programs to load.

It is the one inside the `onnxruntime` package, so it is locked together with the
other packages. Run `python -m bsq_trainer.onnx_runtime`.
"""

from pathlib import Path

import onnxruntime


def library_path() -> Path:
    """The library's file, whose name depends on the system and the version."""
    folder = Path(onnxruntime.__file__).parent / "capi"
    # Linux: libonnxruntime.so.1.32.0, macOS: libonnxruntime.1.32.0.dylib.
    (library,) = [
        *folder.glob("libonnxruntime.so.*"),
        *folder.glob("libonnxruntime.*.dylib"),
    ]
    return library


if __name__ == "__main__":
    print(library_path())
