"""Auto-Dub: End-to-End Multi-Language Video Dubbing Engine."""

from __future__ import annotations

__version__ = "1.0.0"

try:  # native C++20 core (DSP + timeline lock); optional for pure-Python paths
    from autodub import _autodub_cpp as _native_cpp
except ImportError:  # extension not built for this platform/interpreter
    _native_cpp = None  # type: ignore[assignment]

if _native_cpp is not None and hasattr(_native_cpp, "active_isa"):
    cpp = _native_cpp
    NATIVE_CPP_AVAILABLE = True
else:
    class _MissingNativeCpp:
        """Proxy that reports a clear error when the native core is unavailable."""

        def __getattr__(self, name: str):
            raise RuntimeError(
                f"Auto-Dub native extension '_autodub_cpp.{name}' is unavailable. "
                "Build it with ./scripts/build_cpp.sh (needs a C++20 toolchain, "
                "libsndfile and fftw3f) or run on a platform where it is installed."
            )

    cpp = _MissingNativeCpp()  # type: ignore[assignment]
    NATIVE_CPP_AVAILABLE = False

__all__ = ["__version__", "cpp", "NATIVE_CPP_AVAILABLE"]
