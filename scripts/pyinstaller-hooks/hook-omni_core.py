"""Ship source DATA needed by existing runtime seals, without importing Omni."""
import importlib.util
import os
from pathlib import Path
import sys

from PyInstaller.config import CONF


_scripts = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("omni_engine_source_build_contract", _scripts / "engine-source-contract.py")
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
datas = _contract.collect_source_data(_scripts.parent / "engine", Path(CONF["workpath"]) / _contract.MANIFEST_NAME)

# Never discover a local CPython/architecture-specific draft-copy binary.
# The POSIX builder explicitly adds the freshly built, qualified extension.
excludedimports = ["omni_core._native_draft_copy"]

# The pinned upstream PyArrow hook collects DLLs under pyarrow/, but not
# delvewheel's adjacent pyarrow.libs directory and its loader order file.
if sys.platform == "win32" and os.environ.get("OMNI_BUILD_WINDOWS_ARM64_FROZEN_CANDIDATE") == "1":
    from PyInstaller.utils.hooks import collect_delvewheel_libs_directory

    datas, binaries = collect_delvewheel_libs_directory("pyarrow", datas=datas)

# The pinned upstream Torch hook follows wheel metadata and preserves the
# nvidia/<name>/lib tree, but its 2026.6 hook set omits these three packages
# that Torch 2.10.0's Linux preload explicitly requires.
if sys.platform.startswith("linux") and os.environ.get("OMNI_ENGINE_BUILD_PROFILE") == "cuda128":
    from PyInstaller.utils.hooks import PY_DYLIB_PATTERNS, collect_dynamic_libs

    binaries = []
    bindepend_symlink_suppression = []
    for package in ("cusparselt", "nvshmem", "cufile"):
        libraries = collect_dynamic_libs(f"nvidia.{package}", search_patterns=PY_DYLIB_PATTERNS + ["lib*.so.*"])
        if not libraries:
            raise RuntimeError(f"The cuda128 lock's nvidia.{package} shared libraries are unavailable.")
        binaries.extend(libraries)
        bindepend_symlink_suppression.append(f"**/nvidia/{package}/lib/lib*.so*")
