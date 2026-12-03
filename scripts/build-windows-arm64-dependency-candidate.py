#!/usr/bin/env python3
"""Build and exercise the opt-in Windows ARM64 dependency runtime; never release it."""

import argparse
import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import shutil
import struct
import subprocess
import sys
import sysconfig
import tarfile
import venv
import zipfile


ROOT = Path(__file__).resolve().parents[1]
LOCKS = ROOT / "engine" / "locks"
UPSTREAM_LOCK = LOCKS / "windows-arm64-candidate-upstream.lock"
BUILD_LOCK = LOCKS / "windows-arm64-candidate-arrow-tools.lock"
PYTHON_VERSION = (3, 11, 9)
ARROW_VERSION = "26.0.1"
ARROW_SOURCE = f"apache-arrow-{ARROW_VERSION}"
ARROW_SHA512 = "2ee7efc6ae5b1a2d2c4f2daa52110d16d2e64c02f27f341b462459341528bdcdc796c043c4834baa80dbcb4bac0219d1c705741485973e9207656124f83e74dd"
ARROW_BZIP2_MACRO_SHA256 = "9f0406ec64d3f72cbcd3733145fa7fb8a701617ac59e88aed5a803b03ff14f98"
ARROW_WHEEL = f"pyarrow-{ARROW_VERSION}-cp311-cp311-win_arm64.whl"
YAML_VERSION = "6.0.4"
YAML_SOURCE = f"pyyaml-{YAML_VERSION}"
YAML_SHA256 = "e24bf71af8a432d7808fabff134d38dfe16d3cbb41f2873bb4b1e42422de0a1a"
YAML_WHEEL = f"{YAML_SOURCE}-py3-none-any.whl"
ARM64 = 0xAA64
ARM64X = 0xA64E
CODECS = ("BROTLI", "BZ2", "LZ4", "SNAPPY", "ZLIB", "ZSTD")
CPP_COMPONENTS = ("ACERO", "COMPUTE", "CSV", "DATASET", "FILESYSTEM", "IPC", "JSON", "PARQUET")
PIN = re.compile(r"([a-z0-9-]+)==([a-zA-Z0-9.+!_-]+) --hash=sha256:([0-9a-f]{64})")
PIP_OPTIONS = {
    "--require-hashes",
    "--only-binary=:all:",
    "--index-url https://pypi.org/simple",
}


def require_native_host():
    if (sys.platform != "win32" or sysconfig.get_platform().lower() != "win-arm64" or
            sys.implementation.name != "cpython" or sys.version_info[:3] != PYTHON_VERSION):
        raise RuntimeError("Candidate requires native Windows ARM64 CPython 3.11.9 (not emulated x64).")
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    query = kernel.IsWow64Process2
    query.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ushort), ctypes.POINTER(ctypes.c_ushort))
    query.restype = ctypes.c_int
    process, host = ctypes.c_ushort(), ctypes.c_ushort()
    if not query(kernel.GetCurrentProcess(), ctypes.byref(process), ctypes.byref(host)):
        raise ctypes.WinError(ctypes.get_last_error())
    if process.value != 0 or host.value != ARM64:
        raise RuntimeError("The process is not native on an ARM64 Windows host.")


def read_pins(path, options):
    pins = {}
    read_options = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("--"):
            read_options.add(line)
            continue
        match = PIN.fullmatch(line)
        if not match or match[1] in pins:
            raise ValueError(f"Expected distinct SHA-256 wheel pins in {path.name}")
        pins[match[1]] = (match[2], match[3])
    if read_options != options:
        raise ValueError(f"Unexpected indexes or pip options in {path.name}")
    return pins


def candidate_pins():
    runtime = read_pins(UPSTREAM_LOCK, PIP_OPTIONS | {"--extra-index-url https://download.pytorch.org/whl/cpu"})
    build = read_pins(BUILD_LOCK, PIP_OPTIONS)
    baseline = runpy.run_path(str(ROOT / "scripts" / "install-engine-lock.py"))
    expected = baseline["parse_lock"](baseline["lock_path"]("windows-x86_64"))
    del expected["pyarrow"]
    expected.update({"numpy": "2.4.6", "ijson": "3.6.0", "imageio-ffmpeg": "0.8.2", "soundfile": "0.14.0"})
    if {name: version for name, (version, _) in runtime.items()} != expected:
        raise ValueError("The ARM64 candidate must retain the existing Windows worker package closure.")
    if not {"numpy", "packaging", "pefile", "setuptools"} <= build.keys() or any(
        build[name] != runtime[name] for name in build.keys() & runtime.keys()
    ):
        raise ValueError("Arrow's build environment must share identical overlapping wheel pins.")
    return runtime, build


def stream_digest(stream, algorithm):
    digest = hashlib.new(algorithm)
    for chunk in iter(lambda: stream.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def file_digest(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return stream_digest(stream, algorithm)


def require_wheelhouse(directory, pins):
    missing = {digest: f"{name}=={version}" for name, (version, digest) in pins.items()}
    for path in directory.iterdir():
        if path.suffix.lower() != ".whl" or not path.is_file() or path.is_symlink():
            continue
        if path.name.lower().startswith("pyarrow-"):
            raise ValueError("Do not supply a PyArrow wheel; the candidate builds it from official ASF source.")
        missing.pop(file_digest(path), None)
    if missing:
        raise ValueError("Missing SHA-256-locked candidate wheels: " + ", ".join(sorted(missing.values())))


def unpack_verified(archive, destination, *, algorithm, digest, label):
    with archive.open("rb") as stream:
        if stream_digest(stream, algorithm) != digest:
            raise ValueError(f"{label} mismatch; provide the exact official source archive.")
        stream.seek(0)
        destination.mkdir()
        with tarfile.open(fileobj=stream, mode="r:gz") as tar:
            tar.extractall(destination, filter="data")


def extract_source(archive, destination):
    unpack_verified(archive, destination, algorithm="sha512", digest=ARROW_SHA512, label="Apache Arrow source SHA-512")
    source = destination / ARROW_SOURCE
    if not (source / "cpp" / "CMakeLists.txt").is_file() or not (source / "python" / "pyproject.toml").is_file():
        raise ValueError("The verified ASF source archive did not expose Arrow C++ and PyArrow.")
    return source


def adapt_arrow_bzip2(source):
    """Adapt only the sealed private Arrow copy's Unix-only bzip2 recipe."""
    path = source / "cpp/cmake_modules/ThirdpartyToolchain.cmake"
    if source.resolve().is_relative_to(ROOT) or path.is_symlink():
        raise ValueError("Adapt bzip2 only in the private extracted Arrow source.")
    original = path.read_text(encoding="utf-8")
    matches = list(re.finditer(r"(?ms)^macro\(build_bzip2\)\n.*?^endmacro\(\)\n", original))
    if len(matches) != 1 or hashlib.sha256(matches[0][0].encode()).hexdigest() != ARROW_BZIP2_MACRO_SHA256:
        raise ValueError("The pinned Arrow source's bzip2 macro differs from the reviewed MSVC adaptation.")
    match = matches[0]
    macro = match[0]
    start = macro.index("  externalproject_add(bzip2_ep")
    end = macro.index('\n\n  file(MAKE_DIRECTORY', start)
    # bzip2 1.0.8's native makefile.msc builds libbz2.lib, not libbz2.a.
    # Keep Arrow's source URLs/hash, release CRT flags and expected bz2.lib path.
    # Its default CC=cl uses the validated native tools PATH; embedded CC quotes
    # would be reparsed incorrectly by ExternalProject's LOG_BUILD wrapper.
    recipe = r'''  get_filename_component(BZIP2_MSVC_BIN "${CMAKE_C_COMPILER}" DIRECTORY)
  find_program(BZIP2_NMAKE NAMES nmake.exe PATHS "${BZIP2_MSVC_BIN}"
               NO_DEFAULT_PATH REQUIRED)
  externalproject_add(bzip2_ep
                      ${EP_COMMON_OPTIONS}
                      CONFIGURE_COMMAND ""
                      BUILD_IN_SOURCE 1
                      BUILD_COMMAND "${BZIP2_NMAKE}" /nologo /f makefile.msc lib
                                    "CFLAGS=${EP_C_FLAGS} ${EP_C_FLAGS_RELEASE} -DBZ_EXPORT -D_FILE_OFFSET_BITS=64"
                      INSTALL_COMMAND "${CMAKE_COMMAND}" -E make_directory
                                      "${BZIP2_PREFIX}/lib" "${BZIP2_PREFIX}/include"
                              COMMAND "${CMAKE_COMMAND}" -E copy
                                      "<SOURCE_DIR>/libbz2.lib" "${BZIP2_STATIC_LIB}"
                              COMMAND "${CMAKE_COMMAND}" -E copy
                                      "<SOURCE_DIR>/bzlib.h" "${BZIP2_PREFIX}/include/bzlib.h"
                      INSTALL_DIR ${BZIP2_PREFIX}
                      URL ${ARROW_BZIP2_SOURCE_URL}
                      URL_HASH "SHA256=${ARROW_BZIP2_BUILD_SHA256_CHECKSUM}"
                      BUILD_BYPRODUCTS "${BZIP2_STATIC_LIB}")'''
    adapted = (macro[:start] + recipe + macro[end:]).replace(
        '  set(BZIP2_INCLUDE_DIR',
        '  target_compile_definitions(BZip2::BZip2 INTERFACE BZ_EXPORT)\n  set(BZIP2_INCLUDE_DIR',
    )
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(original[:match.start()] + adapted + original[match.end():])
    print("Adapted pinned Arrow bzip2 to native MSVC nmake (codec and source hash unchanged).", flush=True)
    return {"id": "arrow-26.0.1-native-msvc-bzip2-v1", "upstreamMacroSha256": ARROW_BZIP2_MACRO_SHA256,
            "adaptedMacroSha256": hashlib.sha256(adapted.encode()).hexdigest()}


def pe_machine(stream, size):
    header = stream.read(64)
    if len(header) != 64 or header[:2] != b"MZ":
        return None
    offset = struct.unpack_from("<I", header, 0x3C)[0]
    if not 64 <= offset <= min(size - 6, 1 << 20):
        return None
    stream.seek(offset)
    signature = stream.read(6)
    if len(signature) != 6 or signature[:4] != b"PE\0\0":
        return None
    return struct.unpack_from("<H", signature, 4)[0]


def verify_arrow_wheel(path):
    if path.name != ARROW_WHEEL or path.is_symlink():
        raise ValueError(f"Expected the repaired {ARROW_WHEEL} wheel from this source build.")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(name.lower() for name in names)):
            raise ValueError("Arrow wheel has duplicate archive entries.")
        if not {"pyarrow/arrow.dll", "pyarrow/parquet.dll", "pyarrow/lib.cp311-win_arm64.pyd",
                "pyarrow/_parquet.cp311-win_arm64.pyd"} <= set(names):
            raise ValueError("Wheel is missing required Arrow/Parquet DLLs or extension modules.")
        metadata = archive.read(f"pyarrow-{ARROW_VERSION}.dist-info/WHEEL").decode("utf-8")
        tags = {line for line in metadata.splitlines() if line.startswith("Tag:")}
        if tags != {"Tag: cp311-cp311-win_arm64"}:
            raise ValueError("Arrow wheel metadata is not the exact CPython 3.11 ARM64 tag.")
        for item in archive.infolist():
            if not item.filename.lower().endswith((".dll", ".pyd")):
                continue
            with archive.open(item) as stream:
                machine = pe_machine(stream, item.file_size)
            # A native-compatible ARM64X CRT DLL can be copied by delvewheel;
            # the Python extensions and Arrow/Parquet libraries must be ARM64.
            hybrid_crt = machine == ARM64X and item.filename.startswith("pyarrow.libs/") and item.filename.lower().endswith(".dll")
            if machine != ARM64 and not hybrid_crt:
                raise ValueError(f"Wheel entry {item.filename} is not an ARM64 PE.")
    return file_digest(path)


def verify_yaml_wheel(path):
    if path.name != YAML_WHEEL or path.is_symlink():
        raise ValueError("PyYAML build tooling must use the expected pure Python wheel.")
    with zipfile.ZipFile(path) as archive:
        metadata = archive.read(f"{YAML_SOURCE}.dist-info/WHEEL").decode("utf-8").splitlines()
        if ("Root-Is-Purelib: true" not in metadata or
                {line for line in metadata if line.startswith("Tag:")} != {"Tag: py3-none-any"} or
                any(name.lower().endswith((".dll", ".pyd", ".so", ".dylib")) for name in archive.namelist())):
            raise ValueError("PyYAML build tooling wheel must be pure Python.")
    return file_digest(path)


def clean_environment():
    blocked = ("ARROW_", "PYARROW_", "PYYAML_", "CMAKE_", "PIP_", "PYTHON", "SETUPTOOLS_SCM_",
               "VCPKG_", "CONDA_", "IMAGEIO_", "FFMPEG_")
    return {
        key.upper(): value for key, value in os.environ.items()
        if not key.upper().startswith(blocked) and key.upper() not in
        {"VIRTUAL_ENV", "CFLAGS", "CXXFLAGS", "LDFLAGS", "CL", "_CL_", "LINK", "_LINK_"}
    }


def native_toolchain(environment, toolset, sdk):
    if not re.fullmatch(r"\d+\.\d+\.\d+", toolset) or not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", sdk):
        raise ValueError("Use an exact reviewed MSVC toolset and Windows SDK version.")
    if (environment.get("VSCMD_ARG_TGT_ARCH", "").lower() != "arm64" or
            environment.get("VSCMD_ARG_HOST_ARCH", "").lower() != "arm64"):
        raise RuntimeError("Start in the ARM64 Native Tools Command Prompt (both MSVC host and target ARM64).")
    if (environment.get("VCTOOLSVERSION", "").rstrip("\\/") != toolset or
            environment.get("WINDOWSSDKVERSION", "").rstrip("\\/") != sdk):
        raise RuntimeError("The active ARM64 MSVC toolset or Windows SDK does not match the reviewed versions.")
    compiler = Path(environment.get("VCTOOLSINSTALLDIR", "")) / "bin" / "Hostarm64" / "arm64" / "cl.exe"
    active = shutil.which("cl.exe", path=environment.get("PATH", ""))
    if not compiler.is_absolute() or not compiler.is_file() or not active or compiler.resolve() != Path(active).resolve():
        raise RuntimeError("The active C/C++ compiler is not the selected native ARM64 MSVC compiler.")
    return compiler


def run(args, environment, cwd, timeout=1800):
    subprocess.run([str(arg) for arg in args], env=environment, cwd=cwd, check=True, timeout=timeout)


def fresh_venv(path):
    venv.EnvBuilder(with_pip=True).create(path)
    return path / "Scripts" / "python.exe"


def install(python, lock, wheelhouses, environment, cwd, *, check=True):
    links = [arg for directory in wheelhouses for arg in ("--find-links", directory)]
    run([python, "-I", "-m", "pip", "--isolated", "install", "--disable-pip-version-check",
         "--no-index", "--no-deps", "--require-hashes", "--only-binary=:all:", *links, "-r", lock], environment, cwd)
    if check:
        run([python, "-I", "-m", "pip", "--isolated", "check"], environment, cwd, timeout=60)


def build_arrow(source, yaml_source, output, wheelhouse, compiler, environment):
    python = fresh_venv(output / "arrow-build-python")
    environment = {**environment, "PATH": str(python.parent) + os.pathsep + environment["PATH"]}
    print("Staging exact Arrow build wheels and building build-only PyYAML.", flush=True)
    install(python, BUILD_LOCK, [wheelhouse], environment, output, check=False)
    yaml_output = output / "build-only-wheel"
    run([python, "-I", "-m", "build", "--wheel", "--no-isolation", "--outdir", yaml_output, yaml_source],
        {**environment, "PYYAML_FORCE_LIBYAML": "0"}, output, timeout=120)
    yaml_wheel = yaml_output / YAML_WHEEL
    yaml_hash = verify_yaml_wheel(yaml_wheel)
    yaml_lock = output / "pyyaml-build-only.lock"
    with yaml_lock.open("x", encoding="utf-8") as stream:
        stream.write(f"pyyaml=={YAML_VERSION} --hash=sha256:{yaml_hash}\n")
    install(python, yaml_lock, [yaml_output], environment, output)
    print("Compiling Apache Arrow and Parquet with the ARM64 MSVC toolchain.", flush=True)
    cmake, ninja = python.parent / "cmake.exe", python.parent / "ninja.exe"
    work, prefix = output / "arrow-cpp-build", output / "arrow-cpp-install"
    flags = [
        "-DCMAKE_CXX_STANDARD=20", "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_UNITY_BUILD=ON",
        f"-DCMAKE_INSTALL_PREFIX={prefix}", f"-DCMAKE_MAKE_PROGRAM={ninja}",
        f"-DCMAKE_C_COMPILER={compiler}", f"-DCMAKE_CXX_COMPILER={compiler}",
        "-DARROW_DEPENDENCY_SOURCE=BUNDLED", "-DARROW_DEPENDENCY_USE_SHARED=OFF", "-DBOOST_SOURCE=BUNDLED",
        "-DARROW_SIMD_LEVEL=NONE", "-DARROW_RUNTIME_SIMD_LEVEL=NONE", "-DARROW_BUILD_SHARED=ON",
        "-DARROW_BUILD_STATIC=OFF", "-DARROW_BUILD_TESTS=OFF", "-DARROW_PACKAGE_KIND=python-wheel-windows",
        *[f"-DARROW_{component}=ON" for component in CPP_COMPONENTS],
        *[f"-DARROW_WITH_{codec}=ON" for codec in CODECS],
    ]
    run([cmake, "-G", "Ninja", "-S", source / "cpp", "-B", work, *flags], environment, output)
    run([cmake, "--build", work, "--target", "install", "--parallel", "2"], environment, output)
    wheel_output, repaired = output / "unrepaired-wheel", output / "repaired-wheel"
    py_environment = {
        **environment,
        "ARROW_HOME": str(prefix),
        "CMAKE_PREFIX_PATH": str(prefix),
        "CMAKE_GENERATOR": "Ninja",
        "CMAKE_BUILD_PARALLEL_LEVEL": "2",
        "PYARROW_BUNDLE_ARROW_CPP": "ON",
        "SETUPTOOLS_SCM_PRETEND_VERSION_FOR_PYARROW": ARROW_VERSION,
        **{f"PYARROW_WITH_{component}": "ON" for component in ("ACERO", "DATASET", "PARQUET")},
    }
    print("Building and repairing the native PyArrow wheel.", flush=True)
    run([python, "-I", "-m", "build", "--wheel", "--no-isolation", "--outdir", wheel_output, source / "python"],
        py_environment, output)
    run([python, "-I", "-m", "delvewheel", "repair", "--ignore-existing", "--with-mangle",
         "--add-path", prefix / "bin", "-w", repaired, wheel_output / ARROW_WHEEL], py_environment, output, timeout=180)
    return repaired / ARROW_WHEEL, yaml_hash


FEATURE_PROBE = """
from io import BytesIO
from pathlib import Path
import imageio
import imageio_ffmpeg
from ijson.backends import yajl2_c
import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
import pypdf
from safetensors.numpy import load, save
import soundfile as sf
import torch

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

values = np.array([1, 2, 3], dtype=np.int32)
require(np.array_equal(torch.from_numpy(values).numpy(), values), 'PyTorch/NumPy roundtrip changed values')
require(np.array_equal(load(save({'fixture': values}))['fixture'], values), 'safetensors roundtrip changed values')
require(list(yajl2_c.items(BytesIO(b'[1,2,3]'), 'item')) == [1,2,3], 'ijson native backend failed')
for codec in ('brotli', 'bz2', 'gzip', 'lz4', 'snappy', 'zstd'):
    require(pa.Codec.is_available(codec), 'missing Arrow codec: ' + codec)

data = pa.table({'n': [1, 2, 3], 'payload': ['a', 'b', 'c']})
for codec in ('none', 'brotli', 'gzip', 'lz4', 'snappy', 'zstd'):
    sink = pa.BufferOutputStream()
    pq.write_table(data, sink, compression=codec)
    require(pq.read_table(pa.BufferReader(sink.getvalue())).equals(data), 'Parquet roundtrip failed: ' + codec)
for codec in (None, 'lz4', 'zstd'):
    sink = pa.BufferOutputStream()
    with ipc.new_file(sink, data.schema, options=ipc.IpcWriteOptions(compression=codec)) as writer:
        writer.write_table(data)
    require(ipc.open_file(sink.getvalue()).read_all().equals(data), 'Arrow IPC roundtrip failed: ' + str(codec))

sndfile = Path(getattr(sf, '_full_path', ''))
require(sndfile.parent.name == '_soundfile_data' and sndfile.name == 'libsndfile_arm64.dll'
        and not hasattr(sf, '_libname'), 'bundled ARM64 libsndfile was not loaded')
for kind in ('WAV', 'FLAC'):
    audio = BytesIO()
    original = np.array([0, 1, -1], dtype=np.int16)
    sf.write(audio, original, 16_000, format=kind, subtype='PCM_16')
    audio.seek(0)
    restored, rate = sf.read(audio, dtype='int16')
    require(rate == 16_000 and np.array_equal(restored, original), 'libsndfile roundtrip failed: ' + kind)
img = BytesIO()
Image.new('RGB', (2, 2), (32, 64, 128)).save(img, format='PNG')
require(imageio.v3.imread(img, extension='.png').shape == (2, 2, 3), 'image decode failed')
pdf = BytesIO()
writer = pypdf.PdfWriter()
writer.add_blank_page(width=10, height=10)
writer.write(pdf)
pdf.seek(0)
require(len(pypdf.PdfReader(pdf).pages) == 1, 'PDF read failed')
print('Native ARM64 dependency roundtrips passed.')
"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arrow-source", type=Path, required=True, help=f"Verified ASF {ARROW_SOURCE}.tar.gz file")
    parser.add_argument("--pyyaml-source", type=Path, required=True, help=f"Pinned PyPI {YAML_SOURCE}.tar.gz (build only)")
    parser.add_argument("--wheelhouse", type=Path, required=True, help="Local wheels downloaded from both candidate locks")
    parser.add_argument("--output-directory", type=Path, required=True, help="New private staging directory")
    parser.add_argument("--msvc-toolset", required=True, help="Exact expected VCToolsVersion from the ARM64 developer prompt")
    parser.add_argument("--windows-sdk", required=True, help="Exact expected WindowsSDKVersion")
    args = parser.parse_args()
    require_native_host()
    runtime, build = candidate_pins()
    environment = clean_environment()
    compiler = native_toolchain(environment, args.msvc_toolset, args.windows_sdk)
    wheelhouse, output = args.wheelhouse.resolve(), args.output_directory.absolute()
    arrow_archive, yaml_archive = args.arrow_source.resolve(), args.pyyaml_source.resolve()
    if not arrow_archive.is_file():
        raise ValueError(f"Provide the official ASF {ARROW_SOURCE}.tar.gz source archive.")
    if not yaml_archive.is_file():
        raise ValueError(f"Provide the official PyPI {YAML_SOURCE}.tar.gz build-only source archive.")
    if not wheelhouse.is_dir():
        raise ValueError("Provide a local wheelhouse populated from both hash-locked candidate input files.")
    if output.exists() or output.is_symlink() or not output.parent.is_dir():
        raise ValueError("Choose a new staging directory under an existing parent; no output is overwritten.")
    require_wheelhouse(wheelhouse, runtime | build)
    output.mkdir()
    source = extract_source(arrow_archive, output / "source")
    bzip2_adaptation = adapt_arrow_bzip2(source)
    yaml_root = output / "yaml-source"
    unpack_verified(yaml_archive, yaml_root, algorithm="sha256", digest=YAML_SHA256, label="Build-only PyYAML source SHA-256")
    wheel, yaml_hash = build_arrow(source, yaml_root / YAML_SOURCE, output, wheelhouse, compiler, environment)
    wheel_hash = verify_arrow_wheel(wheel)

    # A second venv proves the runtime closure without any Arrow compiler tools.
    runtime_lock = output / "windows-arm64-candidate-resolved.lock"
    with runtime_lock.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(UPSTREAM_LOCK.read_text(encoding="utf-8"))
        stream.write(f"\npyarrow=={ARROW_VERSION} --hash=sha256:{wheel_hash}\n")
    print("Installing the sealed candidate in a clean ARM64 runtime and exercising local formats.", flush=True)
    python = fresh_venv(output / "runtime-python")
    probe_environment = {**environment, "PATH": os.pathsep.join([
        str(python.parent), str(Path(environment["SYSTEMROOT"]) / "System32"),
    ])}
    install(python, runtime_lock, [wheel.parent, wheelhouse], probe_environment, output)
    run([python, "-I", "-c", FEATURE_PROBE], probe_environment, output, timeout=180)
    run([python, "-I", ROOT / "tests" / "checks" / "run-windows-live-audio-tests.py"], probe_environment, output, timeout=60)
    run([python, "-I", "-m", "PyInstaller", "--version"], probe_environment, output, timeout=60)

    receipt = {
        "scope": "native-windows-arm64-dependency-candidate",
        "python": ".".join(map(str, PYTHON_VERSION)),
        "pyarrow": {
            "version": ARROW_VERSION, "apacheSourceSha512": ARROW_SHA512,
            "file": wheel.relative_to(output).as_posix(), "sha256": wheel_hash,
        },
        "msvcToolset": args.msvc_toolset, "windowsSdk": args.windows_sdk,
        "builderSourceSha256": file_digest(Path(__file__)),
        "sourceAdaptations": [bzip2_adaptation],
        "buildWheelLockSha256": file_digest(BUILD_LOCK),
        "buildOnlyPyYaml": {"version": YAML_VERSION, "sourceSha256": YAML_SHA256, "wheelSha256": yaml_hash},
        "runtimeWheelLockSha256": file_digest(runtime_lock),
        "runtimeWheelCount": len(runtime) + 1,
        "dependencyRoundtripsPassed": True,
        "encodedWin32AudioFixturePassed": True,
        "installedApplicationTested": False, "cudaDeviceTested": False,
        "releaseQualified": False,
    }
    with (output / "dependency-qualification.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)
        stream.write("\n")
    print(f"Native dependency candidate evidence: {output / 'dependency-qualification.json'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, RuntimeError, ValueError, subprocess.SubprocessError, tarfile.TarError, zipfile.BadZipFile) as error:
        print(f"Windows ARM64 candidate refused: {error}", file=sys.stderr)
        raise SystemExit(1) from None
