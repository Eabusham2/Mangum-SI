"""Native candidate boundary fixtures; no installs, compilation, or brain."""

from pathlib import Path
from hashlib import sha256
import io
import json
import os
import runpy
import shutil
import struct
import subprocess
import sys
import sysconfig
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import URLError
import zipfile


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build-windows-arm64-dependency-candidate.py"
FREEZE_SCRIPT = ROOT / "scripts" / "build-windows-arm64-frozen-candidate.py"
PREPARE_SCRIPT = ROOT / "scripts" / "prepare-windows-arm64-runtime.py"
WHEEL = "pyarrow-26.0.1-cp311-cp311-win_arm64.whl"
WORKER_PE_FILES = (
    "omni-engine.exe", "_internal/python311.dll", "_internal/pyarrow/lib.cp311-win_arm64.pyd",
    "_internal/pyarrow/_parquet.cp311-win_arm64.pyd", "_internal/pyarrow/arrow.dll",
    "_internal/pyarrow/parquet.dll", "_internal/_soundfile_data/libsndfile_arm64.dll",
)
# Exact build_bzip2 macro from the SHA-512-pinned Apache Arrow 26.0.1 source.
BZIP2_UPSTREAM_MACRO = '''macro(build_bzip2)
  message(STATUS "Building BZip2 from source")
  set(BZIP2_PREFIX "${CMAKE_CURRENT_BINARY_DIR}/bzip2_ep-install")
  set(BZIP2_STATIC_LIB
      "${BZIP2_PREFIX}/lib/${CMAKE_STATIC_LIBRARY_PREFIX}bz2${CMAKE_STATIC_LIBRARY_SUFFIX}"
  )

  set(BZIP2_EXTRA_ARGS "CC=${CMAKE_C_COMPILER}" "CFLAGS=${EP_C_FLAGS}")

  if(CMAKE_OSX_SYSROOT)
    list(APPEND BZIP2_EXTRA_ARGS "SDKROOT=${CMAKE_OSX_SYSROOT}")
  endif()

  if(CMAKE_AR)
    list(APPEND BZIP2_EXTRA_ARGS AR=${CMAKE_AR})
  endif()

  if(CMAKE_RANLIB)
    list(APPEND BZIP2_EXTRA_ARGS RANLIB=${CMAKE_RANLIB})
  endif()

  externalproject_add(bzip2_ep
                      ${EP_COMMON_OPTIONS}
                      CONFIGURE_COMMAND ""
                      BUILD_IN_SOURCE 1
                      BUILD_COMMAND ${MAKE} libbz2.a ${MAKE_BUILD_ARGS}
                                    ${BZIP2_EXTRA_ARGS}
                      INSTALL_COMMAND ${MAKE} install -j1 PREFIX=${BZIP2_PREFIX}
                                      ${BZIP2_EXTRA_ARGS}
                      INSTALL_DIR ${BZIP2_PREFIX}
                      URL ${ARROW_BZIP2_SOURCE_URL}
                      URL_HASH "SHA256=${ARROW_BZIP2_BUILD_SHA256_CHECKSUM}"
                      BUILD_BYPRODUCTS "${BZIP2_STATIC_LIB}")

  file(MAKE_DIRECTORY "${BZIP2_PREFIX}/include")
  add_library(BZip2::BZip2 STATIC IMPORTED)
  set_target_properties(BZip2::BZip2 PROPERTIES IMPORTED_LOCATION "${BZIP2_STATIC_LIB}")
  target_include_directories(BZip2::BZip2 BEFORE INTERFACE "${BZIP2_PREFIX}/include")
  set(BZIP2_INCLUDE_DIR "${BZIP2_PREFIX}/include")

  add_dependencies(BZip2::BZip2 bzip2_ep)

  list(PREPEND ARROW_BUNDLED_STATIC_LIBS BZip2::BZip2)
endmacro()
'''


def pe(machine):
    dos = bytearray(64)
    dos[:2] = b"MZ"
    struct.pack_into("<I", dos, 0x3C, 64)
    return bytes(dos) + struct.pack("<4sH", b"PE\0\0", machine)


def windows_handle_stat(info, **changes):
    fields = {name: getattr(info, name) for name in (
        "st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns", "st_ctime_ns",
    )}
    fields.update(st_mode=info.st_mode & ~0o111, st_file_attributes=getattr(info, "st_file_attributes", 0))
    return SimpleNamespace(**(fields | changes))


def put(root, relative, body):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return sha256(body).hexdigest()


def put_json(root, relative, row):
    return put(root, relative, json.dumps(row).encode())


def package_fixture(root, *, version=2, fake_machine=0xAA64, cuda=False, extra_engine=None):
    checkout, stage = root / "checkout", root / "freeze"
    src, frozen = stage / "source/engine", stage / "source/engine-dist/omni-engine"
    checkout.mkdir()
    subprocess.run(["git", "init", "--quiet", str(checkout)], check=True, timeout=10)
    source = {name: put(checkout, name, b"fixture source\n") for name in (
        "engine/worker.py", "scripts/build-engine.ps1", "LICENSE.md", "COMMERCIAL_LICENSE.md", "THIRD_PARTY_NOTICES.md",
    )}
    source["package.json"] = put_json(checkout, "package.json", {"version": "2.0.0", "build": {}})
    source["package-lock.json"] = put_json(checkout, "package-lock.json", {"packages": {"node_modules/fflate": {"version": "0.8.2"}}})
    source["node_modules/fflate/package.json"] = put_json(checkout, "node_modules/fflate/package.json", {"name": "fflate", "version": "0.8.2"})
    engine = {"worker.py": put(src, "worker.py", b"fixture source\n")}
    worker = {name: put(frozen, name, pe(fake_machine if name.endswith("arrow.dll") else 0xAA64)) for name in WORKER_PE_FILES}
    worker["_internal/torch/lib/torch_cpu.dll"] = put(frozen, "_internal/torch/lib/torch_cpu.dll", pe(0xAA64) + b"Torch payload")
    for name, raw in (extra_engine or {}).items():
        source["engine/" + name] = put(checkout, "engine/" + name, raw)
        engine[name] = put(src, name, raw)
        worker["_internal/" + name] = put(frozen, "_internal/" + name, raw)
    if cuda:
        name = "_internal/omni_core/native/omni_mini_littlebit_cuda_f64.dll"
        worker[name] = put(frozen, name, pe(0x8664))
    dependency = {
        "scope": "native-windows-arm64-dependency-candidate", "python": "3.11.9",
        "dependencyRoundtripsPassed": True, "encodedWin32AudioFixturePassed": True, "releaseQualified": False,
    }
    row = {
        "version": version, "scope": "native-windows-arm64-frozen-worker-candidate",
        "workerArchitecture": "arm64", "worker": "source/engine-dist/omni-engine/omni-engine.exe",
        "workerExecutableSha256": worker["omni-engine.exe"], "pythonDllSha256": worker["_internal/python311.dll"],
        "sourceInventorySha256": put_json(stage, "worker-source-inventory.json", source),
        "dependencyReceiptSha256": put_json(stage, "dependency-qualification.json", dependency),
        "desktopPayloadInventorySha256": put_json(stage, "desktop-payload-inventory.json", {"engine": engine, "engine-runtime": worker}),
        "nativeWorkerHealthOnlyPassed": True, "vulkanSidecarBuilt": True, "nativeFormatLibrariesPeVerified": True,
        "cudaDeviceTested": False, "installedApplicationTested": False, "releaseQualified": False,
    }
    return checkout, stage / "worker-qualification.json", put_json(stage, "worker-qualification.json", row)


class WindowsArm64RuntimeDownloadTests(unittest.TestCase):
    URL = "https://dlcdn.apache.org/arrow/arrow-26.0.1/apache-arrow-26.0.1.tar.gz"
    ARCHIVE = "https://archive.apache.org/dist/arrow/arrow-26.0.1/apache-arrow-26.0.1.tar.gz"

    def response(self, body, url=None):
        response = io.BytesIO(body)
        response.url = url or self.URL
        return response

    def test_runtime_wheel_downloads_keep_each_locks_index_scope_separate(self):
        main = runpy.run_path(str(PREPARE_SCRIPT))["main"]
        dependency = runpy.run_path(str(SCRIPT))
        environment = {"VCTOOLSVERSION": "14.0\\", "WINDOWSSDKVERSION": "10.0\\"}
        commands = []

        def run(command, *args, **kwargs):
            if "pip" not in command:
                raise RuntimeError("stop before native build")
            commands.append(command)

        dependency.update(require_native_host=lambda: None, native_toolchain=lambda *args: None, run=run)
        compiler = {"windows_msvc_environment": lambda *args, **kwargs: environment}
        loader = SimpleNamespace(run_path=lambda path: dependency if path == str(SCRIPT) else compiler)
        metadata = {"urls": [{"filename": dependency["YAML_SOURCE"] + ".tar.gz", "packagetype": "sdist",
                              "digests": {"sha256": dependency["YAML_SHA256"]},
                              "url": "https://files.pythonhosted.org/fixture/pyyaml.tar.gz"}]}
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "runtime"
            with patch.object(sys, "argv", [str(PREPARE_SCRIPT), "--output-directory", str(output)]), \
                    patch.dict(main.__globals__, {"runpy": loader, "download": lambda *args, **kwargs: None,
                                                 "fetch": lambda *args, **kwargs: metadata}):
                with self.assertRaisesRegex(RuntimeError, "stop before native build"):
                    main()
            base = [sys.executable, "-I", "-m", "pip", "--isolated", "download", "--no-deps",
                    "--require-hashes", "--only-binary=:all:"]
            self.assertEqual(commands, [base + ["-r", dependency["UPSTREAM_LOCK"], "-d", output / "wheels"],
                                        base + ["-r", dependency["BUILD_LOCK"], "-d", output / "wheels"]])

    def test_source_download_retries_timeout_without_retaining_partial_bytes(self):
        download = runpy.run_path(str(PREPARE_SCRIPT))["download"]
        partial = self.response(b"")
        body = b"verified archive"
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source.tar.gz"
            with patch.object(partial, "read", side_effect=[b"partial prefix", TimeoutError("read timed out")]), \
                    patch.dict(download.__globals__, {"urlopen": lambda *a, **k: next(responses), "sleep": lambda _: None}):
                responses = iter((partial, self.response(body)))
                try:
                    download(self.URL, destination, "sha256", sha256(body).hexdigest())
                except TimeoutError as error:
                    self.fail(f"Source timeout was not retried: {error}")
            self.assertEqual(destination.read_bytes(), body)

    def test_source_download_falls_back_to_official_archive_after_bounded_retries(self):
        download = runpy.run_path(str(PREPARE_SCRIPT))["download"]
        attempts = []
        body = b"verified archive"

        def request(url, *, timeout):
            attempts.append(url)
            if url == self.URL:
                raise URLError("connection timed out")
            self.assertEqual(url, self.ARCHIVE)
            return self.response(body, url)

        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source.tar.gz"
            with patch.dict(download.__globals__, {"urlopen": request, "sleep": lambda _: None}):
                try:
                    download(self.URL, destination, "sha256", sha256(body).hexdigest(), fallback_urls=(self.ARCHIVE,))
                except (TypeError, URLError) as error:
                    self.fail(f"Official source fallback was not attempted: {error}")
            self.assertEqual(destination.read_bytes(), body)
            self.assertEqual(attempts, [self.URL] * 3 + [self.ARCHIVE])

    def test_source_download_exhaustion_names_url_and_removes_only_its_partial_file(self):
        download = runpy.run_path(str(PREPARE_SCRIPT))["download"]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source.tar.gz"
            sibling = Path(directory) / "unrelated.tar.gz"
            sibling.write_bytes(b"keep me")
            # Fail after a write, not just while opening the connection.
            def request(*args, **kwargs):
                response = self.response(b"")
                response.read = unittest.mock.Mock(side_effect=[b"partial", URLError("connection reset")])
                return response

            with patch.dict(download.__globals__, {"urlopen": request, "sleep": lambda _: None}):
                with self.assertRaisesRegex((RuntimeError, URLError), "https://dlcdn.apache.org/arrow/"):
                    download(self.URL, destination, "sha256", "0" * 64)
            self.assertFalse(destination.exists())
            self.assertEqual(sibling.read_bytes(), b"keep me")

    def test_source_integrity_failure_is_terminal_and_removes_owned_file(self):
        download = runpy.run_path(str(PREPARE_SCRIPT))["download"]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source.tar.gz"
            with patch.dict(download.__globals__, {"urlopen": lambda *a, **k: self.response(b"wrong archive")}):
                with self.assertRaisesRegex(ValueError, "checked-in digest"):
                    download(self.URL, destination, "sha256", "0" * 64)
            self.assertFalse(destination.exists())

    def test_source_download_refuses_existing_destination_without_changing_it(self):
        download = runpy.run_path(str(PREPARE_SCRIPT))["download"]
        with tempfile.TemporaryDirectory() as directory:
            destination = Path(directory) / "source.tar.gz"
            destination.write_bytes(b"pre-existing archive")
            with patch.dict(download.__globals__, {"urlopen": lambda *a, **k: self.response(b"new archive")}):
                with self.assertRaises(FileExistsError):
                    download(self.URL, destination, "sha256", "0" * 64)
            self.assertEqual(destination.read_bytes(), b"pre-existing archive")

    def test_source_download_rejects_non_https_request_and_redirect(self):
        download = runpy.run_path(str(PREPARE_SCRIPT))["download"]
        for url, redirect in ((self.URL.replace("https:", "http:"), self.URL),
                              (self.URL, self.URL.replace("https:", "http:"))):
            with self.subTest(url=url, redirect=redirect), tempfile.TemporaryDirectory() as directory:
                destination = Path(directory) / "source.tar.gz"
                with patch.dict(download.__globals__, {"urlopen": lambda *a, **k: self.response(b"", redirect)}):
                    with self.assertRaisesRegex(ValueError, "HTTPS"):
                        download(url, destination, "sha256", sha256(b"").hexdigest())
                self.assertFalse(destination.exists())


class WindowsArm64SourceCandidateTests(unittest.TestCase):
    def candidate(self):
        self.assertTrue(SCRIPT.is_file(), "Native dependency candidate builder is missing")
        return runpy.run_path(str(SCRIPT))

    def test_bzip2_adaptation_refuses_unreviewed_source_without_writing(self):
        script = self.candidate()
        self.assertIn("adapt_arrow_bzip2", script)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            path = source / "cpp/cmake_modules/ThirdpartyToolchain.cmake"
            changed = BZIP2_UPSTREAM_MACRO.replace("libbz2.a", "unreviewed.a")
            put(source, path.relative_to(source), changed.encode())
            with self.assertRaisesRegex(ValueError, "pinned Arrow.*bzip2"):
                script["adapt_arrow_bzip2"](source)
            self.assertEqual(path.read_text(), changed)

    @unittest.skipUnless(shutil.which("cmake") and shutil.which("ninja"), "CMake/Ninja are needed for the no-compiler command fixture")
    def test_bzip2_uses_native_nmake_msvc_library_and_keeps_source_hash(self):
        script = self.candidate()
        self.assertIn("adapt_arrow_bzip2", script)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory).resolve()
            path = source / "cpp/cmake_modules/ThirdpartyToolchain.cmake"
            put(source, path.relative_to(source), BZIP2_UPSTREAM_MACRO.encode())
            evidence = script["adapt_arrow_bzip2"](source)
            self.assertEqual(evidence["upstreamMacroSha256"], "9f0406ec64d3f72cbcd3733145fa7fb8a701617ac59e88aed5a803b03ff14f98")
            self.assertEqual(evidence["adaptedMacroSha256"], sha256(path.read_bytes()).hexdigest())
            native = source / "native tools"
            put(native, "nmake.exe", b"not executed by this fixture")
            (native / "nmake.exe").chmod(0o755)
            build = source / "build"
            driver = source / "CMakeLists.txt"
            driver.write_text('''
cmake_minimum_required(VERSION 3.25)
project(bzip2_command_fixture LANGUAGES NONE)
include(ExternalProject)
set(CMAKE_BUILD_TYPE Release)
set(EP_COMMON_OPTIONS LOG_BUILD 1 LOG_INSTALL 1 LOG_DOWNLOAD 1 LOG_OUTPUT_ON_FAILURE 1)
set(CMAKE_C_COMPILER "''' + (native / "cl.exe").as_posix() + '''")
set(EP_C_FLAGS "/DWIN32 /D_WINDOWS")
set(EP_C_FLAGS_RELEASE "/O2 /MD /DNDEBUG")
set(CMAKE_STATIC_LIBRARY_PREFIX "")
set(CMAKE_STATIC_LIBRARY_SUFFIX ".lib")
set(ARROW_BZIP2_SOURCE_URL "https://sourceware.org/pub/bzip2/bzip2-1.0.8.tar.gz")
set(ARROW_BZIP2_BUILD_SHA256_CHECKSUM "ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269")
include("''' + path.as_posix() + '''")
build_bzip2()
foreach(field INSTALL_COMMAND URL URL_HASH BUILD_BYPRODUCTS)
  get_target_property(value bzip2_ep "_EP_${field}")
  file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/${field}.txt" "${value}")
endforeach()
get_target_property(value BZip2::BZip2 INTERFACE_COMPILE_DEFINITIONS)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/definitions.txt" "${value}")
''', encoding="utf-8")
            subprocess.run([shutil.which("cmake"), "-G", "Ninja", "-S", source, "-B", build,
                            "-DCMAKE_MAKE_PROGRAM=" + shutil.which("ninja")],
                           check=True, capture_output=True, text=True, timeout=15)
            logged_build = next(build.rglob("bzip2_ep-build-Release.cmake"))
            # Execute the real LOG_BUILD wrapper, stopping only at process launch.
            # This catches an embedded quote being reparsed by generated CMake.
            capture = source / "capture.cmake"
            capture.write_text('''
function(execute_process)
  cmake_parse_arguments(PROCESS "" "RESULT_VARIABLE;OUTPUT_FILE;ERROR_FILE;WORKING_DIRECTORY" "COMMAND" ${ARGN})
  file(WRITE "''' + (build / "BUILD_COMMAND.txt").as_posix() + '''" "${PROCESS_COMMAND}")
  set(${PROCESS_RESULT_VARIABLE} 0 PARENT_SCOPE)
endfunction()
include("''' + logged_build.as_posix() + '''")
''', encoding="utf-8")
            result = subprocess.run([shutil.which("cmake"), "-P", capture], check=True, capture_output=True, text=True, timeout=15)
            command = (build / "BUILD_COMMAND.txt").read_text().split(";")
            self.assertEqual(command, [(native / "nmake.exe").as_posix(), "/nologo", "/f", "makefile.msc", "lib",
                                       "CFLAGS=/DWIN32 /D_WINDOWS /O2 /MD /DNDEBUG -DBZ_EXPORT -D_FILE_OFFSET_BITS=64"])
            self.assertEqual(result.stderr, "")
            install = (build / "INSTALL_COMMAND.txt").read_text().split(";")
            self.assertIn("<SOURCE_DIR>/libbz2.lib", install)
            self.assertIn((build / "bzip2_ep-install/lib/bz2.lib").as_posix(), install)
            self.assertIn("<SOURCE_DIR>/bzlib.h", install)
            self.assertEqual((build / "URL_HASH.txt").read_text(), "SHA256=ab5a03176ee106d3f0fa90e381da478ddae405918153cca248e682cd0c4a2269")
            self.assertEqual((build / "definitions.txt").read_text(), "BZ_EXPORT")

    def test_official_runtime_candidates_keep_the_same_package_closure(self):
        script = self.candidate()
        runtime, build = script["candidate_pins"]()
        self.assertEqual(len(runtime), 32)
        self.assertNotIn("pyarrow", runtime)  # only built from the sealed ASF source
        self.assertEqual(runtime["torch"][0], "2.10.0+cpu")
        self.assertEqual(runtime["numpy"][0], "2.4.6")
        self.assertEqual(runtime["soundfile"][0], "0.14.0")
        self.assertEqual(build["cmake"][0], "4.1.2")
        self.assertEqual(build["numpy"], runtime["numpy"])
        self.assertNotIn("torch", build)

    def test_bundled_arrow_wheel_content_must_be_native_even_when_tags_claim_native(self):
        verify = self.candidate()["verify_arrow_wheel"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / WHEEL

            def write(machine, bundle_parquet):
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("pyarrow/lib.cp311-win_arm64.pyd", pe(machine))
                    archive.writestr("pyarrow/_parquet.cp311-win_arm64.pyd", pe(0xAA64))
                    archive.writestr("pyarrow/arrow.dll", pe(0xAA64))
                    if bundle_parquet:
                        archive.writestr("pyarrow/parquet.dll", pe(0xAA64))
                    archive.writestr("pyarrow-26.0.1.dist-info/WHEEL", "Wheel-Version: 1.0\nTag: cp311-cp311-win_arm64\n")

            write(0x8664, True)
            with self.assertRaisesRegex(ValueError, "not an ARM64 PE"):
                verify(wheel)
            write(0xAA64, False)
            with self.assertRaisesRegex(ValueError, "required Arrow/Parquet"):
                verify(wheel)
            write(0xAA64, True)
            self.assertRegex(verify(wheel), r"^[0-9a-f]{64}$")

    def test_source_checksum_is_checked_before_unpacking(self):
        extract = self.candidate()["extract_source"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            archive = root / "unreviewed.tar.gz"
            archive.write_bytes(b"not the official tarball")
            output = root / "source"
            with self.assertRaisesRegex(ValueError, "Apache Arrow source SHA-512 mismatch"):
                extract(archive, output)
            self.assertFalse(output.exists())

    def test_preflight_names_missing_wheel_before_expensive_native_work(self):
        require = self.candidate()["require_wheelhouse"]
        pins = {"torch": ("2.10.0+cpu", sha256(b"expected bytes").hexdigest())}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wheel = root / "torch-2.10.0+cpu-cp311-cp311-win_arm64.whl"
            wheel.write_bytes(b"wrong bytes")
            with self.assertRaisesRegex(ValueError, r"torch==2\.10\.0\+cpu"):
                require(root, pins)
            wheel.write_bytes(b"expected bytes")
            require(root, pins)

    def test_build_only_yaml_wheel_cannot_hide_a_native_extension(self):
        script = self.candidate()
        self.assertIn("libcst", script["candidate_pins"]()[1])
        verify = script["verify_yaml_wheel"]
        with tempfile.TemporaryDirectory() as directory:
            wheel = Path(directory) / "pyyaml-6.0.4-py3-none-any.whl"
            for has_extension in (True, False):
                with zipfile.ZipFile(wheel, "w") as archive:
                    archive.writestr("yaml/__init__.py", b"")
                    archive.writestr("pyyaml-6.0.4.dist-info/WHEEL", "Root-Is-Purelib: true\nTag: py3-none-any\n")
                    if has_extension:
                        archive.writestr("yaml/_yaml.pyd", pe(0x8664))
                if has_extension:
                    with self.assertRaisesRegex(ValueError, "pure Python"):
                        verify(wheel)
                else:
                    self.assertRegex(verify(wheel), r"^[0-9a-f]{64}$")

    def test_frozen_worker_guard_refuses_a_git_checkout_even_with_a_matching_marker(self):
        self.assertTrue(FREEZE_SCRIPT.is_file(), "Native worker freeze entry point is missing")
        script = runpy.run_path(str(FREEZE_SCRIPT))
        verify = script["verify_scratch"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "source"
            root.mkdir()
            marker = {"format": "omni-windows-arm64-freeze-scratch", "dependencyReceiptSha256": "b" * 64}
            (root / script["SCRATCH_MARKER"]).write_text(json.dumps(marker), encoding="utf-8")
            verify(root, "b" * 64)
            with self.assertRaisesRegex(ValueError, "dependency receipt"):
                verify(root, "a" * 64)
            (root / ".git").mkdir()
            with self.assertRaisesRegex(ValueError, "not a Git checkout"):
                verify(root, "b" * 64)

    def test_frozen_worker_requires_arm64_worker_python_and_format_libraries(self):
        self.assertTrue(FREEZE_SCRIPT.is_file(), "Native worker freeze entry point is missing")
        verify = runpy.run_path(str(FREEZE_SCRIPT))["verify_frozen_binaries"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "_internal").mkdir()
            (root / "omni-engine.exe").write_bytes(pe(0xAA64))
            python = root / "_internal" / "python311.dll"
            python.write_bytes(pe(0x8664))
            with self.assertRaisesRegex(ValueError, "python311.dll is not an ARM64 PE"):
                verify(root)
            python.write_bytes(pe(0xAA64))
            with self.assertRaisesRegex(ValueError, "Missing required frozen worker binary.*pyarrow"):
                verify(root)
            for relative in ("pyarrow/lib.cp311-win_arm64.pyd", "pyarrow/_parquet.cp311-win_arm64.pyd",
                             "pyarrow/arrow.dll", "pyarrow/parquet.dll", "_soundfile_data/libsndfile_arm64.dll"):
                binary = root / "_internal" / relative
                binary.parent.mkdir(exist_ok=True)
                binary.write_bytes(pe(0xAA64))
            verify(root)

    def test_payload_hash_accepts_windows_filename_execute_bits_only(self):
        inventory = runpy.run_path(str(FREEZE_SCRIPT))["payload_tree"]
        real_fstat = os.fstat
        body = pe(0xAA64)
        for suffix in (".exe", ".EXE", ".bat", ".cmd", ".com"):
            with self.subTest(suffix=suffix), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                executable = root / ("fixture" + suffix)
                executable.write_bytes(body)
                executable.chmod(0o777)
                with patch.object(sys, "platform", "win32"), \
                        patch.object(os, "fstat", side_effect=lambda fd: windows_handle_stat(real_fstat(fd))):
                    try:
                        observed = inventory(root)
                    except ValueError as error:
                        self.fail(f"Unchanged Windows executable was rejected: {error}")
                self.assertEqual(observed, {executable.name: sha256(body).hexdigest()})

    def test_payload_hash_still_rejects_handle_metadata_changes_before_and_during_read(self):
        inventory = runpy.run_path(str(FREEZE_SCRIPT))["payload_tree"]
        real_fstat = os.fstat
        for boundary in ("before", "during"):
            for field in ("st_dev", "st_ino", "st_mode", "st_size", "st_mtime_ns", "st_ctime_ns", "st_file_attributes"):
                with self.subTest(boundary=boundary, field=field), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    executable = root / "omni-engine.exe"
                    executable.write_bytes(pe(0xAA64))
                    executable.chmod(0o777)
                    calls = 0

                    def changed_stat(fd):
                        nonlocal calls
                        calls += 1
                        info = windows_handle_stat(real_fstat(fd))
                        if calls == (1 if boundary == "before" else 2):
                            value = getattr(info, field)
                            setattr(info, field, value & ~0o222 if field == "st_mode" else value + 1)
                        return info

                    with patch.object(sys, "platform", "win32"), patch.object(os, "fstat", side_effect=changed_stat):
                        with self.assertRaisesRegex(ValueError, f"changed {boundary} verification"):
                            inventory(root)

    def package_verifier(self):
        script = runpy.run_path(str(FREEZE_SCRIPT))
        self.assertIn("verify_package_candidate", script, "The normal package path needs a frozen candidate verifier")
        return script["verify_package_candidate"]

    def test_native_source_inventory_copies_unstaged_script_move(self):
        inventory = runpy.run_path(str(FREEZE_SCRIPT))["source_inventory"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkout, _, _ = package_fixture(root)
            old = "scripts/probe.py"
            new = "tests/checks/probe.py"
            body = b"# fixture check\n"
            expected = put(checkout, old, body)
            subprocess.run(["git", "-C", str(checkout), "add", "--", old], check=True, timeout=10)
            (checkout / new).parent.mkdir(parents=True)
            (checkout / old).rename(checkout / new)
            copied = root / "copied"
            snapshot = inventory(checkout, os.environ, copied)
            self.assertNotIn(old, snapshot)
            self.assertEqual(snapshot[new], expected)
            self.assertEqual((copied / new).read_bytes(), body)
            self.assertFalse((copied / old).exists())

    def test_exact_frozen_payload_can_be_selected_and_verified_in_package_resources(self):
        verify = self.package_verifier()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkout, receipt, seal = package_fixture(root)
            selected = verify(receipt, seal, source_root=checkout)
            for name, path in (("engine", "source/engine"), ("engine-runtime", "source/engine-dist/omni-engine")):
                self.assertEqual(Path(selected[name]), receipt.parent / path)
                shutil.copytree(selected[name], root / "resources" / name)
            self.assertEqual(verify(receipt, seal, resources=root / "resources")["receiptSha256"], seal)
            self.assertFalse(selected["releaseQualified"])
            put(root / "resources/engine-runtime", "_internal/torch/lib/torch_cpu.dll", pe(0xAA64) + b"changed")
            with self.assertRaisesRegex(ValueError, "payload.*differs"):
                verify(receipt, seal, resources=root / "resources")

    def test_cpu_cudart_mock_and_headers_remain_sealed_package_data(self):
        verify = self.package_verifier()
        sources = {
            "_internal/torch/_inductor/codegen/cuda/cutlass_lib_extensions/cutlass_mock_imports/cuda/cudart.py":
                b"class cudaError_t:\n    cudaSuccess = True\n",
            "_internal/torch/include/ATen/cuda/cudart_stub.h": b"// CPU distribution header\n",
            "_internal/torch/include/cudart.h": b"// runtime declarations, not a runtime binary\n",
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkout, receipt, _ = package_fixture(root)
            worker = receipt.parent / "source/engine-dist/omni-engine"
            row = json.loads(receipt.read_text())
            inventory = json.loads((receipt.parent / "desktop-payload-inventory.json").read_text())
            for name, body in sources.items():
                inventory["engine-runtime"][name] = put(worker, name, body)
            row["desktopPayloadInventorySha256"] = put_json(receipt.parent, "desktop-payload-inventory.json", inventory)
            seal = put_json(receipt.parent, receipt.name, row)
            try:
                selected = verify(receipt, seal, source_root=checkout)
            except ValueError as error:
                self.fail(f"Pinned CPU-only Torch source data was rejected: {error}")
            resources = root / "resources"
            for role in ("engine", "engine-runtime"):
                shutil.copytree(selected[role], resources / role)
            verify(receipt, seal, resources=resources)
            for name, body in sources.items():
                put(resources / "engine-runtime", name, body + b"tampered")
                with self.assertRaisesRegex(ValueError, "payload.*differs"):
                    verify(receipt, seal, resources=resources)
                put(resources / "engine-runtime", name, body)

    def test_unqualified_gpu_artifacts_still_fail_with_the_exact_payload_path(self):
        inventory = runpy.run_path(str(FREEZE_SCRIPT))["payload_inventory"]
        names = ("mini-cuda-f64-manifest.json", "omni_mini_littlebit_cuda_f64.dll", "omni_mini_littlebit_cuda_f64.so",
                 "cuda-integer-manifest.json", "hip-integer-manifest.json", "omni_cuda_packed_integer.dll",
                 "omni_hip_packed_integer.dll", "torch_cuda.dll", "cudart64_13.dll", "CUDART64_12.DLL",
                 "cudart.pyd", "cudart.so.12", "cudart.dylib", "cudart_static.lib", "cudart_static.a",
                 "cudart.obj", "cudart.ptx")
        for name in names:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                checkout, receipt, _ = package_fixture(Path(directory).resolve())
                relative = "_internal/unexpected/" + name
                worker = receipt.parent / "source/engine-dist/omni-engine"
                put(worker, relative, b"{}" if name.endswith(".json") else pe(0xAA64))
                with self.assertRaises(ValueError) as rejected:
                    inventory(receipt.parent / "source/engine", worker, staged=True)
                self.assertIn(relative, str(rejected.exception))

    def test_local_native_cuda_qualification_adds_only_the_verified_detached_sidecar(self):
        from tests.engine.test_engine_schema_lock_contract import CUDA_BUILD, pe_fixture
        verify = self.package_verifier()
        kernel_sources = {"omni_core/kernels/" + name: (CUDA_BUILD.KERNELS / name).read_bytes() for name in CUDA_BUILD.SOURCES}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            checkout, receipt, seal = package_fixture(root, extra_engine=kernel_sources)
            selected = verify(receipt, seal, source_root=checkout)
            resources = root / "resources"
            for role in ("engine", "engine-runtime"):
                shutil.copytree(selected[role], resources / role)
            executable = resources / "engine-runtime/omni-engine.exe"
            # This package fixture also needs the complete PE32+ header that
            # the CUDA sidecar packager checks (beyond the frozen-worker probe).
            for worker in (executable, Path(selected["engine-runtime"]) / executable.name):
                worker.write_bytes(pe_fixture(0xAA64, dll=False))
            row = json.loads(receipt.read_text())
            inventory = json.loads((receipt.parent / "desktop-payload-inventory.json").read_text())
            row["workerExecutableSha256"] = inventory["engine-runtime"][executable.name] = sha256(executable.read_bytes()).hexdigest()
            row["desktopPayloadInventorySha256"] = put_json(receipt.parent, "desktop-payload-inventory.json", inventory)
            seal = put_json(receipt.parent, receipt.name, row)
            for path in ("engine/omni_core/native", "engine-runtime/_internal/omni_core/native", "licenses"):
                (resources / path).mkdir(parents=True)
            stage = root / "cuda-stage"
            binary = "omni_mini_littlebit_cuda_f64.dll"
            manifest = {"format": "omni-mini-cuda-f64-kernel", "version": 1, "abi": 1, "backend": "cuda",
                "platform": "win32", "architecture": "arm64", "file": binary, "sm": "121",
                "operations": ["mini-littlebit-ordered-f64"], "sourceSha256": CUDA_BUILD.source_identity(),
                "sha256": put(stage, binary, pe_fixture(0xAA64, dll=True)),
                "compiler": "Cuda compilation tools, release 13.4, V13.4.92",
                "deviceQualificationPerformed": False, "kernelDynamicDeviceAllocations": False}
            put_json(stage, "mini-cuda-f64-manifest.json", manifest)
            put(stage, "NVIDIA-CUDA-13.4-LICENSE.txt", b"fixture license")
            with patch.object(sys, "platform", "win32"), patch.object(sysconfig, "get_platform", return_value="win-arm64"):
                CUDA_BUILD.stage_desktop_package(resources, stage, desktop_arch="arm64")
                with self.assertRaisesRegex(ValueError, "cannot contain.*CUDA"):
                    verify(receipt, seal, resources=resources)
                checked = verify(receipt, seal, resources=resources, native_cuda_stage=stage)
                self.assertTrue(checked["nativeCudaSidecar"]["sourceAndFrozenCopiesVerified"])
                self.assertFalse(checked["nativeCudaSidecar"]["deviceQualificationPerformed"])
                self.assertFalse(checked["releaseQualified"])
                sidecar = resources / "engine-runtime/_internal/omni_core/native" / binary
                original = sidecar.read_bytes()
                sidecar.write_bytes(original + b"tampered")
                with self.assertRaises(ValueError):
                    verify(receipt, seal, resources=resources, native_cuda_stage=stage)
                sidecar.write_bytes(original)
                put(resources / "engine-runtime", "_internal/unexpected/cudart64_13.dll", b"foreign runtime")
                with self.assertRaisesRegex(ValueError, "cannot contain.*CUDA"):
                    verify(receipt, seal, resources=resources, native_cuda_stage=stage)

    def test_native_candidate_rejects_tampered_or_stale_source_and_companion_receipts(self):
        verify = self.package_verifier()
        with tempfile.TemporaryDirectory() as directory:
            checkout, receipt, seal = package_fixture(Path(directory).resolve())
            with self.assertRaisesRegex(ValueError, "qualification receipt.*SHA-256"):
                verify(receipt, "0" * 64, source_root=checkout)
            put(checkout, "engine/new_source.py", b"unaccounted source\n")
            with self.assertRaisesRegex(ValueError, "checkout.*differs"):
                verify(receipt, seal, source_root=checkout)
            put(receipt.parent, "dependency-qualification.json", b"{}")
            with self.assertRaisesRegex(ValueError, "dependency receipt.*SHA-256"):
                verify(receipt, seal, source_root=checkout)

    def test_native_candidate_rejects_old_receipts_foreign_pe_and_cuda_payloads(self):
        verify = self.package_verifier()
        for changes, error in (({"version": 1}, "frozen worker qualification"),
                               ({"fake_machine": 0x8664}, "arrow.dll is not an ARM64 PE"),
                               ({"cuda": True}, "candidate cannot contain.*CUDA")):
            with self.subTest(changes=changes), tempfile.TemporaryDirectory() as directory:
                checkout, receipt, seal = package_fixture(Path(directory).resolve(), **changes)
                with self.assertRaisesRegex(ValueError, error):
                    verify(receipt, seal, source_root=checkout)

    @unittest.skipIf(sys.platform == "win32", "This case checks a non-Windows host")
    def test_non_windows_cannot_enter_the_build_path(self):
        with self.assertRaisesRegex(RuntimeError, "native Windows ARM64 CPython 3.11.9"):
            self.candidate()["require_native_host"]()


if __name__ == "__main__":
    unittest.main()
