"""Local signed-package diagnostic. No brain, training, download or installer."""
from contextlib import closing, contextmanager, nullcontext
import faulthandler
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import stat
import sys
import sysconfig
from tempfile import TemporaryDirectory
from time import monotonic
from types import SimpleNamespace

from video_runtime import _native_header


def _json_digest(value):
    return sha256(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _owned_directory(path):
    if not path.is_absolute() or path.resolve(strict=True) != path or not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError("Codec qualification needs original, absolute package and runtime directories.")
    return path


def _identity(info):
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@contextmanager
def _owned_file(path, limit, *, size=None):
    try:
        info = path.lstat()
    except FileNotFoundError as error:
        raise ValueError("Reviewed codec payload is missing.") from error
    if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= limit or size is not None and info.st_size != size:
        raise ValueError("Reviewed codec payload is not an exact bounded regular file.")
    identity = _identity(info)
    with path.open("rb") as file:
        if _identity(os.fstat(file.fileno())) != identity:
            raise ValueError("Reviewed codec payload identity changed before read.")
        yield file
        if _identity(os.fstat(file.fileno())) != identity or _identity(path.lstat()) != identity:
            raise ValueError("Reviewed codec payload identity changed during read.")


def _read_json(path):
    def pairs(rows):
        value = {}
        for key, item in rows:
            if key in value:
                raise ValueError("Duplicate key in reviewed codec metadata.")
            value[key] = item
        return value
    with _owned_file(path, 512 * 1024) as file:
        return json.load(file, object_pairs_hook=pairs)


def _hash_file(path, limit, *, size=None, executable=False, copy=None, cancelled=lambda: False):
    digest = sha256()
    with _owned_file(path, limit, size=size) as file:
        if executable:
            _native_header(file, "win32-arm64")
            file.seek(0)
        with (copy.open("xb") if copy is not None else nullcontext()) as target:
            for block in iter(lambda: file.read(1024 * 1024), b""):
                if cancelled():
                    raise InterruptedError("Local codec probe stopped during byte verification.")
                digest.update(block)
                if target is not None:
                    target.write(block)
    return digest.hexdigest()


def stage_reviewed_codec(licenses, bundle, scratch, *, admit=None, cancelled=lambda: False):
    licenses, bundle, scratch = map(_owned_directory, map(Path, (licenses, bundle, scratch)))
    policy = _read_json(licenses / "ffmpeg-runtime-policy.json")["executable"]
    manifest = _read_json(licenses / "ffmpeg-runtime-manifest.json")
    provisioning = policy["automaticProvisioning"]
    variants = [row for row in manifest["artifacts"] if row["target"] == "win32-arm64"]
    if (manifest.get("schemaVersion") != 1 or manifest.get("component") != "FFmpeg" or policy["bundled"] is not False
            or provisioning["status"] != "ready-pinned" or provisioning["manifestFile"] != "ffmpeg-runtime-manifest.json"
            or provisioning["executeDownloadedSetupScripts"] is not False
            or provisioning["manifestContentSha256"] != _json_digest(manifest) or len(variants) != 1):
        raise ValueError("Installed package does not pin the reviewed Windows ARM64 codec.")
    artifact = variants[0]
    if not all(artifact["provenance"].get(key) is True for key in ("completeCorrespondingSourceReviewed",
            "allLinkedNonSystemLibrariesReviewed", "distributionLicenseReviewed")):
        raise ValueError("Installed package has no reviewed native codec source closure.")
    receipt = _read_json(bundle / "receipt.json")
    artifact_digest = _json_digest(receipt["artifact"])
    if (receipt["schemaVersion"] != 1 or receipt["artifact"] != artifact or receipt["artifactSha256"] != artifact_digest
            or bundle.name != artifact["id"] + "-" + artifact_digest):
        raise ValueError("Codec cache differs from the installed package's exact reviewed artifact.")
    binary = artifact["binary"]
    pins = [artifact["correspondingSource"], artifact["buildAndInstallMaterial"], artifact["licenseNotices"],
            *(row["source"] for row in artifact["linkedLibraries"]), binary]
    names = [pin["fileName"] for pin in pins]
    if binary["fileName"] != "ffmpeg.exe" or len(set(name.lower() for name in names)) != len(names):
        raise ValueError("Invalid reviewed codec payload names.")
    for pin in pins:
        name, size, checksum = pin["fileName"], pin["sizeBytes"], pin["sha256"]
        if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", name) or name.lower() == "receipt.json"
                or type(size) is not int or not 1 <= size <= 1024 ** 3 or not re.fullmatch(r"[a-f0-9]{64}", checksum)):
            raise ValueError("Invalid reviewed codec payload pin.")
        if _hash_file(bundle / name, 1024 ** 3, size=size, executable=pin is binary, cancelled=cancelled) != checksum:
            raise ValueError("Reviewed codec payload SHA-256 differs.")
    executable = scratch / "ffmpeg.exe"
    if admit is not None:
        admit(binary["sizeBytes"] + 8192, "local qualification codec copy")
    if _hash_file(bundle / "ffmpeg.exe", 1024 ** 3, size=binary["sizeBytes"], executable=True,
                  copy=executable, cancelled=cancelled) != binary["sha256"]:
        raise ValueError("Reviewed executable changed while copying into its private probe.")
    return {"runtimeId": artifact["id"], "binarySha256": binary["sha256"], "executable": executable}


def _roundtrip(executable, scratch, policy, cancelled):
    import torch
    from omni_core import media_canvas, media_streaming_codec, native_live_audio, native_task_media

    @contextmanager
    def leased_codec(_purpose):
        yield str(executable)

    carrier = SimpleNamespace(config=SimpleNamespace(audio_samples=4096), device=torch.device("cpu"),
                              resource_policy=policy, _video_runtime_executable=leased_codec)

    @media_canvas.media_storage_lifetime
    def run():
        video = torch.zeros((1, 3, 4, 32, 32), dtype=torch.float32)
        video[0, 0, :, :, :] = torch.tensor([-.8, -.2, .2, .8]).reshape(4, 1, 1)
        audio = (torch.arange(16000, dtype=torch.float32) * (440 * 6.283185307179586 / 16000)).sin().mul(.25).reshape(1, -1)
        with leased_codec("encode-video") as encoder:
            clip = media_streaming_codec.encode_mp4_file(video, audio=audio, directory=scratch, policy=policy,
                executable=encoder, fps=4, sample_rate=16000, cancelled=cancelled)
        payload = clip.inline_bytes(1024 * 1024)
        if not payload or payload[4:8] != b"ftyp":
            raise ValueError("Native encoder did not produce a bounded MP4 container.")
        source = SimpleNamespace(ensure_path=lambda: clip.path, verify_path=clip.verify)
        frame_bytes, frame_data = 32 * 32 * 3, bytearray()
        with closing(native_task_media._video_codec_chunks(carrier, source, "mov",
                ["-map", "0:v:0", "-an", "-sn", "-dn", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
                4096, cancelled)) as chunks:
            for chunk in chunks:
                if len(frame_data) + len(chunk) > 4 * frame_bytes:
                    raise ValueError("Decoded video exceeded the exact synthetic frame count.")
                frame_data.extend(chunk)
        if len(frame_data) != 4 * frame_bytes or frame_data[:frame_bytes] == frame_data[-frame_bytes:]:
            raise ValueError("Native H.264 decoder did not recover the synthetic video timeline.")
        coverage = {"modelSamples": 0, "decodedWindows": 0}
        distinct_audio = False
        with closing(native_live_audio._encoded_windows(carrier, payload, "audio/mp4", coverage, cancelled, active_pipe=True)) as windows:
            for values, _duration in windows:
                if not bool(torch.isfinite(values).all()) or coverage["modelSamples"] > 18_000:
                    raise ValueError("Win32 audio returned invalid PCM or exceeded the synthetic timeline.")
                distinct_audio |= bool(values.abs().max() > .01)
        if coverage["decodedWindows"] < 2 or coverage["modelSamples"] < 12_000 or not distinct_audio:
            raise ValueError("Win32 audio did not drain the complete synthetic AAC stream.")
        return {"h264Mp4Roundtrip": True, "win32EncodedAudioRoundtrip": True, "decodedVideoFrames": 4,
                "decodedAudioSamples": coverage["modelSamples"]}
    return run()


def main(arguments):
    if (sys.platform != "win32" or sysconfig.get_platform() != "win-arm64" or not getattr(sys, "frozen", False)
            or len(arguments) != 1):
        raise ValueError("This diagnostic requires the installed native Windows ARM64 worker and an exact codec cache bundle.")
    # A blocked Win32 codec call must not keep the signed package smoke alive.
    faulthandler.dump_traceback_later(45, exit=True)
    try:
        return _run_installed(Path(arguments[0]))
    finally:
        faulthandler.cancel_dump_traceback_later()


def _run_installed(bundle):
    from omni_core.offload import ResourcePolicy
    from omni_core.shared_resource_ledger import SharedResourceLedger

    worker = Path(sys.executable).resolve(strict=True)
    if worker.name != "omni-engine.exe" or worker.parent.name != "engine-runtime":
        raise ValueError("Codec qualification needs the worker inside the actual packaged resources.")
    deadline = monotonic() + 30
    cancelled = lambda: monotonic() >= deadline
    with TemporaryDirectory(prefix="omni-arm64-codec-qualification-") as directory:
        scratch = Path(directory).resolve(strict=True)
        policy = ResourcePolicy(scratch, include_accelerator_memory=False, shared_storage_pool_bytes=64 * 1024 ** 2,
                                shared_ledger=SharedResourceLedger(scratch / "quota.sqlite3"))
        with policy.reserve_ram(4 * 1024 * 1024, "local codec qualification input inspection"):
            codec = stage_reviewed_codec(worker.parent.parent / "licenses", bundle, scratch,
                                         admit=policy.require_disk, cancelled=cancelled)
            worker_hash = _hash_file(worker, 64 * 1024 ** 2, executable=True, cancelled=cancelled)
        executable = codec.pop("executable")
        measured = _roundtrip(executable, scratch, policy, cancelled)
    print(json.dumps({"format": "omni-windows-arm64-installed-codec-probe", "version": 1, "hostArchitecture": "arm64",
                      "workerExecutableSha256": worker_hash, **codec, **measured}), flush=True)
    return 0
