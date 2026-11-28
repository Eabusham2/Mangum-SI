"""Stage pinned Khronos build inputs for the Windows Mini Vulkan sidecar."""
import argparse
import hashlib
import io
from pathlib import Path, PurePosixPath
import stat
from urllib.request import Request, urlopen
from zipfile import ZipFile

HEADERS = ("https://codeload.github.com/KhronosGroup/Vulkan-Headers/zip/refs/tags/v1.4.330", 2835085,
           "ae119c38d1e55e434f68cbfbf752c84dfb7d83d9557e8b6941e7ad76f26058c2")
GLSLANG = ("https://github.com/KhronosGroup/glslang/releases/download/16.6.0/glslang-16.6.0-windows-x86_64-release.zip", 13734779,
           "82bf434e69b9bb4829de7e2b4bc2c5e7a7861e53d66cf75e5cc70f5f694a8d9b")


def fetch(item):
    url, size, digest = item
    with urlopen(Request(url, headers={"User-Agent": "Omni Vulkan packaging"}), timeout=45) as response:
        body = response.read(size + 1)
    if len(body) != size or hashlib.sha256(body).hexdigest() != digest:
        raise ValueError("Pinned Khronos build input does not match its reviewed bytes")
    return body


def extract_selected(body, output, select, maximum):
    expanded = 0
    with ZipFile(io.BytesIO(body)) as archive:
        for entry in archive.infolist():
            source = PurePosixPath(entry.filename)
            pieces = select(source.parts)
            if not pieces or entry.is_dir():
                continue
            if (source.is_absolute() or ".." in source.parts or "\\" in entry.filename or ":" in entry.filename
                    or stat.S_ISLNK(entry.external_attr >> 16)):
                raise ValueError("Khronos input contains a non-regular build path")
            expanded += entry.file_size
            if expanded > maximum:
                raise ValueError("Khronos build inputs exceed the bounded extraction size")
            target = output.joinpath(*pieces)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("xb") as stream:
                stream.write(archive.read(entry))


def stage(output):
    output = output.absolute()
    if not output.parent.is_dir():
        raise ValueError("Use a fresh Vulkan SDK folder in an existing staging parent")
    headers, glslang = fetch(HEADERS), fetch(GLSLANG)
    output.mkdir()
    extract_selected(headers, output,
        lambda parts: ("Include", *parts[2:]) if parts[:2] == ("Vulkan-Headers-1.4.330", "include") else (), 32 << 20)
    extract_selected(glslang, output, lambda parts: parts if parts == ("bin", "glslang.exe") else (), 48 << 20)
    compiler = output / "bin/glslang.exe"
    if not (output / "Include/vulkan/vulkan.h").is_file() or not compiler.is_file():
        raise ValueError("The pinned Khronos SDK inputs are incomplete")
    return output, compiler


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, required=True)
    sdk, tool = stage(parser.parse_args().output_directory)
    print(f"OMNI_VULKAN_SDK={sdk}\nOMNI_GLSLANG={tool}")
