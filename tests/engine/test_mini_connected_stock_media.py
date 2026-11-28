from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext

import pytest


def test_stock_media_passes_the_verified_open_source_to_the_seekable_decoder(tmp_path):
    assert find_spec("omni_core.mini_connected_stock_media") is not None, "no Connected stock-media source custody"
    from omni_core.mini_connected_stock_media import _verified_stock_source, stock_media_profile

    assert stock_media_profile("audio", "source.mp3", "Original.MP3") == "stock-audio-v1"
    assert stock_media_profile("video", "source.mov", "Original.MOV") == "stock-video-v1"
    assert stock_media_profile("audio", "source.wav", "Original.WAV") == "pcm-wav-v1"
    with pytest.raises(ValueError): stock_media_profile("video", "source.mp4", "Original.GIF")
    payload = b"the exact already-open source"
    path = (Path(tmp_path) / "source.mp4").resolve()
    path.write_bytes(payload)
    brain = SimpleNamespace(resource_policy=SimpleNamespace(reserve_ram=lambda *args: nullcontext()))
    with _verified_stock_source(brain, str(path), "video", sha256(payload).hexdigest(), lambda: None) as source:
        args, options = source.ffmpeg_input()
        assert args[-2:] == ["-i", "fd:"] and str(path) not in args and "fd,pipe" in args
        assert options["stdin"].read() == payload
        assert source.size == len(payload)
        assert source.ffmpeg_input()[1]["stdin"].read() == payload
