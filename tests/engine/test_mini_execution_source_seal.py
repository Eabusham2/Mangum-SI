from pathlib import Path
import shutil

import pytest

from omni_core import mini_application_checkpoint


@pytest.mark.parametrize("helper", ["mini_lookahead_source.py", "mini_parameter_diagnostics.py", "mini_live_resume_boundary.py",
                                   "mini_projection_abi.py"])
def test_mini_execution_seal_changes_with_native_helper_source(tmp_path, monkeypatch, helper):
    # Work on independent files so the live runtime and any other process
    # continue to own their exact original source.
    source = Path(mini_application_checkpoint.__file__).parent
    for name in set(mini_application_checkpoint._EXECUTION_SOURCES) | {helper}:
        target = tmp_path / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    monkeypatch.setattr(mini_application_checkpoint, "__file__", str(tmp_path / "mini_application_checkpoint.py"))
    before = mini_application_checkpoint.mini_execution_runtime_sha256()
    with (tmp_path / helper).open("ab") as stream:
        stream.write(b"\n# disposable revision for exact-source test\n")
    assert mini_application_checkpoint.mini_execution_runtime_sha256() != before
