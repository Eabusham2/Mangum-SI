"""Ship source DATA needed by existing runtime seals, without importing Omni."""
import importlib.util
from pathlib import Path

from PyInstaller.config import CONF


_scripts = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("omni_engine_source_build_contract", _scripts / "engine-source-contract.py")
_contract = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_contract)
datas = _contract.collect_source_data(_scripts.parent / "engine", Path(CONF["workpath"]) / _contract.MANIFEST_NAME)
