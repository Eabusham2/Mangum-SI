"""Exact disposable native role image for independent Mini Nap dream trials."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import tempfile

from .mini_connected_application import (MiniConnectedCheckpoint, _STAGE, _regional_file,
    _save_regional_overlays, _verify_regional_overlays)
from .mini_connected_decoder import load_mini_connected_decoder
from .mini_connected_link_checkpoint import load_mini_connected_links, save_mini_connected_links
from .mini_connected_nap_candidate import _directory, _files_in


class _NapDreamTrialSource:
    def __init__(self, lifetime, architecture, parameter_sha256):
        self.lifetime, self.architecture, self.parameter_sha256 = lifetime, architecture, parameter_sha256
        self.parent, self.parent_identity = lifetime.work_directory, lifetime.work_identity
        self._require_parent_directory()
        self.root = Path(tempfile.mkdtemp(prefix="dream-seed-", dir=self.parent))
        actual = self.root.lstat()
        self.device, self.inode = actual.st_dev, actual.st_ino
        self.root_bank = "link-bank.safetensors"
        self.regions = self.bank = self.files = self.stamps = None
        self.active, self.closed = False, False

    def _require_parent_directory(self):
        if (self.parent is None or self.parent_identity is None
                or _directory(self.parent, self.parent_identity[0]).st_ino != self.parent_identity[1]):
            raise ValueError("Connected Mini dream needs the original private learner directory")

    def _directory(self):
        self._require_parent_directory()
        if (self.closed or self.device != self.parent_identity[0] or self.root.parent != self.parent
                or _directory(self.root, self.device).st_ino != self.inode):
            raise RuntimeError("Connected Mini cannot borrow or retire a replaced private dream source")

    def _require_base(self):
        self._directory()
        if (self.lifetime.require_parent()["sha256"] != self.architecture["sha256"]
                or self.lifetime.cortex.learned_checksum() != self.parameter_sha256):
            raise ValueError("Connected Mini dream source is not the unchanged transferred graph")

    def prepare(self):
        self._require_base()
        lifetime = self.lifetime
        payer, stopped = lifetime.brain.resource_policy, lifetime.stopped
        bank = save_mini_connected_links(lifetime.checkpoint.links, self.root / self.root_bank)
        regions = _save_regional_overlays(self.root, self.architecture, lifetime.checkpoint.links,
            lifetime.checkpoint.decoder, payer, stopped)
        files = {Path(self.root_bank), *(Path(row[kind]["path"]) for row in regions for kind in ("core", "activity"))}
        if (_regional_file(self.root, self.root_bank, payer, stopped) != {"path": self.root_bank,
                "bytes": bank["bytes"], "sha256": bank["sha256"]}
                or bank["descriptorSha256"] != self.architecture["sha256"]
                or not _verify_regional_overlays(self.root, self.architecture, regions, payer, stopped)):
            raise ValueError("Connected Mini dream source did not preserve the exact selected native role files")
        self.stamps = _files_in(self.root, self.device, files)
        self.regions, self.bank, self.files = regions, bank, files
        self._require_base()

    @contextmanager
    def open(self, trial, architecture, weights, working, scratch):
        self._require_base()
        lifetime = self.lifetime
        payer, stopped = lifetime.brain.resource_policy, lifetime.stopped
        if (self.active or self.stamps is None or _files_in(self.root, self.device, self.files) != self.stamps
                or trial is lifetime or trial.brain is not lifetime.brain or trial.mount is not lifetime.mount
                or trial.root_sha256 != lifetime.root_sha256 or architecture != self.architecture
                or trial.require_parent()["sha256"] != architecture["sha256"]
                or weights.shared_resource_policy is not payer or working.resource_policy is not payer):
            raise ValueError("Connected Mini dream trial lost its actual same-owner source, plan or file witness")
        self.active = True
        decoder = None
        try:
            original = lifetime.mount.request.storage / "engine" / _STAGE
            overlays = _verify_regional_overlays(self.root, architecture, self.regions, payer, stopped)
            links = load_mini_connected_links(original, architecture, weights, self.root / self.root_bank,
                expected_sha256=self.bank["sha256"], cancelled=stopped)
            selected = lifetime.checkpoint.selected_root  # Original authority, not a new Root publication.
            decoder = load_mini_connected_decoder(original, architecture, links, working, scratch,
                cancelled=stopped, _overlays=overlays, _expert_growth=selected.get("expertGrowth"),
                _depth_growth=selected.get("depthGrowth"), _router_growth=selected.get("routerGrowth"))
            self._require_base()
            if _files_in(self.root, self.device, self.files) != self.stamps:
                raise ValueError("Connected Mini dream source changed during its private reopen")
            yield MiniConnectedCheckpoint(selected, decoder, links)
        finally:
            if decoder is not None:
                decoder.close()
            self.active = False

    def close(self):
        if self.closed:
            return
        self._directory()
        if self.active:
            raise RuntimeError("Connected Mini cannot retire a dream source with an unretired native trial")
        if self.files is None:
            # A partially written or ambiguous snapshot is not safe to
            # recursively discard. Keep its exact private owner for recovery.
            self.root.rmdir()
        else:
            if _files_in(self.root, self.device, self.files) != self.stamps:
                raise ValueError("Connected Mini cannot retire changed private dream source files")
            directories = {parent for file in self.files for parent in file.parents if parent != Path(".")}
            for file in sorted(self.files):
                path = self.root / file
                actual = path.lstat()
                if (actual.st_dev, actual.st_ino, actual.st_size, actual.st_mtime_ns, actual.st_ctime_ns) != self.stamps[file]:
                    raise ValueError("Connected Mini private dream file changed before retirement")
                path.unlink()
            for directory in sorted(directories, key=lambda item: -len(item.parts)):
                (self.root / directory).rmdir()
            self.root.rmdir()
        self.closed = True
