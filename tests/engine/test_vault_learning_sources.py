"""Constructor-free vault parser components; no brain, training, or scripts."""
import importlib
import io
from pathlib import Path
import sys
import tarfile
import tempfile
import types
import unittest
import zipfile

PACKAGE = "omni_vault_data_parser"
package = types.ModuleType(PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[2] / "engine" / "omni_core")]
sys.modules.setdefault(PACKAGE, package)
datasets = importlib.import_module(PACKAGE + ".datasets")


class VaultLearningSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def read(self, path):
        coverage = datasets.DatasetCoverage()
        rows = [(row.name, row.text, row.kind)
                for row in datasets.iter_dataset_records(path, coverage=coverage)]
        return rows, coverage

    def test_canvas_and_base_are_native_text_sources_without_an_explicit_parser_override(self):
        contents = {
            "Ideas.CANVAS": '{"nodes":[{"id":"idea","type":"text","text":"A connected idea"}],"edges":[]}',
            "Tasks.BASE": 'filters: {and: ["file.ext == md"]}',
        }
        for name, content in contents.items():
            with self.subTest(name=name):
                source = self.root / name
                source.write_text(content, encoding="utf-8")
                self.assertEqual(datasets.dataset_format(source), "text")
                rows, coverage = self.read(source)
                self.assertEqual([row[1] for row in rows], [content])
                self.assertEqual([row[2] for row in rows], ["text"])
                self.assertEqual(coverage.rejected_files, 0)
                self.assertTrue(coverage.as_dict()["complete"])
                self.assertEqual(source.read_text(encoding="utf-8"), content)

    def test_zip_and_tar_vault_notes_keep_canvas_base_but_exclude_settings_plugins_and_trash(self):
        notes = {
            "Vault/Home.md": "Home note links to [[Maps/Ideas]].",
            "Vault/Maps/Ideas.canvas": '{"nodes":[{"id":"idea","type":"text","text":"A connected idea"}],"edges":[]}',
            "Vault/Queries/Tasks.base": 'filters: {and: ["file.ext == md"]}',
        }
        metadata = {
            "Vault/.obsidian/workspace.json": '{"secret":"not learning material"}',
            "Vault/.obsidian/plugins/main.js": "throw new Error('not learning material');",
            "Vault/.trash/removed.md": "Trashed note is not learning material.",
            "Vault\\.obsidian\\plugins\\private.md": "Backslash metadata is not learning material.",
        }
        for suffix in ("zip", "tar"):
            with self.subTest(container=suffix):
                source = self.root / ("vault." + suffix)
                members = {**notes, **metadata}
                if suffix == "zip":
                    with zipfile.ZipFile(source, "w") as archive:
                        for name, content in members.items():
                            archive.writestr(name, content)
                else:
                    with tarfile.open(source, "w") as archive:
                        for name, content in members.items():
                            payload = content.encode("utf-8")
                            info = tarfile.TarInfo(name)
                            info.size = len(payload)
                            archive.addfile(info, io.BytesIO(payload))
                before = source.read_bytes()
                rows, coverage = self.read(source)
                self.assertEqual({row[0] for row in rows},
                                 {source.name + "!" + name for name in notes})
                self.assertEqual({row[1] for row in rows}, set(notes.values()))
                self.assertTrue(all(row[2] == "text" for row in rows))
                # Coverage includes the outer archive plus admitted members.
                self.assertEqual(coverage.discovered_files, len(notes) + 1)
                self.assertEqual(coverage.rejected_files, 0)
                self.assertTrue(coverage.as_dict()["complete"])
                self.assertEqual(source.read_bytes(), before)
                self.assertFalse((self.root / "Vault").exists(), "members must not be extracted to their archive paths")


if __name__ == "__main__":
    unittest.main()
