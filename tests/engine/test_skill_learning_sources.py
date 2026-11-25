"""Skill bundles are parsed learning sources, never installed/executed skills."""
import importlib
import io
from pathlib import Path
import stat
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

PACKAGE = "omni_skill_data_parser"
package = types.ModuleType(PACKAGE)
package.__path__ = [str((Path(__file__).resolve().parents[2] / "engine") / "omni_core")]
sys.modules.setdefault(PACKAGE, package)
datasets = importlib.import_module(PACKAGE + ".datasets")
MANIFEST = "---\nname: inert-skill\ndescription: Learn this workflow\nallowed-tools: shell\n---\nRead references/guide.md, then inspect scripts/check.sh.\n"


class SkillLearningSourceTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def archive(self, name, members):
        path = self.root / name
        with zipfile.ZipFile(path, "w") as output:
            for member, value in members:
                output.writestr(member, value)
        return path

    def read(self, path, admission=None):
        coverage, rows = datasets.DatasetCoverage(), []
        for row in datasets.iter_dataset_records(path, coverage=coverage, _resource_admission=admission):
            rows.append((row.name, row.text, row.kind, dict(row.provenance)))
        return rows, coverage

    def test_skill_zip_preserves_frontmatter_scripts_references_and_extensionless_text(self):
        marker = self.root / "must-not-exist"
        source = self.archive("workflow.skill", [("workflow/SKILL.md", MANIFEST),
            ("workflow/references/guide.md", "Complete supporting instructions"),
            ("workflow/scripts/check.sh", "#!/bin/sh\ntouch " + str(marker)),
            ("workflow/LICENSE", "Example license text"),
            ("workflow/assets/template.svg", '<svg><text>template content</text></svg>')])
        with patch("subprocess.run") as run:
            rows, coverage = self.read(source)
        self.assertEqual(datasets.dataset_format(source), "archive")
        self.assertEqual(len(rows), 5)
        self.assertIn("allowed-tools: shell", rows[0][1])
        self.assertIn("workflow.skill!workflow/scripts/check.sh", [row[0] for row in rows])
        self.assertIn("Example license text", [row[1] for row in rows])
        self.assertTrue(coverage.as_dict()["complete"])
        self.assertFalse(marker.exists())
        run.assert_not_called()

    def test_standard_zip_skill_folder_and_supported_media_retain_member_provenance(self):
        source = self.archive("workflow.zip", [("SKILL.md", MANIFEST), ("assets/sample.png", b"inert image payload")])
        rows, state = self.read(source)
        self.assertEqual(rows[0][0], "workflow.zip!SKILL.md")
        self.assertEqual(rows[1][2], "image")
        self.assertEqual(rows[1][3]["member"], "assets/sample.png")
        self.assertTrue(state.as_dict()["complete"])

    def test_nested_namespace_folders_include_skills_but_not_account_state(self):
        for namespace in (".claude", ".agents", ".codex"):
            skill = self.root / namespace / "skills" / "example"
            (skill / "scripts").mkdir(parents=True)
            (skill / "SKILL.md").write_text(MANIFEST)
            (skill / "scripts" / "check.ps1").write_text("Write-Output 'data only'")
            (self.root / namespace / "account.json").write_text('"private unrelated account state"')
        rows, state = self.read(self.root)
        self.assertEqual(len(rows), 6)
        self.assertFalse(any("private unrelated" in row[1] for row in rows))
        self.assertTrue(state.as_dict()["complete"])

    def test_skill_package_rejects_traversal_absolute_and_symlink_members(self):
        symlink = zipfile.ZipInfo("scripts/link.sh")
        symlink.create_system = 3
        symlink.external_attr = (stat.S_IFLNK | 0o777) << 16
        source = self.archive("unsafe.skill", [("SKILL.md", MANIFEST), ("../outside.txt", "unsafe"),
            ("/absolute.txt", "unsafe"), (symlink, "../../outside")])
        rows, state = self.read(source)
        self.assertEqual(len(rows), 1)
        self.assertEqual(state.rejected_files, 3)
        # Complete coverage means every member was classified, not that the
        # rejected members were learned or accepted.
        self.assertTrue(state.as_dict()["complete"])
        self.assertFalse((self.root / "outside.txt").exists())

    def test_unknown_binary_is_reported_and_bad_skill_container_is_not_faked_as_text(self):
        source = self.archive("binary.skill", [("SKILL.md", MANIFEST), ("assets/opaque.custom", b"\0\xffbinary")])
        rows, state = self.read(source)
        self.assertEqual(len(rows), 1)
        self.assertEqual(state.rejected_files, 1)
        bad = self.root / "bad.skill"
        bad.write_text(MANIFEST)
        rows, state = self.read(bad)
        self.assertEqual(rows, [])
        self.assertEqual(state.rejected_files, 1)

    def test_unknown_text_probe_respects_resource_pause(self):
        source = self.archive("budget.skill", [("LICENSE", "ordinary supporting text")])
        def refuse(stage, _ram, _disk):
            if stage == "skill supporting text probe":
                raise datasets.DatasetResourcePause("inert resource refusal")
        with self.assertRaises(datasets.DatasetResourcePause):
            self.read(source, refuse)


if __name__ == "__main__":
    unittest.main()
