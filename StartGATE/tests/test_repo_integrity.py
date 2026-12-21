"""Repository-wide integrity, import resolution, zero-leakage, and public asset checks."""
from __future__ import annotations

import ast
import importlib.util
import re
import subprocess
import unittest
from pathlib import Path

from src.common import REPO_ROOT, project_python_files


class TestRepoIntegrity(unittest.TestCase):
    def test_no_hgmd_restricted_files_committed(self):
        forbidden = [
            REPO_ROOT / "dataset" / "modeling_4383",
            REPO_ROOT / "inputs" / "train.tsv",
            REPO_ROOT / "inputs" / "independent_test.tsv",
            REPO_ROOT / "inputs" / "graph" / "windows" / "windows_93.jsonl.gz",
            REPO_ROOT / "dataset" / "train.tsv",
            REPO_ROOT / "dataset" / "independent_test.tsv",
        ]
        if (REPO_ROOT / ".git").exists():
            paths = [path.relative_to(REPO_ROOT).as_posix() for path in forbidden]
            listed = subprocess.check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "--", *paths],
                cwd=REPO_ROOT,
            )
            self.assertFalse(listed, "Restricted cohort files are eligible for publication")
        else:
            for path in forbidden:
                self.assertFalse(path.exists(), f"Restricted data in source archive: {path.name}")

    def test_no_personal_paths_or_stale_strings(self):
        personal = re.compile(
            r"(?i)(?:[a-z]:[\\/](?:users|documents and settings)[\\/]|"
            r"/(?:home|Users)/)[\w.-]+"
        )
        public_files = list(project_python_files())
        public_files.extend(REPO_ROOT.glob("*.md"))
        public_files.extend(REPO_ROOT.glob("*.sh"))
        public_files.extend(REPO_ROOT.glob("*.yml"))
        public_files.extend(REPO_ROOT.glob("*.txt"))
        public_files.extend(REPO_ROOT.glob("*.json"))
        for path in public_files:
            self.assertIsNone(personal.search(path.read_text(encoding="utf-8")), path.name)

    def test_internal_imports_resolve_to_existing_files(self):
        for pyfile in project_python_files():
            if "__pycache__" in pyfile.parts:
                continue
            tree = ast.parse(pyfile.read_text(encoding="utf-8"), filename=str(pyfile))
            for node in ast.walk(tree):
                mod = None
                names = []
                if isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                    mod = node.module
                    names = [a.name for a in node.names if a.name != "*"]
                elif isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.split(".")[0] in ("src", "models", "features"):
                            mod = a.name
                if mod and mod.split(".")[0] in ("src", "models", "features"):
                    parts = mod.split(".")
                    mod_py = REPO_ROOT.joinpath(*parts).with_suffix(".py")
                    mod_pkg = REPO_ROOT.joinpath(*parts) / "__init__.py"
                    self.assertTrue(
                        mod_py.is_file() or mod_pkg.is_file(),
                        f"Unresolved internal import {mod!r} in {pyfile.relative_to(REPO_ROOT)}",
                    )
                    if mod_py.is_file() and names:
                        target_tree = ast.parse(mod_py.read_text(encoding="utf-8"), filename=str(mod_py))
                        defined = set()
                        for n in target_tree.body:
                            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                                defined.add(n.name)
                            elif isinstance(n, ast.Assign):
                                for tgt in n.targets:
                                    if isinstance(tgt, ast.Name):
                                        defined.add(tgt.id)
                            elif isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name):
                                defined.add(n.target.id)
                            elif isinstance(n, ast.ImportFrom):
                                defined.update(a.asname or a.name for a in n.names)
                            elif isinstance(n, ast.Import):
                                defined.update(a.asname or a.name.split(".")[0] for a in n.names)
                        # Some modules use tuple unpacking at top-level or inside imports; verify if not imported module alias
                        for sym in names:
                            if sym in defined:
                                continue
                            # Check submodule (e.g., from models import StartGATE_training)
                            sub_py = REPO_ROOT.joinpath(*parts, f"{sym}.py")
                            self.assertTrue(
                                sub_py.is_file(),
                                f"Symbol {sym!r} not found in {mod!r} (imported in {pyfile.relative_to(REPO_ROOT)})",
                            )

    def test_subprocess_script_paths_exist(self):
        pat = re.compile(r'str\(\s*(?:PKG|HERE|PACKAGE)\s*/\s*"((?:src|features|models)/[^"]+\.py)"\s*\)')
        for pyfile in project_python_files():
            if "__pycache__" in pyfile.parts:
                continue
            txt = pyfile.read_text(encoding="utf-8")
            for rel in pat.findall(txt):
                target = REPO_ROOT / rel
                self.assertTrue(target.is_file(), f"Missing subprocess script {rel} referenced in {pyfile.name}")

    def test_public_assets_present_and_nonempty(self):
        expected = [
            "README.md",
            "LICENSE",
            "StartGATE.yml",
            "requirements.txt",
            "protocol.json",
            "run_StartGATE_pipeline.sh",
            "figs/StartGATE_framework.png",
            "dataset/README.md",
            "dataset/sample_variants.tsv",
            "dataset/sample_annotations_93.csv",
            "dataset/clinvar159/cohort.tsv",
            "dataset/clinvar159/annotations_93.csv",
            "dataset/clinvar159/annotation_manifest.json",
            "checkpoints/README.md",
            "results/README.md",
            "results/paired_metrics_877_strict_genedisjoint.csv",
            "results/paired_metrics_clinvar159.csv",
            "results/table6_input_ablation_877.csv",
            "results/table7_correction_ablation_877.csv",
            "results/shap_summary_modalities.csv",
            "results/shap_summary_annotations13.csv",
            "results/rule_validation_877.csv",
            "results/rule_validation_clinvar159.csv",
        ]
        for rel in expected:
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing or empty asset: {rel}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
