import ast
import json
import subprocess
import sys

from bank_marketing.cli import main, verify_assets
from bank_marketing.validation import validate_run


def test_reference_evidence_has_complete_numerical_and_semantic_checks(project):
    assert verify_assets(project) == 18
    result = validate_run(project, check_model=False, save=False)
    assert result["passed"] and result["count"] == 117


def test_verify_cli_keeps_reference_results_unchanged(project, capsys):
    before = {f.name: f.stat().st_mtime_ns for f in (project / "results").iterdir()}
    assert main(["verify"]) == 0
    assert '"passed": true' in capsys.readouterr().out
    after = {f.name: f.stat().st_mtime_ns for f in (project / "results").iterdir()}
    assert before == after


def test_module_entrypoint_help():
    result = subprocess.run(
        [sys.executable, "-m", "bank_marketing", "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "verify" in result.stdout and "--project-dir" in result.stdout


def test_notebook_is_complete_and_contains_valid_python(project):
    nb = json.loads((project / "notebooks/bank_marketing.ipynb").read_text())
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(cells) >= 10
    for cell in cells:
        ast.parse("".join(cell["source"]))
        assert all(o.get("output_type") != "error" for o in cell.get("outputs", []))
    source = "\n".join("".join(c["source"]) for c in cells)
    assert "REPRODUCE_EXPERIMENT = False" in source
    assert "Experiment(" in source and "validate_run(" in source
    assert "/Users/" not in source
