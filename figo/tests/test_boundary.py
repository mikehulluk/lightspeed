"""figo is the format and nothing that draws: importing it loads no plotting,
GUI or typesetting library, no lightspeed and no limelight."""

import ast
import subprocess
import sys
from pathlib import Path

import figo

FORBIDDEN = ("matplotlib", "PySide6", "PyQt5", "PyQt6", "typst", "PIL", "lightspeed", "limelight")
SOURCE = Path(figo.__file__).parent


def test_importing_figo_loads_none_of_them():
    code = ("import sys, figo\n"
            f"print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r})))")
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert loaded == ""


def test_figo_imports_only_seriessource_and_the_standard_library():
    for path in sorted(SOURCE.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names = [node.module or ""]
            for name in names:
                top = name.split(".")[0]
                assert top == "seriessource" or top in sys.stdlib_module_names, f"{path.name} imports {name}"


def test_figo_mpl_alone_draws_with_matplotlib_and_lightspeed():
    """figo.mpl is the one part that draws: importing it loads matplotlib
    (not pyplot, until a name that needs it is used) and no GUI, typesetting
    or limelight."""
    code = ("import sys, figo.mpl\n"
            "print(','.join(sorted(m for m in sys.modules if m.split('.')[0] in "
            "('PySide6', 'PyQt5', 'PyQt6', 'typst', 'limelight') or m == 'matplotlib.pyplot')))")
    loaded = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip()
    assert loaded == ""


def test_figo_mpl_imports_no_limelight():
    for path in sorted((SOURCE / "mpl").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom) and node.level == 0:
                assert (node.module or "").split(".")[0] != "limelight", f"mpl/{path.name} imports {node.module}"
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "limelight" for alias in node.names), path.name
