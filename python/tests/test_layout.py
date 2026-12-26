"""Guards against the package layout breaking in ways imports don't catch.

A folder without ``__init__.py`` still imports in an editable install
(Python treats it as a namespace package) but is left out of a real
install, and a file saved as ``_init_.py`` silently does nothing.
"""

from pathlib import Path

import sdcar

PACKAGE_DIR = Path(sdcar.__file__).parent


def _package_dirs():
    for path in [PACKAGE_DIR, *PACKAGE_DIR.rglob("*")]:
        # A folder holding only __pycache__ is left behind by git when you
        # switch to a branch without that package; it is not a package.
        if path.is_dir() and path.name != "__pycache__" and any(path.glob("*.py")):
            yield path


def test_every_package_folder_has_an_init_file():
    missing = [
        str(d.relative_to(PACKAGE_DIR.parent))
        for d in _package_dirs()
        if not (d / "__init__.py").is_file()
    ]
    assert missing == [], f"add __init__.py to: {missing}"


def test_no_misspelled_init_files():
    wrong = [
        str(p.relative_to(PACKAGE_DIR.parent))
        for p in PACKAGE_DIR.rglob("*.py")
        if p.name != "__init__.py" and p.stem.strip("_") == "init"
    ]
    assert wrong == [], f"rename to __init__.py (two underscores each side): {wrong}"
