import re
from pathlib import Path


def test_package_import():
    import lpbf_map
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    version = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
    assert lpbf_map.__version__ == version
