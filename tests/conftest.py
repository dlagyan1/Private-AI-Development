import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest


@pytest.fixture()
def tmp_storage(tmp_path):
    return str(tmp_path / "storage")
