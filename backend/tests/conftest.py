import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def kb(tmp_path):
    hr = tmp_path / "hr"
    hr.mkdir()
    (hr / "leave.md").write_text("Vacation policy: employees get 30 vacation days per year.", encoding="utf-8")
    (tmp_path / "it.txt").write_text("Laptop policy: change your password every 90 days.", encoding="utf-8")
    (tmp_path / "ignored.csv").write_text("salary,1", encoding="utf-8")
    return tmp_path
