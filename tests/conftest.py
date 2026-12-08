"""Shared source-data fixture used by protocol and regression tests."""

from pathlib import Path

import pytest

from bank_marketing.data import load_dataset


@pytest.fixture(scope="session")
def project():
    return Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def dataset(project):
    return load_dataset(project / "data/bank-additional-full.csv")
