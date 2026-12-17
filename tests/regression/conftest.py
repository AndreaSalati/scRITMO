"""The published fits were made with the phase prior as it was before its correction."""

import pytest

from scritmo.ml import Scritmo


@pytest.fixture(autouse=True)
def published_phase_prior(monkeypatch):
    monkeypatch.setattr(Scritmo, "legacy_phase_prior", True)
