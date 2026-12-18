"""Today's code must give the stored results of every seeded case (see cases.py)."""

import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cases import CASES, run_case  # noqa: E402

REF = os.path.join(HERE, "reference")
# Room for a different order of float32 operations, nothing more. Integers (the
# simulated counts) and labels must be identical.
RTOL, ATOL = 1e-5, 1e-5


def differences(new, ref):
    """One line per array that does not match."""
    out = [f"missing: {k}" for k in sorted(set(ref) - set(new))]
    out += [f"not in the reference: {k}" for k in sorted(set(new) - set(ref))]
    for k in sorted(set(ref) & set(new)):
        a, b = new[k], ref[k]
        if a.shape != b.shape:
            out.append(f"{k}: shape {a.shape}, reference {b.shape}")
        elif b.dtype.kind == "f":
            exact = k == "rng_after" or np.array_equal(b, np.round(b))
            tol = dict(rtol=0, atol=0) if exact else dict(rtol=RTOL, atol=ATOL)
            if not np.allclose(a, b, equal_nan=True, **tol):
                out.append(f"{k}: max difference {np.nanmax(np.abs(a - b)):.3g}")
        elif not np.array_equal(a, b):
            out.append(f"{k}: {np.sum(a != b)} of {a.size} values differ")
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_case_matches_reference(name):
    ref = dict(np.load(os.path.join(REF, name + ".npz")))
    diff = differences(run_case(name), ref)
    assert not diff, "\n".join([name] + diff)


def test_every_reference_has_a_case():
    assert {f[:-4] for f in os.listdir(REF) if f.endswith(".npz")} == set(CASES)
