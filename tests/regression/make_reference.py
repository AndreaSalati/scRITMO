"""
Store the output of every case in ``cases.py`` as the reference.

    python tests/regression/make_reference.py --out some/folder     # inspect
    python tests/regression/make_reference.py --cases NAME [NAME ..] # rewrite these

The reference was made on commit 545185b, before the refactor. Rewrite a case only when
a change of results is intended, and say so in the commit message.
"""

import argparse
import json
import os
import platform
import subprocess
import sys

import numpy as np
import scipy
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cases import CASES, run_case  # noqa: E402
from scritmo.ml import Scritmo  # noqa: E402

Scritmo.legacy_phase_prior = True  # as in the published fits

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=os.path.join(HERE, "reference"))
    ap.add_argument("--cases", nargs="+", default=list(CASES))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name in a.cases:
        np.savez_compressed(os.path.join(a.out, name + ".npz"), **run_case(name))
        print("wrote", name)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                            capture_output=True, text=True).stdout.strip()
    with open(os.path.join(a.out, "made_with.json"), "w") as f:
        json.dump(dict(commit=commit, python=platform.python_version(),
                       torch=torch.__version__, numpy=np.__version__,
                       scipy=scipy.__version__), f, indent=1)
