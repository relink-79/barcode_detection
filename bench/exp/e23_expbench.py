#!/usr/bin/env python3
"""Run the pinned E21 benchmark with the E23 sidecar implementation."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'exp'))
import e21_aux
from e23_aux import E23Aux

e21_aux.E21Aux = E23Aux
runpy.run_path(str(ROOT / 'exp/e21_expbench.py'), run_name='__main__')
