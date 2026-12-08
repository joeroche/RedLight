#!/usr/bin/env python3
"""Build Cinema only from guarded, source-associated policy artifacts.

The historical prototype is preserved under .viz/cinema-opener/overnight/
archived-video-builder. Its synthetic metadata is not a current policy contract.
This entrypoint forwards to the verified plan/stage/render implementation.
"""
from pathlib import Path
import os
import sys

if __name__ == '__main__':
    script=Path(__file__).resolve().with_name('stage_legal_cinema.py')
    os.execv(sys.executable,[sys.executable,str(script),*sys.argv[1:]])
