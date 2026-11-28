#!/usr/bin/env python3
"""Run VAST-Sim with the bundled third-party Alpasim integration."""
from pathlib import Path
import runpy
import sys

if __name__ == '__main__':
    root = Path(__file__).resolve().parent
    tools = root / 'integrations/alpasim/tools'
    sys.path.insert(0, str(tools))
    sys.argv = [str(tools / 'vast.py'), '--bundle', str(root), *sys.argv[1:]]
    runpy.run_path(str(tools / 'vast.py'), run_name='__main__')
