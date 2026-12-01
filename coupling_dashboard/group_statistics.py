"""Compatibility entry point; canonical implementation lives in src/coupling_dashboard."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from coupling_dashboard.group_statistics import *  # noqa: F401,F403

if __name__ == '__main__':
    main()
