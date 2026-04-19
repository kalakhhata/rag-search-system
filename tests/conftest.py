"""
Pytest configuration — ensure project root is on sys.path so that
`from shared.xxx import ...` and `from ingestion.xxx import ...` work
without installing anything.
"""

import os
import sys

# Add the repo root (one level above tests/) to the import path
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
