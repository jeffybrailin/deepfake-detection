"""Flask entrypoint for both root and standalone FaceCheck deployments."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lab import app
