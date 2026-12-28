"""Serve FaceCheck on Vercel and preserve the original local video application."""
import os
import sys
from pathlib import Path

if os.getenv('VERCEL'):
    sys.path.insert(0, str(Path(__file__).resolve().parent / 'facecheck'))
    from lab import app
else:
    from local_app import app
    if __name__ == '__main__':
        app.run(debug=False)
