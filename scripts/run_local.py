"""Launch the full research application on the loopback interface only."""

import os
from pathlib import Path
import sys


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    os.environ["SURVEYGUARD_MODE"] = "local"
    os.execv(sys.executable, [
        sys.executable, "-m", "streamlit", "run", "app.py", "--server.address=127.0.0.1",
        "--server.maxUploadSize=50", "--server.maxMessageSize=100", "--server.fileWatcherType=auto",
    ])
