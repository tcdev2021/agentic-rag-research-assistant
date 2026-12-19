"""Run every local check in one command.

    python scripts/verify.py            # offline: no keys, no paid requests
    python scripts/verify.py --live     # also loads the model and calls the real services
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(label: str, command: list[str], env: dict[str, str]) -> bool:
    print(f"\n== {label}", flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=False).returncode == 0


def starts(env: dict[str, str]) -> bool:
    """Start Streamlit on a free port and request its health endpoint."""
    print("\n== Streamlit startup", flush=True)
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
         "--server.port", str(port), "--server.address", "127.0.0.1"],
        cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(60):
            try:
                url = f"http://127.0.0.1:{port}/_stcore/health"
                with urllib.request.urlopen(url, timeout=2) as response:
                    if response.status == 200:
                        print("healthy")
                        return True
            except OSError:
                time.sleep(1)
        print("did not become healthy within 60 seconds")
        return False
    finally:
        server.terminate()
        server.wait(timeout=20)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="use real services (spends quota)")
    args = parser.parse_args()
    env = dict(os.environ)
    offline = env | {"HF_HUB_OFFLINE": "1", "CITELUMA_KEYWORD_ONLY": "1"}
    offline.pop("CITELUMA_LIVE", None)
    python = sys.executable
    results = {
        "installed packages": run("Installed packages", [python, "-m", "pip", "check"], env)
        if _has_pip() else run("Installed packages", ["uv", "pip", "check", "-p", python], env),
        "lint": run("Ruff", [python, "-m", "ruff", "check", "."], env),
        "tests": run("Tests", [python, "-m", "pytest", "-q"], offline),
        "adversarial scenarios": run(
            "Adversarial verification scenarios (offline, no model)",
            [python, "-m", "evaluation.adversarial", "--json"], offline),
        "startup": starts(offline),
    }
    if args.live:
        results["live services"] = run(
            "Live checks", [python, "-m", "pytest", "-q", "-rs", "-s", "tests/live"],
            env | {"CITELUMA_LIVE": "1"})
    print("\n== Summary")
    for name, passed in results.items():
        print(f"{'PASS' if passed else 'FAIL'}  {name}")
    if not args.live:
        print("SKIP  live services (add --live; needs the model download and your keys)")
    sys.exit(0 if all(results.values()) else 1)


def _has_pip() -> bool:
    return subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True,
                          check=False).returncode == 0


if __name__ == "__main__":
    main()
