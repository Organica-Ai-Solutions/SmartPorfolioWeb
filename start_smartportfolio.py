"""
SmartPortfolio supervisor script.
Runs uvicorn with memory-safe settings and auto-restarts on crash or OOM.
Run this instead of uvicorn directly:
    python start_smartportfolio.py
"""
import subprocess
import sys
import time
import os
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [SUPERVISOR] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BACKEND_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backend")
RESTART_DELAY = 5       # seconds between restarts
MAX_RESTARTS = 20       # give up after this many crashes in a row
RESTART_WINDOW = 300    # reset counter if process lives longer than this (seconds)

UVICORN_CMD = [
    sys.executable, "-m", "uvicorn",
    "app.main:app",
    "--host", "0.0.0.0",
    "--port", "8002",
    "--workers", "1",                  # single worker = no multi-process VM explosion
    "--limit-max-requests", "500",     # recycle worker after 500 requests (prevents long-term leak)
    "--timeout-keep-alive", "30",
    "--log-level", "warning",
]

def run():
    restarts = 0
    while True:
        log.info(f"Starting SmartPortfolio (restart #{restarts})...")
        t_start = time.time()

        proc = subprocess.run(UVICORN_CMD, cwd=BACKEND_DIR)

        uptime = time.time() - t_start
        if uptime > RESTART_WINDOW:
            # Lived long enough — reset crash counter
            restarts = 0

        restarts += 1
        exit_code = proc.returncode

        if restarts >= MAX_RESTARTS:
            log.error(f"Too many restarts ({restarts}). Giving up.")
            sys.exit(1)

        log.warning(f"Process exited (code={exit_code}, uptime={uptime:.0f}s). "
                    f"Restart {restarts}/{MAX_RESTARTS} in {RESTART_DELAY}s...")
        time.sleep(RESTART_DELAY)

if __name__ == "__main__":
    run()
