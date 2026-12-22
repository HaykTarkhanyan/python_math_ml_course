"""Keeps the app running with the real default model for a few minutes, to take the screenshot fig/v16_page.png by hand.

The calls go into the shared ledger and count against the $0.15 cap. Run from the repo root:
    ./ma/.venv/Scripts/python.exe llms/08_shipping/py_src/v16_serve.py 180      # seconds; http://127.0.0.1:8016
"""
import sys
import time

from v16_measure import LUNA, log, paid_server, setup_logging, to_ledger

setup_logging()
with paid_server(LUNA) as server:
    log.info("the page is ready")
    try:
        time.sleep(int(sys.argv[1]))
    finally:
        to_ledger(server, "page")
