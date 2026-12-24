"""Keep a Weaviate running, for a Windows laptop: start this in WSL, and Windows reaches it at localhost:8079.

    wsl -d Ubuntu -e bash -lc "cd /mnt/c/<path to this folder> && uv run --no-project --python 3.12 \
        --with weaviate-client==4.25.1 python scripts/run_weaviate.py"

Then, on Windows, set NEWS_SEARCH_WEAVIATE=local before you use the project (notebook 2 does it by itself).
The first start downloads Weaviate, about 30 s. Stop it with Ctrl+C; the data stays in ~/news_weaviate.
"""
import logging
import time
from pathlib import Path

import weaviate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

client = weaviate.connect_to_embedded(
    port=8079,
    grpc_port=50050,
    persistence_data_path=str(Path.home() / "news_weaviate"),
    environment_variables={
        "LOG_LEVEL": "error",
        "CLUSTER_ADVERTISE_ADDR": "127.0.0.1",
        "GOMAXPROCS": "3",          # leave some processor cores for everything else
    },
)
logging.info(f"Weaviate {client.get_meta()['version']} is running at localhost:8079")
try:
    while True:
        time.sleep(60)
finally:
    client.close()
