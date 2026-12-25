"""What the image would download, WITHOUT building it: the base image's size from Docker Hub plus the Linux wheels in uv.lock.

An estimate of the compressed download, not of the size `docker image ls` prints. The real numbers wait for a build.

Run from the repo root (~5 s, no Docker, two small web requests):
    ./ma/.venv/Scripts/python.exe llms/08_shipping/py_src/v15_image_estimate.py
"""
import json
import logging
import re
import subprocess
import sys
import tomllib
from datetime import date
from pathlib import Path

import requests

CH = Path(__file__).resolve().parents[1]
BASE = "3.14-slim-trixie"
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", handlers=[
    logging.StreamHandler(sys.stdout), logging.FileHandler(CH / "logs" / "v15_image_estimate.log", encoding="utf-8")])
log = logging.getLogger("v15_image_estimate")


def hub_size(tag):
    page = requests.get(f"https://hub.docker.com/v2/repositories/library/python/tags/{tag}", timeout=20).json()
    image = next(i for i in page["images"] if i["architecture"] == "amd64" and i["os"] == "linux")
    return {"tag": tag, "mb": round(image["size"] / 1e6, 1), "pushed": page["last_updated"][:10]}


def linux_wheel(package):
    # the wheel uv would take on 64-bit Linux with Python 3.14
    for wheel in package["wheels"]:
        name = wheel["url"].rsplit("/", 1)[1]
        if name.endswith("-none-any.whl"):
            return wheel
        python_ok = re.search(r"-cp314-cp314-|-abi3-", name)
        if python_ok and "manylinux" in name and "x86_64" in name:
            return wheel
    raise RuntimeError(f"no Linux wheel for {package['name']}")


# 1. which packages the image installs: the lock file without the dev group, for Linux
exported = subprocess.run(["uv", "export", "--frozen", "--no-dev", "--no-hashes", "--project", str(CH / "app")],
                          capture_output=True, text=True, check=True).stdout
wanted = [line.split("==")[0] for line in exported.splitlines()
          if re.match(r"[a-z0-9]", line) and "sys_platform == 'win32'" not in line]

# 2. their Linux wheels
lock = {p["name"]: p for p in tomllib.loads((CH / "app" / "uv.lock").read_text(encoding="utf-8"))["package"]}
wheels = {name: round(linux_wheel(lock[name])["size"] / 1e6, 2) for name in wanted}

out = {
    "date": f"{date.today()}",
    "slim": hub_size(BASE),
    "full": hub_size("3.14-trixie"),
    "packages": len(wheels),
    "wheels_mb": round(sum(wheels.values()), 1),
    "largest_wheels_mb": dict(sorted(wheels.items(), key=lambda item: -item[1])[:6]),
}
(CH / "results" / "v15_image_estimate.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
log.info(out)
