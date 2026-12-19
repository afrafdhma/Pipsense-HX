"""Acquire only the two field archives via the Zenodo API; requires 7-Zip."""
from pathlib import Path
import hashlib
import json
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parent
raw = ROOT / "data" / "zenodo"
raw.mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen("https://zenodo.org/api/records/18631450", timeout=60) as reply:
    metadata = json.load(reply)
assert metadata["metadata"]["license"]["id"] == "cc-by-4.0"
(raw / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf8")
for item in metadata["files"]:
    if item["key"] not in {"leak acoustic data.rar", "no leak acoustic data.rar"}:
        continue
    archive = raw / item["key"]
    for attempt in range(4):
        if archive.exists() and "md5:" + hashlib.md5(archive.read_bytes()).hexdigest() == item["checksum"]:
            break
        offset = archive.stat().st_size if archive.exists() else 0
        request = urllib.request.Request(item["links"]["self"] + "?part=" + str(offset), headers={"Range": f"bytes={offset}-"})
        with urllib.request.urlopen(request, timeout=120) as reply:
            append = reply.status == 206 and reply.headers.get("Content-Range", "").startswith(f"bytes {offset}-")
            with archive.open("ab" if append else "wb") as dest:
                while chunk := reply.read(32768):
                    dest.write(chunk)
    assert "md5:" + hashlib.md5(archive.read_bytes()).hexdigest() == item["checksum"]
    subprocess.run(["7z", "x", "-y", str(archive), "-o" + str(raw / archive.stem)], check=True)
