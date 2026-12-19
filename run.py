"""Execute all processing stages from the project directory."""
import argparse
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument("--download",action="store_true",help="Verify and extract the two Zenodo archives first")
args=parser.parse_args()
stages=["collect","clean","audit","features","train","figures","report","publish_hx"]
if args.download:
    stages.insert(0,"acquire")
elif not any((root/"data"/"zenodo").rglob("*.wav")):
    parser.error("Real recordings missing. Run with --download (requires 7-Zip on PATH).")
for stage in stages:
    print(f"PipeSense | {stage}", flush=True)
    subprocess.run([sys.executable,root/(stage+".py")],check=True,cwd=root)
