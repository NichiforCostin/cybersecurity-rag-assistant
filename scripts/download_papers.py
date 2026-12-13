"""Download the 24 papers listed in data/papers.csv from arXiv into data/papers/.

Run:  python scripts/download_papers.py
"""
import csv
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "papers"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(ROOT / "data" / "papers.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        target = OUT / f"{r['arxiv_id']}.pdf"
        if target.exists():
            print(f"exists  {target.name}")
            continue
        url = f"https://arxiv.org/pdf/{r['arxiv_id']}"
        req = urllib.request.Request(url, headers={"User-Agent": "rag-course-project/1.0"})
        with urllib.request.urlopen(req, timeout=60) as resp:
            target.write_bytes(resp.read())
        print(f"saved   {target.name}  ({r['title'][:60]})")
        time.sleep(3)  # be polite to arXiv


if __name__ == "__main__":
    main()
