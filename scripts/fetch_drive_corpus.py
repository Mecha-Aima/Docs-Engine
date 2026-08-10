"""
Fetches all files from a shared Google Drive FOLDER into a local cache
directory, automatically -- no manual browser download.

Only works if the folder is shared as "anyone with the link can view".
If your teammate's folder is restricted to specific emails, this will
fail and we'll need proper OAuth credentials instead.

Usage:
    uv run python scripts/fetch_drive_corpus.py "https://drive.google.com/drive/folders/YOUR_FOLDER_ID"

Files land in: .cache/corpus/   (gitignored -- never gets committed)
"""

import sys
from pathlib import Path

import gdown

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache" / "corpus"


def main(folder_url: str):
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Fetching folder into {CACHE_DIR} ...")
    gdown.download_folder(url=folder_url, output=str(CACHE_DIR), quiet=False, use_cookies=False)

    files = list(CACHE_DIR.rglob("*.*"))
    print(f"\nFetched {len(files)} files:")
    for f in files:
        print(f"  {f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print('Usage: uv run python scripts/fetch_drive_corpus.py "https://drive.google.com/drive/folders/..."')
        sys.exit(1)
    main(sys.argv[1])