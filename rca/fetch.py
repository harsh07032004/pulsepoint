"""Download RE2-SS from Zenodo, check it, and extract the files used here.

    python -m rca.fetch
"""
import hashlib
import re
import urllib.request
import zipfile
from pathlib import Path

URL = "https://zenodo.org/records/14590730/files/RE2-SS.zip?download=1"
MD5 = "bd747a8fc7c5be00c613e13fbf9dd74b"
ARCHIVE = Path("data/RE2-SS.zip")
DEST = Path("data/re2_ss")
# Only these names are written, so an archive entry cannot escape DEST.
WANTED = re.compile(r"^RE2-SS/([a-z-]+_[a-z]+)/([0-9]+)/(simple_metrics\.csv|logts\.csv|inject_time\.txt)$")


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def extract(archive: Path, dest: Path) -> int:
    count = 0
    with zipfile.ZipFile(archive) as z:
        for info in z.infolist():
            match = WANTED.match(info.filename)
            if match:
                target = dest / match[1] / match[2] / match[3]
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
                count += 1
    return count


def main() -> None:
    ARCHIVE.parent.mkdir(exist_ok=True)
    if not ARCHIVE.exists():
        print("downloading RE2-SS.zip (246 MB)")
        urllib.request.urlretrieve(URL, ARCHIVE)
    if md5(ARCHIVE) != MD5:
        raise SystemExit(f"{ARCHIVE} does not match the published checksum; delete it and retry")
    print(f"extracted {extract(ARCHIVE, DEST)} files into {DEST}")


if __name__ == "__main__":
    main()
