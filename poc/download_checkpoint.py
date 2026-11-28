"""Download and verify the pretrained ByteDance Note_pedal checkpoint from Zenodo."""

import hashlib
from pathlib import Path
import requests

ZENODO_URL = (
    "https://zenodo.org/record/4034264/files/"
    "CRNN_note_F1%3D0.9677_pedal_F1%3D0.9186.pth?download=1"
)
EXPECTED_SIZE = 171_966_578
EXPECTED_MD5 = "22b961b77c1878239fec963362097045"

DEST_PATH = Path(__file__).resolve().parent / "models" / "CRNN_note_F1=0.9677_pedal_F1=0.9186.pth"


def verify_file(path: Path) -> tuple[int, str]:
    size = path.stat().st_size
    md5 = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            md5.update(chunk)
    return size, md5.hexdigest()


def main() -> None:
    DEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    if DEST_PATH.exists():
        size, digest = verify_file(DEST_PATH)
        if size == EXPECTED_SIZE and digest == EXPECTED_MD5:
            print(f"Checkpoint already present and verified: {DEST_PATH}")
            print(f"Size: {size} bytes, MD5: {digest}")
            return
        raise RuntimeError(
            f"Existing file failed verification (size={size}, md5={digest}); "
            f"expected size={EXPECTED_SIZE}, md5={EXPECTED_MD5}."
        )

    tmp_path = DEST_PATH.with_suffix(".pth.part")
    tmp_path.unlink(missing_ok=True)
    print(f"Downloading {ZENODO_URL} -> {DEST_PATH}", flush=True)
    headers = {"User-Agent": "piano-transcriber-poc/0.1 (Python requests)"}
    with requests.get(ZENODO_URL, headers=headers, stream=True, timeout=(15, 60)) as resp:
        resp.raise_for_status()
        downloaded = 0
        next_report = 25 * 1024 * 1024
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    downloaded += len(chunk)
                    if downloaded >= next_report:
                        print(f"Downloaded {downloaded / (1024 * 1024):.1f} MiB...", flush=True)
                        next_report += 25 * 1024 * 1024

    size, digest = verify_file(tmp_path)
    if size != EXPECTED_SIZE or digest != EXPECTED_MD5:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Downloaded file failed verification (size={size}, md5={digest}); "
            f"expected size={EXPECTED_SIZE}, md5={EXPECTED_MD5}."
        )

    tmp_path.rename(DEST_PATH)
    print(f"Download verified: {DEST_PATH}")
    print(f"Size: {size} bytes, MD5: {digest}")


if __name__ == "__main__":
    main()
