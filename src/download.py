import time
from pathlib import Path

import requests

HEADERS = {"User-Agent": "Mozilla/5.0 (house-price-drift research pipeline)"}


def remote_size(url):
    try:
        r = requests.head(url, headers=HEADERS, allow_redirects=True, timeout=60)
        r.raise_for_status()
    except requests.RequestException:
        return None
    size = r.headers.get("Content-Length")
    return int(size) if size and int(size) > 0 else None


def download(url, dest: Path, retries=3):
    dest.parent.mkdir(parents=True, exist_ok=True)
    expected = remote_size(url)
    if dest.exists() and (expected is None or dest.stat().st_size == expected):
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, headers=HEADERS, stream=True, timeout=120) as r:
                r.raise_for_status()
                with open(part, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        f.write(chunk)
            if expected is not None and part.stat().st_size != expected:
                raise IOError(f"{dest.name}: got {part.stat().st_size} bytes, expected {expected}")
            part.replace(dest)
            return dest
        except (requests.RequestException, IOError) as e:
            if attempt == retries:
                raise
            print(f"  retry {attempt} for {dest.name}: {e}")
            time.sleep(5 * attempt)
