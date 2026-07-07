from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
import zipfile
from pathlib import Path
from urllib.parse import urlencode, unquote
from urllib.request import HTTPCookieProcessor, Request, build_opener


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


FILES = {
    "models": {
        "id": "1FdAWKpZTJBYctLNOZmlXGP7FGhE4etf0",
        "description": "YCB object set CAD models",
    },
    "grasps": {
        "id": "1p_cLNYHIaTAWXJCYENNmKi6Rwmvdzg8x",
        "description": "YCB-Affordance grasp annotations",
    },
    "ycb_video": {
        "id": "1if4VoEXNx9W3XCn0Y7Fp15B4GpcYbyYi",
        "description": "Optional YCB-Video dataset with scene images",
    },
}


def content_disposition_filename(header: str | None) -> str | None:
    if not header:
        return None
    match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";]+)"?', header)
    if not match:
        return None
    return unquote(match.group(1))


def google_drive_download(file_id: str, destination: Path, chunk_size: int = 1024 * 1024) -> Path:
    opener = build_opener(HTTPCookieProcessor())
    url = f"https://drive.google.com/uc?export=download&id={file_id}"

    response = opener.open(Request(url, headers={"User-Agent": "Mozilla/5.0"}))
    content_type = response.headers.get("Content-Type", "")
    first_bytes = response.read(chunk_size)

    if "text/html" in content_type:
        text = first_bytes.decode("utf-8", errors="replace") + response.read().decode(
            "utf-8", errors="replace"
        )
        confirm_url = google_drive_confirm_url(text, file_id, url)
        if confirm_url is None:
            debug_path = destination / f"{file_id}.google_drive_response.html"
            debug_path.parent.mkdir(parents=True, exist_ok=True)
            debug_path.write_text(text, encoding="utf-8", errors="replace")
            raise RuntimeError(
                "Google Drive confirmation token was not found. "
                f"Saved response for inspection at {debug_path}"
            )
        response = opener.open(Request(confirm_url, headers={"User-Agent": "Mozilla/5.0"}))
        first_bytes = response.read(chunk_size)

    filename = content_disposition_filename(response.headers.get("Content-Disposition"))
    output_path = destination / (filename or f"{file_id}.download")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("wb") as handle:
        handle.write(first_bytes)
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)

    return output_path


def google_drive_probe(file_id: str, chunk_size: int = 1024 * 1024) -> dict[str, str | int | None]:
    opener = build_opener(HTTPCookieProcessor())
    url = f"https://drive.google.com/uc?export=download&id={file_id}"
    response = opener.open(Request(url, headers={"User-Agent": "Mozilla/5.0"}))
    content_type = response.headers.get("Content-Type", "")
    first_bytes = response.read(chunk_size)

    metadata: dict[str, str | int | None] = {
        "file_id": file_id,
        "content_type": content_type,
        "content_length": response.headers.get("Content-Length"),
        "filename": content_disposition_filename(response.headers.get("Content-Disposition")),
        "requires_confirmation": None,
        "drive_message": None,
    }

    if "text/html" in content_type:
        text = first_bytes.decode("utf-8", errors="replace") + response.read().decode(
            "utf-8", errors="replace"
        )
        metadata["requires_confirmation"] = google_drive_confirm_url(text, file_id, url) is not None
        filename_match = re.search(r"<span[^>]*class=\"uc-name-size\"[^>]*>(.*?)</span>", text, re.DOTALL)
        if filename_match:
            metadata["drive_message"] = re.sub(r"\s+", " ", html.unescape(filename_match.group(1))).strip()
        else:
            title_match = re.search(r"<title>(.*?)</title>", text, re.DOTALL)
            if title_match:
                metadata["drive_message"] = re.sub(r"\s+", " ", html.unescape(title_match.group(1))).strip()

    return metadata


def google_drive_confirm_url(text: str, file_id: str, base_url: str) -> str | None:
    text = html.unescape(text)

    href_match = re.search(r'href="([^"]*?/uc\?export=download[^"]+)"', text)
    if href_match:
        href = href_match.group(1).replace("&amp;", "&")
        if href.startswith("/"):
            return "https://drive.google.com" + href
        return href

    token_match = re.search(r"confirm=([^&\"'>]+)", text)
    if token_match:
        confirm_url = f"{base_url}&confirm={token_match.group(1)}"
        uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', text)
        if uuid_match:
            confirm_url += f"&uuid={uuid_match.group(1)}"
        return confirm_url

    form_match = re.search(r'<form[^>]+action="([^"]+)"[^>]*>(.*?)</form>', text, re.DOTALL)
    if form_match:
        action = form_match.group(1)
        fields = dict(re.findall(r'name="([^"]+)"\s+value="([^"]*)"', form_match.group(2)))
        fields.setdefault("id", file_id)
        query = urlencode(fields)
        if action.startswith("/"):
            action = "https://drive.google.com" + action
        separator = "&" if "?" in action else "?"
        return f"{action}{separator}{query}"

    return None


def maybe_extract(path: Path, extract_dir: Path) -> Path | None:
    if zipfile.is_zipfile(path):
        extract_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(path) as archive:
            archive.extractall(extract_dir)
        return extract_dir

    unpack_formats = {".tar", ".gz", ".tgz", ".bz2", ".xz"}
    if path.suffix.lower() in unpack_formats or "".join(path.suffixes[-2:]).lower() in {
        ".tar.gz",
        ".tar.bz2",
        ".tar.xz",
    }:
        extract_dir.mkdir(parents=True, exist_ok=True)
        shutil.unpack_archive(str(path), str(extract_dir))
        return extract_dir

    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official YCB-Affordance data files.")
    parser.add_argument(
        "--component",
        choices=sorted(FILES),
        action="append",
        default=None,
        help="Component to download. Repeat for multiple. Defaults to grasps only.",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("data/ycb_affordance"))
    parser.add_argument("--extract", action="store_true", help="Extract zip/tar archives after download.")
    parser.add_argument("--dry-run", action="store_true", help="Print planned downloads without network access.")
    parser.add_argument("--probe", action="store_true", help="Probe Google Drive metadata without downloading.")
    args = parser.parse_args()

    components = args.component or ["grasps"]
    archive_dir = args.out_dir / "archives"

    for component in components:
        metadata = FILES[component]
        print(f"{component}: {metadata['description']}")
        print(f"  Google Drive id: {metadata['id']}")
        if args.dry_run:
            continue
        if args.probe:
            print(f"  probe: {google_drive_probe(metadata['id'])}")
            continue

        downloaded = google_drive_download(metadata["id"], archive_dir)
        print(f"  downloaded: {downloaded}")
        if args.extract:
            extracted = maybe_extract(downloaded, args.out_dir / component)
            if extracted:
                print(f"  extracted: {extracted}")
            else:
                print("  not extracted: unsupported or non-archive file")


if __name__ == "__main__":
    main()
