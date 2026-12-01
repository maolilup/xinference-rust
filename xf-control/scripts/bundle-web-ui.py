"""Package a built frontend export for Cargo installations of xf-server."""

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dist", type=Path, default=repo / "frontend" / "out")
    dist = parser.parse_args().dist.resolve()
    if not (dist / "index.html").is_file() or not (dist / "_next" / "static").is_dir():
        parser.error(f"{dist} is not a Next.js static export")

    files = sorted(path for path in dist.rglob("*") if path.is_file())
    output = repo / "xf-control" / "crates" / "xf-server" / "assets" / "web-dist.zip"
    output.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with ZipFile(temp, "w") as archive:
            for path in files:
                entry = ZipInfo(path.relative_to(dist).as_posix())
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                archive.writestr(entry, path.read_bytes(), ZIP_DEFLATED, compresslevel=9)
        temp.replace(output)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Bundled {len(files)} files ({output.stat().st_size:,} bytes) into {output.relative_to(repo)}")


if __name__ == "__main__":
    main()
