#!/usr/bin/env python3
"""Populate the shared cache with videos listed in sources.txt.

The miner pipeline (`nexis mine`) is cache-only: it reads from the cache and
skips any URL whose video is not present. Run this script (manually, on a
cron, or as a systemd timer) to keep the cache fresh.

Usage:
    python download_sources.py                          # sources.txt → .nexis/cache
    python download_sources.py --sources my.txt         # custom sources file
    python download_sources.py --cache-dir /tmp/cache   # custom cache directory
    python download_sources.py --no-skip-existing       # re-download even if cached
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

# Allow running from project root without installing the package.
sys.path.insert(0, str(Path(__file__).parent))

from nexis.miner.pipeline import load_processed_urls
from nexis.miner.providers import GenericSourceProvider
from nexis.miner.youtube import (
    cached_video_path,
    download_to_cache,
    read_sources,
)

logger = logging.getLogger("download_sources")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download source videos into the shared miner cache."
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("sources.txt"),
        help="Path to sources file (default: sources.txt)",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(".nexis/cache"),
        help="Cache directory the miner pipeline reads from (default: .nexis/cache)",
    )
    parser.add_argument(
        "--no-skip-existing",
        action="store_true",
        help="Re-download even if the cached file already exists",
    )
    parser.add_argument(
        "--processed-sources",
        type=Path,
        default=Path("processed_sources.txt"),
        help=(
            "URLs already fully consumed by the miner (one per line). "
            "These are skipped to prevent re-downloading exhausted sources. "
            "Default: processed_sources.txt"
        ),
    )
    parser.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        help="Enable DEBUG logging",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    sources_file: Path = args.sources
    cache_dir: Path = args.cache_dir
    skip_existing: bool = not args.no_skip_existing

    if not sources_file.exists():
        print(f"ERROR: sources file not found: {sources_file}", file=sys.stderr)
        sys.exit(1)

    urls = read_sources(sources_file)
    if not urls:
        print(f"No URLs found in {sources_file}")
        sys.exit(0)

    provider = GenericSourceProvider()
    cache_dir.mkdir(parents=True, exist_ok=True)
    processed_urls = load_processed_urls(args.processed_sources)

    print(f"Found {len(urls)} URL(s) in {sources_file}")
    print(f"Cache directory: {cache_dir}")
    if processed_urls:
        print(f"Processed-URL log: {args.processed_sources} ({len(processed_urls)} URLs)")
    print()

    success = 0
    skipped = 0
    failed = 0

    for i, url in enumerate(urls, 1):
        source_id = provider.source_video_id(url)
        target = cached_video_path(cache_dir, source_id)
        print(f"[{i}/{len(urls)}] {url} -> {target.name}")

        if url in processed_urls:
            print(f"  SKIP  already processed (in {args.processed_sources.name})")
            skipped += 1
            continue

        if target.exists():
            if skip_existing:
                print(f"  SKIP  already cached")
                skipped += 1
                continue
            target.unlink()

        try:
            path = download_to_cache(url, cache_dir, source_id)
            print(f"  OK    {path}")
            success += 1
        except Exception as exc:
            print(f"  FAIL  {exc}")
            failed += 1

    print()
    print(f"Done — success: {success}  skipped: {skipped}  failed: {failed}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
