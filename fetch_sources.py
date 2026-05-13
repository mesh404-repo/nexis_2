#!/usr/bin/env python3
"""Fetch YouTube nature/landscape video URLs via Brightdata into sources.txt.

URLs already listed in `processed_sources.txt` (videos the miner has fully
consumed) are excluded from the output so we never queue the same video for
re-download.

Usage:
    python fetch_sources.py
    python fetch_sources.py --queries "nature timelapse,wildlife 4k" --limit 50
    python fetch_sources.py --output /path/to/sources.txt
    python fetch_sources.py --processed-sources processed_sources.txt
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

# Allow running from project root without installing the package.
sys.path.insert(0, str(Path(__file__).parent))

from nexis.miner.pipeline import load_processed_urls

load_dotenv()

# Brightdata Web Scraper dataset ID for YouTube search results.
YOUTUBE_DATASET_ID = "gd_lk56epmy2i5g7lzu0k"
BRIGHTDATA_API_BASE = "https://api.brightdata.com/datasets/v3"

DEFAULT_QUERIES = [
    # Mountains & alpine
    "alpine meadow landscape 4K footage",
    "glacier mountain scenery drone 4K",
    "rocky mountain peaks landscape timelapse",
    "snowy mountain summit aerial 4K no people",
    "himalaya mountain range scenery drone footage",
    "andes mountains aerial landscape 4K",
    "dolomites italy landscape drone 4K",
    # Forests
    "4K forest nature footage ambient no music",
    "tropical rainforest canopy scenery footage",
    "autumn fall foliage forest 4K no music",
    "bamboo forest scenery 4K no people",
    "pine forest winter snow scenery 4K",
    "mossy old growth forest ambient 4K",
    "jungle canopy aerial drone footage",
    # Water & coastlines
    "waterfall nature scenery 4K no music",
    "ocean waves beach landscape 4K drone",
    "river stream nature footage 4K relaxing",
    "lake reflection mountain scenery 4K",
    "coastal cliffs sea scenery drone footage",
    "tropical island beach aerial 4K footage",
    "turquoise lagoon aerial drone 4K",
    "powerful waterfall close up 4K footage",
    "mountain stream flowing rocks close up 4K",
    "ocean waves crashing rocks slow motion 4K",
    "fjord norway landscape drone 4K",
    # Desert & canyon
    "desert landscape sand dunes 4K footage",
    "canyon rock formation scenic 4K drone",
    "mesa plateau desert scenery footage",
    "sahara desert dunes aerial 4K",
    "red rock canyon utah landscape 4K",
    "slot canyon antelope scenery footage",
    "badlands colorful rock landscape drone 4K",
    # Arctic & snow
    "arctic tundra snow landscape 4K footage",
    "winter snow forest scenery 4K no music",
    "frozen lake ice landscape drone footage",
    "iceberg antarctica aerial 4K footage",
    "polar ice floe aerial drone 4K",
    "snowfall slow motion nature 4K",
    # Sky & weather
    "storm clouds timelapse nature 4K",
    "sunrise sunset golden hour landscape 4K",
    "northern lights aurora borealis footage 4K",
    "fog mist valley morning landscape footage",
    "lightning storm timelapse nature 4K",
    "rainbow over mountains nature footage 4K",
    "cloud inversion mountain peaks timelapse",
    "milky way starry sky nature timelapse 4K",
    # Aerial & drone
    "aerial drone national park scenery 4K",
    "drone flyover wilderness landscape footage",
    "cinematic aerial landscape reel 4K",
    "iceland aerial landscape drone 4K",
    "patagonia aerial landscape drone footage",
    "new zealand landscape aerial 4K",
    # Grasslands & wetlands
    "grassland prairie savanna nature 4K footage",
    "wetlands marsh swamp nature scenery footage",
    "wildflower meadow field landscape 4K",
    "lavender field aerial landscape 4K",
    "tulip field spring landscape drone 4K",
    "bamboo grove peaceful scenery 4K",
    # Volcanic & geological
    "volcano lava geothermal landscape footage 4K",
    "volcano eruption aerial drone footage",
    "caldera crater lake aerial 4K",
    "geyser erupting yellowstone footage 4K",
    "basalt columns geological landscape 4K",
    # Tropical & exotic
    "bali rice terraces aerial 4K",
    "maldives aerial island landscape 4K",
    "amazon rainforest aerial drone footage",
    "hawaii landscape aerial drone 4K",
    # Seasonal & atmospheric
    "cherry blossom sakura landscape 4K no people",
    "autumn forest aerial colorful 4K",
    "misty mountain morning timelapse 4K",
    "frost ice close up nature macro 4K",
    # Caves & underground
    "ice cave glacier interior scenery 4K",
    "limestone cave natural formation footage",
]

DEFAULT_SOURCES_FILE = Path(os.getenv("NEXIS_SOURCES_FILE", "sources.txt"))
DEFAULT_PROCESSED_FILE = Path(
    os.getenv("NEXIS_PROCESSED_SOURCES_FILE", "processed_sources.txt")
)
POLL_INTERVAL_SEC = 5
POLL_TIMEOUT_SEC = 3600


def trigger_collection(api_token: str, queries: list[str], num_per_query: int = 10) -> str:
    """Trigger a Brightdata YouTube scrape job and return the snapshot ID."""
    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
    }
    payload = {
        "input": [
            {
                "keyword": q,
                "num_of_posts": str(num_per_query),
                "start_date": "",
                "end_date": "",
                "country": "",
            }
            for q in queries
        ]
    }
    resp = requests.post(
        f"{BRIGHTDATA_API_BASE}/scrape",
        params={
            "dataset_id": YOUTUBE_DATASET_ID,
            "notify": "false",
            "include_errors": "true",
            "type": "discover_new",
            "discover_by": "keyword",
        },
        headers=headers,
        json=payload,
        timeout=180,
    )
    if not resp.ok:
        raise RuntimeError(f"Brightdata trigger failed [{resp.status_code}]: {resp.text}")
    data = resp.json()
    snapshot_id = data.get("snapshot_id")
    if not snapshot_id:
        raise RuntimeError(f"No snapshot_id in response: {data}")
    print(f"Collection triggered. Snapshot ID: {snapshot_id}")
    return snapshot_id


def poll_snapshot(api_token: str, snapshot_id: str) -> list[dict]:
    """Poll until the snapshot is ready and return the records."""
    headers = {"Authorization": f"Bearer {api_token}"}
    deadline = time.time() + POLL_TIMEOUT_SEC

    while time.time() < deadline:
        resp = requests.get(
            f"{BRIGHTDATA_API_BASE}/snapshot/{snapshot_id}",
            params={"format": "json"},
            headers=headers,
            timeout=30,
        )
        if resp.status_code == 202:
            print("Still processing, waiting...")
            time.sleep(POLL_INTERVAL_SEC)
            continue
        resp.raise_for_status()
        return resp.json()

    raise TimeoutError(f"Snapshot {snapshot_id} did not complete within {POLL_TIMEOUT_SEC}s")


def _clean_url(url: str) -> str | None:
    """Return a clean youtube.com/watch URL or None."""
    if not url:
        return None
    if "youtube.com/watch" in url:
        return url.split("&")[0]
    if "youtu.be/" in url:
        return url.split("?")[0]
    return None


def extract_urls(records: list[dict]) -> list[str]:
    """Extract YouTube video URLs from Brightdata search result records."""
    urls: list[str] = []
    seen: set[str] = set()

    def add(raw: str) -> None:
        clean = _clean_url(raw)
        if clean and clean not in seen:
            seen.add(clean)
            urls.append(clean)

    for record in records:
        if record.get("error"):
            continue
        add(record.get("url") or "")

    return urls


def write_sources(
    urls: list[str],
    output: Path,
    limit: int,
    processed_file: Path | None,
) -> None:
    """Merge new URLs into the sources file.

    Deduplicates against existing entries in `output` and against URLs already
    listed in `processed_file` (videos the miner has already fully consumed).
    """
    existing: set[str] = set()
    if output.exists():
        lines = output.read_text(encoding="utf-8").splitlines()
        existing = {l.strip() for l in lines if l.strip() and not l.startswith("#")}

    processed: set[str] = (
        load_processed_urls(processed_file) if processed_file is not None else set()
    )

    new_urls = [u for u in urls if u not in existing and u not in processed][:limit]
    if not new_urls:
        print("No new URLs to add.")
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    needs_leading_newline = (
        output.exists()
        and output.stat().st_size > 0
        and not output.read_bytes().endswith(b"\n")
    )
    with output.open("a", encoding="utf-8") as f:
        if needs_leading_newline:
            f.write("\n")
        f.write("\n".join(new_urls) + "\n")

    print(
        f"Added {len(new_urls)} new URLs to {output} "
        f"(existing: {len(existing)}, processed-skipped: {len(processed)})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch YouTube URLs via Brightdata into sources.txt"
    )
    parser.add_argument(
        "--queries",
        default=",".join(DEFAULT_QUERIES),
        help="Comma-separated search queries (default: nature/landscape preset)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=100000,
        help="Max new URLs to add per run (default: 100000)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_SOURCES_FILE,
        help=f"Output sources file (default: {DEFAULT_SOURCES_FILE})",
    )
    parser.add_argument(
        "--processed-sources",
        type=Path,
        default=DEFAULT_PROCESSED_FILE,
        help=(
            "URLs already consumed by the miner — never re-added to sources. "
            f"Default: {DEFAULT_PROCESSED_FILE}"
        ),
    )
    args = parser.parse_args()

    api_token = os.getenv("BRIGHTDATA_API_TOKEN")
    if not api_token:
        print("Error: BRIGHTDATA_API_TOKEN is not set in .env", file=sys.stderr)
        sys.exit(1)

    queries = [q.strip() for q in args.queries.split(",") if q.strip()]
    print(f"Searching {len(queries)} queries: {queries}")

    snapshot_id = trigger_collection(api_token, queries)
    records = poll_snapshot(api_token, snapshot_id)
    print(f"Received {len(records)} records from Brightdata")

    urls = extract_urls(records)
    print(f"Extracted {len(urls)} YouTube URLs")

    write_sources(urls, args.output, args.limit, args.processed_sources)


if __name__ == "__main__":
    main()
