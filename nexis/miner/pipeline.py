"""Miner interval pipeline: build a 400-sample dataset and upload it.

The pipeline is cache-only: it does NOT download source videos. Run
`python download_sources.py` (or your own job) to populate the shared cache
directory first. Sources that aren't cached are skipped.

Mid-interval progress is persisted to `mining_progress.json` so a crash or
restart resumes without redoing work or re-uploading clips.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ..hash_utils import deterministic_clip_id, sha256_file
from ..models import ClipRecord, IntervalManifest
from ..protocol import (
    CLIP_DURATION_SEC,
    OVERLAP_WINDOW_SEC,
    PROTOCOL_VERSION,
    SAMPLE_COUNT,
    SCHEMA_VERSION,
    TARGET_FPS,
    TARGET_HEIGHT,
    TARGET_NUM_FRAMES,
    TARGET_WIDTH,
)
from ..serialization import write_dataset_parquet, write_manifest
from ..specs import DEFAULT_SPEC_ID
from .captioner import Captioner
from .providers import GenericSourceProvider, SourceProvider

logger = logging.getLogger(__name__)

PROGRESS_FILE = "mining_progress.json"


def _progress_path(workdir: Path) -> Path:
    return workdir / PROGRESS_FILE


def _save_progress(
    workdir: Path,
    interval_id: int,
    offsets: dict[str, int],
    records: list[ClipRecord],
) -> None:
    """Persist mid-interval offsets + accumulated records for crash resume."""
    path = _progress_path(workdir)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "interval_id": interval_id,
            "offsets": offsets,
            "records": [r.model_dump(mode="json") for r in records],
        }
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload))
        tmp.replace(path)
    except Exception as exc:
        logger.warning("failed to save mining progress: %s", exc)


def load_interval_progress(
    workdir: Path, interval_id: int
) -> tuple[dict[str, int], list[ClipRecord]] | None:
    """Return (offsets, records) for the current interval, or None."""
    path = _progress_path(workdir)
    try:
        data = json.loads(path.read_text())
    except Exception:
        return None
    if data.get("interval_id") != interval_id:
        return None
    offsets = {str(k): int(v) for k, v in data.get("offsets", {}).items()}
    try:
        records = [ClipRecord.model_validate(r) for r in data.get("records", [])]
    except Exception as exc:
        logger.warning("ignoring unreadable progress records: %s", exc)
        return None
    logger.info(
        "resuming mid-interval progress interval=%d sources=%d records=%d",
        interval_id,
        len(offsets),
        len(records),
    )
    return offsets, records


def clear_interval_progress(workdir: Path) -> None:
    """Remove the progress file after a successful upload."""
    path = _progress_path(workdir)
    try:
        path.unlink(missing_ok=True)
    except Exception as exc:
        logger.warning("failed to clear mining progress: %s", exc)


def load_processed_urls(path: Path) -> set[str]:
    """Return the set of URLs already fully consumed (one per line)."""
    if not path.exists():
        return set()
    try:
        return {
            line.strip()
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.startswith("#")
        }
    except Exception as exc:
        logger.warning("failed to read processed sources %s: %s", path, exc)
        return set()


def append_processed_urls(path: Path, urls: list[str]) -> None:
    """Append URLs to the processed-sources log, deduping against existing."""
    if not urls:
        return
    existing = load_processed_urls(path)
    new = [u for u in urls if u and u not in existing]
    if not new:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        needs_leading_newline = (
            path.exists()
            and path.stat().st_size > 0
            and not path.read_bytes().endswith(b"\n")
        )
        with path.open("a", encoding="utf-8") as f:
            if needs_leading_newline:
                f.write("\n")
            f.write("\n".join(new) + "\n")
    except Exception as exc:
        logger.warning("failed to append processed sources %s: %s", path, exc)


def _video_stream(info: dict[str, Any]) -> dict[str, Any]:
    for stream in info.get("streams", []):
        if stream.get("codec_type") == "video":
            return stream
    raise ValueError("video stream not found")


def _canonical_url(url: str) -> str:
    parsed = urlparse(url.strip())
    host = (parsed.hostname or "").lower()
    if host == "youtu.be":
        video_id = parsed.path.strip("/")
        if video_id:
            return f"https://www.youtube.com/watch?v={video_id}"
    if host == "youtube.com" or host.endswith(".youtube.com"):
        query = parse_qs(parsed.query)
        values = query.get("v", [])
        if values and values[0].strip():
            return f"https://www.youtube.com/watch?v={values[0].strip()}"
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "v"} and parts[1].strip():
            return f"https://www.youtube.com/watch?v={parts[1].strip()}"
    return url.strip()


class MinerPipeline:
    """Build a strict-spec 400-sample dataset from pre-cached video sources."""

    def __init__(
        self,
        store: Any,
        source_provider: SourceProvider | None = None,
        spec_id: str = DEFAULT_SPEC_ID,
        sample_count: int = SAMPLE_COUNT,
        captioner: Captioner | None = None,
        cache_dir: Path | None = None,
        processed_sources_file: Path | None = None,
    ):
        self.store = store
        self.source_provider = source_provider or GenericSourceProvider()
        self.spec_id = spec_id
        self.sample_count = sample_count
        # No-op captioner if none supplied / no API key — produces empty
        # captions and the trainer falls back to its default prompt.
        self.captioner = captioner or Captioner()
        self.cache_dir = cache_dir
        self.processed_sources_file = processed_sources_file

    async def run_interval(
        self,
        *,
        sources_file: Path,
        netuid: int,
        miner_hotkey: str,
        interval_id: int,
        workdir: Path,
        cache_dir: Path | None = None,
        processed_sources_file: Path | None = None,
    ) -> tuple[Path, Path]:
        if interval_id < 1:
            raise ValueError("interval_id must be >= 1")
        effective_cache_dir = cache_dir or self.cache_dir
        if effective_cache_dir is None:
            raise ValueError("cache_dir is required (cache-only pipeline)")
        effective_processed_file = processed_sources_file or self.processed_sources_file
        processed_urls: set[str] = (
            load_processed_urls(effective_processed_file)
            if effective_processed_file is not None
            else set()
        )
        logger.info(
            "miner pipeline start interval_id=%d hotkey=%s sample_count=%d cache=%s processed=%d",
            interval_id,
            miner_hotkey,
            self.sample_count,
            effective_cache_dir,
            len(processed_urls),
        )
        workdir.mkdir(parents=True, exist_ok=True)
        clips_dir = workdir / "clips"
        frames_dir = workdir / "frames"
        out_dir = workdir / "out" / str(interval_id)
        if out_dir.exists():
            shutil.rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        resume = load_interval_progress(workdir, interval_id)
        if resume is not None:
            offsets, records = resume
        else:
            offsets, records = {}, []

        seen_positions: dict[str, list[float]] = {}
        assets_to_upload: dict[str, Path] = {}
        for record in records:
            canonical = record.source_video_url
            seen_positions.setdefault(canonical, []).append(record.clip_start_sec)
            clip_path = clips_dir / f"{record.clip_id}.mp4"
            frame_path = frames_dir / f"{record.clip_id}.jpg"
            assets_to_upload[record.clip_uri] = clip_path
            assets_to_upload[record.first_frame_uri] = frame_path

        urls = list(self.source_provider.read_sources(sources_file))
        if not urls:
            raise RuntimeError(f"no sources defined in {sources_file}")

        # (url, cached_path) pairs whose source was fully consumed in this
        # interval. Cleaned up after a successful upload.
        consumed: list[tuple[str, Path]] = []

        for url in urls:
            if len(records) >= self.sample_count:
                break
            canonical = _canonical_url(url)
            source_id = self.source_provider.source_video_id(url)

            if url in processed_urls or canonical in processed_urls:
                logger.info(
                    "skip already-processed source source_id=%s url=%s",
                    source_id,
                    url,
                )
                continue

            cached_path = self.source_provider.lookup_cached(effective_cache_dir, source_id)
            if cached_path is None:
                logger.info(
                    "skip uncached source source_id=%s url=%s "
                    "(run download_sources.py to populate cache)",
                    source_id,
                    url,
                )
                continue

            logger.info(
                "processing cached source source_id=%s path=%s url=%s",
                source_id,
                cached_path,
                url,
            )

            try:
                probe = self.source_provider.probe(cached_path)
            except Exception as exc:
                logger.warning("source probe failed path=%s err=%s", cached_path, exc)
                continue

            duration = float(probe.get("format", {}).get("duration") or 0.0)
            total_segments = int(math.floor(duration / CLIP_DURATION_SEC))
            if total_segments <= 0:
                logger.warning("source has no usable segments source_id=%s", source_id)
                continue

            stream = _video_stream(probe)
            src_width = int(stream.get("width", 0) or 0)
            src_height = int(stream.get("height", 0) or 0)
            if src_width < TARGET_WIDTH or src_height < TARGET_HEIGHT:
                logger.warning(
                    "source resolution below target (got %dx%d, need >= %dx%d) source_id=%s",
                    src_width,
                    src_height,
                    TARGET_WIDTH,
                    TARGET_HEIGHT,
                    source_id,
                )
                continue

            start_idx = offsets.get(source_id, 0)
            fully_consumed = True
            for idx in range(start_idx, total_segments):
                if len(records) >= self.sample_count:
                    fully_consumed = False
                    break
                start = float(idx) * CLIP_DURATION_SEC

                # Within-dataset overlap protection.
                positions = seen_positions.setdefault(canonical, [])
                if any(abs(start - prev) < OVERLAP_WINDOW_SEC for prev in positions):
                    offsets[source_id] = idx + 1
                    continue

                clip_id = deterministic_clip_id(source_id, start, CLIP_DURATION_SEC)
                clip_path = clips_dir / f"{clip_id}.mp4"
                frame_path = frames_dir / f"{clip_id}.jpg"
                try:
                    self.source_provider.create_clip(cached_path, clip_path, start)
                    self.source_provider.extract_first_frame(clip_path, frame_path)
                except Exception as exc:
                    logger.warning(
                        "clip extraction failed source_id=%s start=%.3f err=%s",
                        source_id,
                        start,
                        exc,
                    )
                    offsets[source_id] = idx + 1
                    continue

                positions.append(start)
                caption = self.captioner.caption_frame(frame_path) if self.captioner.enabled else ""
                record = ClipRecord(
                    clip_id=clip_id,
                    clip_uri=f"clips/{clip_path.name}",
                    clip_sha256=sha256_file(clip_path),
                    first_frame_uri=f"frames/{frame_path.name}",
                    first_frame_sha256=sha256_file(frame_path),
                    source_video_id=source_id,
                    clip_start_sec=start,
                    duration_sec=CLIP_DURATION_SEC,
                    caption=caption,
                    width=TARGET_WIDTH,
                    height=TARGET_HEIGHT,
                    fps=float(TARGET_FPS),
                    num_frames=TARGET_NUM_FRAMES,
                    source_video_url=canonical,
                )
                records.append(record)
                assets_to_upload[record.clip_uri] = clip_path
                assets_to_upload[record.first_frame_uri] = frame_path
                offsets[source_id] = idx + 1
                _save_progress(workdir, interval_id, offsets, records)

            if fully_consumed:
                consumed.append((url, cached_path))

        if len(records) != self.sample_count:
            raise RuntimeError(
                f"failed to produce {self.sample_count} samples from cached sources "
                f"(got {len(records)}); populate cache via download_sources.py "
                f"or add more URLs to sources.txt"
            )

        dataset_path = out_dir / "dataset.parquet"
        write_dataset_parquet(records, dataset_path)
        logger.info("dataset written interval=%d records=%d", interval_id, len(records))
        manifest = IntervalManifest(
            protocol_version=PROTOCOL_VERSION,
            schema_version=SCHEMA_VERSION,
            spec_id=self.spec_id,
            netuid=netuid,
            miner_hotkey=miner_hotkey,
            interval_id=interval_id,
            record_count=len(records),
            dataset_sha256=sha256_file(dataset_path),
        )
        manifest_path = out_dir / "manifest.json"
        write_manifest(manifest, manifest_path)

        base_key = f"{interval_id}"
        await self.store.upload_file(f"{base_key}/dataset.parquet", dataset_path, use_write=True)
        for relative_uri, local_path in assets_to_upload.items():
            await self.store.upload_file(
                f"{base_key}/{relative_uri.lstrip('/')}",
                local_path,
                use_write=True,
            )
        # Manifest last: signals the upload is complete.
        await self.store.upload_file(f"{base_key}/manifest.json", manifest_path, use_write=True)
        clear_interval_progress(workdir)

        if consumed:
            consumed_urls = [url for url, _ in consumed]
            if effective_processed_file is not None:
                append_processed_urls(effective_processed_file, consumed_urls)
            for url, path in consumed:
                try:
                    path.unlink(missing_ok=True)
                    logger.info("deleted exhausted cached source url=%s path=%s", url, path)
                except Exception as exc:
                    logger.warning("failed to delete cached source %s: %s", path, exc)

        logger.info("uploaded interval package hotkey=%s interval=%d", miner_hotkey, interval_id)
        return dataset_path, manifest_path
