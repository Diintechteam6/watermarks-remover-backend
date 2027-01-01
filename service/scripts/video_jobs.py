#!/usr/bin/env python3
"""Visible-watermark (logo / text overlay) removal for video, run as async jobs.

This module backs the ``/video/*`` HTTP endpoints used by the web frontend. It
adds what the existing pipeline did not have -- removing a *visible* watermark
from a user-selected rectangle -- and then reuses the existing pipeline for the
rest of the work:

1. Region removal (new): ffmpeg ``delogo`` (interpolates the selected rectangle
   from its surrounding pixels) or ``boxblur`` restricted to the rectangle.
2. AI provenance metadata strip (existing): ``av_meta.clean_av`` removes
   C2PA / XMP / AI-generator atoms from the MP4 produced in step 1.
3. Pixel purification (existing, optional): ``clean_video.video_purify`` via
   CtrlRegen / DiffusionPurification when those GPU backends are configured.

Jobs run on worker threads. Progress for step 1 is read from ffmpeg's own
``-progress`` stream (``out_time_us`` against the probed duration), so the
status the client sees is the encoder's real position, never an estimate.

Stdlib only, like the rest of the service. ffmpeg/ffprobe must be on PATH (or
pointed to with WATERMARKS_FFMPEG / WATERMARKS_FFPROBE).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from av_meta import clean_av
from clean_video import video_purify
from common import eprint, subprocess_creationflags, subprocess_preexec_fn, which

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_VIDEO_BYTES = int(os.environ.get("WATERMARKS_MAX_VIDEO_BYTES", str(1024 << 20)))
JOB_TTL_SECONDS = int(os.environ.get("WATERMARKS_JOB_TTL_SECONDS", str(3 * 3600)))
MAX_CONCURRENT_JOBS = max(1, int(os.environ.get("WATERMARKS_MAX_CONCURRENT_JOBS", "2")))
MAX_REGIONS = 8
JOB_TIMEOUT_SECONDS = int(os.environ.get("WATERMARKS_VIDEO_TIMEOUT", str(2 * 3600)))

SUPPORTED_EXTENSIONS = {
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".m4v": "video/x-m4v",
    ".webm": "video/webm",
    ".mkv": "video/x-matroska",
    ".avi": "video/x-msvideo",
}

METHODS = {
    "delogo": {
        "label": "Smart fill",
        "description": "Rebuilds the selected area from the surrounding pixels (ffmpeg delogo). "
        "Best for logos and text overlays.",
    },
    "blur": {
        "label": "Blur",
        "description": "Applies a strong box blur inside the selected area only. "
        "Best for busy or moving backgrounds.",
    },
}

QUALITY_PRESETS = {
    "high": {"label": "High quality", "crf": 18, "preset": "slow"},
    "balanced": {"label": "Balanced", "crf": 21, "preset": "medium"},
    "fast": {"label": "Fast", "crf": 24, "preset": "veryfast"},
}


def _default_jobs_dir() -> Path:
    raw = os.environ.get("WATERMARKS_JOBS_DIR", "").strip()
    return Path(raw) if raw else Path(tempfile.gettempdir()) / "watermarks-remover-jobs"


JOBS_DIR = _default_jobs_dir()


def ffmpeg_bin() -> str | None:
    return os.environ.get("WATERMARKS_FFMPEG") or which("ffmpeg")


def ffprobe_bin() -> str | None:
    return os.environ.get("WATERMARKS_FFPROBE") or which("ffprobe")


def _run(args: list[str], timeout: int = 60) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        check=False,
        preexec_fn=subprocess_preexec_fn,
        creationflags=subprocess_creationflags,
    )


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


def _fraction(value: str | None) -> float | None:
    if not value or value in ("0/0", "N/A"):
        return None
    try:
        if "/" in value:
            num, den = value.split("/", 1)
            d = float(den)
            return float(num) / d if d else None
        return float(value)
    except ValueError:
        return None


def probe_video(path: Path) -> dict[str, Any]:
    """Return width/height/duration/fps/codec/has_audio, or raise ValueError."""
    ffprobe = ffprobe_bin()
    if not ffprobe:
        raise RuntimeError("ffprobe is not available on PATH")
    r = _run(
        [
            ffprobe,
            "-v",
            "error",
            "-print_format",
            "json",
            "-show_format",
            "-show_streams",
            str(path),
        ]
    )
    if r.returncode != 0:
        raise ValueError("file is not a readable video: " + (r.stderr or "").strip()[-300:])
    try:
        info = json.loads(r.stdout or "{}")
    except json.JSONDecodeError as e:
        raise ValueError("could not parse ffprobe output") from e
    streams = info.get("streams") or []
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video"
            and not (s.get("disposition") or {}).get("attached_pic")
        ),
        None,
    )
    if video is None:
        raise ValueError("file contains no video stream")
    audio = next((s for s in streams if s.get("codec_type") == "audio"), None)
    width, height = int(video.get("width") or 0), int(video.get("height") or 0)
    if width <= 0 or height <= 0:
        raise ValueError("video stream has no dimensions")
    # Honour display rotation so selection coordinates match what the browser shows.
    rotation = 0
    for sd in video.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                rotation = int(float(sd["rotation"])) % 360
            except (TypeError, ValueError):
                rotation = 0
    if rotation in (90, 270):
        width, height = height, width
    duration = _fraction((info.get("format") or {}).get("duration")) or _fraction(
        video.get("duration")
    )
    return {
        "width": width,
        "height": height,
        "duration": duration,
        "fps": _fraction(video.get("avg_frame_rate")) or _fraction(video.get("r_frame_rate")),
        "video_codec": video.get("codec_name"),
        "audio_codec": audio.get("codec_name") if audio else None,
        "has_audio": audio is not None,
        "format_name": (info.get("format") or {}).get("format_name"),
        "bit_rate": int((info.get("format") or {}).get("bit_rate") or 0) or None,
    }


# ---------------------------------------------------------------------------
# Options / validation
# ---------------------------------------------------------------------------


def options_payload() -> dict[str, Any]:
    ff = ffmpeg_bin()
    fp = ffprobe_bin()
    return {
        "ok": True,
        "ffmpeg": {"available": bool(ff and fp), "path": ff},
        "max_upload_bytes": MAX_VIDEO_BYTES,
        "max_regions": MAX_REGIONS,
        "formats": [{"extension": ext, "mime": mime} for ext, mime in SUPPORTED_EXTENSIONS.items()],
        "methods": [{"id": k, **v} for k, v in METHODS.items()],
        "quality_presets": [
            {"id": k, "label": v["label"], "crf": v["crf"]} for k, v in QUALITY_PRESETS.items()
        ],
        "defaults": {
            "method": "delogo",
            "quality": "balanced",
            "strip_metadata": True,
            "keep_non_ai_metadata": False,
            "remove_pixel": None,
        },
        "pixel_backends": {
            "ctrlregen": bool(os.environ.get("NOAI_WATERMARK_DIR")),
            "diffusion": bool(os.environ.get("MARKDIFFUSION_DIR")),
        },
        "job_ttl_seconds": JOB_TTL_SECONDS,
    }


def normalize_regions(raw: Any, width: int, height: int) -> list[dict[str, int]]:
    if not isinstance(raw, list) or not raw:
        raise ValueError("'regions' must be a non-empty array of {x, y, width, height}")
    if len(raw) > MAX_REGIONS:
        raise ValueError(f"at most {MAX_REGIONS} regions are supported")
    out: list[dict[str, int]] = []
    for i, r in enumerate(raw):
        if not isinstance(r, dict):
            raise ValueError(f"region {i} must be an object")
        try:
            x = round(float(r.get("x")))
            y = round(float(r.get("y")))
            w = round(float(r.get("width", r.get("w"))))
            h = round(float(r.get("height", r.get("h"))))
        except (TypeError, ValueError) as e:
            raise ValueError(f"region {i} needs numeric x, y, width, height") from e
        # Clamp into the frame. delogo needs a 1px border of real pixels to
        # interpolate from, so keep the box strictly inside the picture.
        x = max(1, min(x, width - 3))
        y = max(1, min(y, height - 3))
        w = max(2, min(w, width - x - 1))
        h = max(2, min(h, height - y - 1))
        if w < 2 or h < 2:
            raise ValueError(f"region {i} is too small")
        out.append({"x": x, "y": y, "width": w, "height": h})
    return out


def build_filter(regions: list[dict[str, int]], method: str) -> tuple[str, str]:
    """Return (filter_complex, output_label) for the requested method."""
    parts: list[str] = []
    if method == "delogo":
        chain = ",".join(
            f"delogo=x={r['x']}:y={r['y']}:w={r['width']}:h={r['height']}" for r in regions
        )
        parts.append(f"[0:v]{chain}[rm]")
        last = "rm"
    elif method == "blur":
        last = "0:v"
        for i, r in enumerate(regions):
            radius = max(2, min(r["width"], r["height"]) // 4)
            radius = min(radius, 30)
            parts.append(f"[{last}]split=2[base{i}][src{i}]")
            parts.append(
                f"[src{i}]crop={r['width']}:{r['height']}:{r['x']}:{r['y']},"
                f"boxblur=luma_radius={radius}:luma_power=3:chroma_radius={max(1, radius // 2)}"
                f":chroma_power=3[blur{i}]"
            )
            parts.append(f"[base{i}][blur{i}]overlay={r['x']}:{r['y']}[ov{i}]")
            last = f"ov{i}"
    else:
        raise ValueError(f"unknown method: {method}")
    # libx264 + yuv420p needs even dimensions; browsers need yuv420p.
    parts.append(f"[{last}]scale=trunc(iw/2)*2:trunc(ih/2)*2,format=yuv420p[out]")
    return ";".join(parts), "out"


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------


def _uploads_dir() -> Path:
    d = JOBS_DIR / "uploads"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _jobs_dir() -> Path:
    d = JOBS_DIR / "jobs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _valid_id(value: str) -> bool:
    try:
        return uuid.UUID(value).hex == value
    except (ValueError, AttributeError):
        return False


class UploadStore:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: dict[str, dict[str, Any]] = {}

    def save_stream(self, rfile: Any, length: int, filename: str) -> dict[str, Any]:
        ext = Path(filename).suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            allowed = ", ".join(SUPPORTED_EXTENSIONS)
            raise ValueError(f"unsupported video format '{ext or '?'}' (allowed: {allowed})")
        if length <= 0:
            raise ValueError("empty upload")
        if length > MAX_VIDEO_BYTES:
            raise OverflowError(f"video exceeds the {MAX_VIDEO_BYTES // (1 << 20)} MB upload limit")
        uid = uuid.uuid4().hex
        folder = _uploads_dir() / uid
        folder.mkdir(parents=True)
        dest = folder / f"source{ext}"
        remaining = length
        try:
            with dest.open("wb") as f:
                while remaining > 0:
                    chunk = rfile.read(min(1 << 20, remaining))
                    if not chunk:
                        raise ValueError("upload ended before Content-Length bytes arrived")
                    f.write(chunk)
                    remaining -= len(chunk)
            probe = probe_video(dest)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        item = {
            "id": uid,
            "name": Path(filename.replace("\\", "/")).name[:200],
            "size": length,
            "extension": ext,
            "path": dest,
            "created": time.time(),
            "probe": probe,
        }
        with self._lock:
            self._items[uid] = item
        return item

    def get(self, uid: str) -> dict[str, Any] | None:
        if not _valid_id(uid):
            return None
        with self._lock:
            return self._items.get(uid)

    def delete(self, uid: str) -> bool:
        with self._lock:
            item = self._items.pop(uid, None) if _valid_id(uid) else None
        if item is None:
            return False
        shutil.rmtree(Path(item["path"]).parent, ignore_errors=True)
        return True

    def expire(self, cutoff: float) -> None:
        with self._lock:
            old = [k for k, v in self._items.items() if v["created"] < cutoff]
        for k in old:
            self.delete(k)


def public_upload(item: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in item.items() if k != "path"}


# ---------------------------------------------------------------------------
# Jobs
# ---------------------------------------------------------------------------

_STAGE_WEIGHTS = {"remove_region": 0.9, "strip_metadata": 0.1, "pixel_purify": 0.0}


class Job:
    def __init__(self, upload: dict[str, Any], params: dict[str, Any]) -> None:
        self.id = uuid.uuid4().hex
        self.upload = upload
        self.params = params
        self.status = "queued"  # queued | processing | completed | failed | cancelled
        self.stage: str | None = None
        self.stage_progress: float | None = None
        self.stages: list[dict[str, Any]] = []
        self.error: str | None = None
        self.report: dict[str, Any] = {}
        self.created = time.time()
        self.started: float | None = None
        self.finished: float | None = None
        self.output: Path | None = None
        self.output_size: int | None = None
        self.proc: subprocess.Popen[str] | None = None
        self.cancel_requested = False
        self.lock = threading.Lock()
        self.folder = _jobs_dir() / self.id
        self.folder.mkdir(parents=True)

        self.stages.append(
            {"id": "remove_region", "label": "Removing watermark", "status": "pending"}
        )
        if params["strip_metadata"]:
            self.stages.append(
                {
                    "id": "strip_metadata",
                    "label": "Stripping AI provenance metadata",
                    "status": "pending",
                }
            )
        if params["remove_pixel"]:
            self.stages.append(
                {"id": "pixel_purify", "label": "Pixel purification", "status": "pending"}
            )

    # -- progress helpers ---------------------------------------------------
    def _set_stage(self, stage_id: str, status: str) -> None:
        with self.lock:
            for s in self.stages:
                if s["id"] == stage_id:
                    s["status"] = status
            if status == "running":
                self.stage = stage_id
                self.stage_progress = 0.0

    def progress(self) -> float | None:
        if self.status == "completed":
            return 1.0
        weights = {s["id"]: _STAGE_WEIGHTS.get(s["id"], 0.0) for s in self.stages}
        if "pixel_purify" in weights:
            # Purification dominates when enabled; re-balance.
            weights = {"remove_region": 0.3, "strip_metadata": 0.05, "pixel_purify": 0.65}
            weights = {k: v for k, v in weights.items() if any(s["id"] == k for s in self.stages)}
        total = sum(weights.values()) or 1.0
        done = 0.0
        for s in self.stages:
            w = weights.get(s["id"], 0.0) / total
            if s["status"] == "done":
                done += w
            elif s["status"] == "running":
                if self.stage_progress is None:
                    return None if done == 0 else round(done, 4)
                done += w * self.stage_progress
        return round(min(done, 1.0), 4)

    def to_dict(self) -> dict[str, Any]:
        with self.lock:
            stages = [dict(s) for s in self.stages]
        now = time.time()
        return {
            "ok": True,
            "id": self.id,
            "upload_id": self.upload["id"],
            "status": self.status,
            "stage": self.stage,
            "stage_progress": self.stage_progress,
            "progress": self.progress(),
            "stages": stages,
            "params": self.params,
            "error": self.error,
            "report": self.report,
            "output_size": self.output_size,
            "created": self.created,
            "started": self.started,
            "finished": self.finished,
            "elapsed": round((self.finished or now) - self.started, 2) if self.started else None,
        }


class JobManager:
    def __init__(self, uploads: UploadStore) -> None:
        self.uploads = uploads
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._slots = threading.Semaphore(MAX_CONCURRENT_JOBS)
        self._janitor_started = False

    # -- public API ---------------------------------------------------------
    def create(self, body: dict[str, Any]) -> Job:
        if not (ffmpeg_bin() and ffprobe_bin()):
            raise RuntimeError("ffmpeg/ffprobe are not available on PATH")
        upload_id = body.get("upload_id")
        upload = self.uploads.get(upload_id) if isinstance(upload_id, str) else None
        if upload is None:
            raise LookupError("unknown or expired upload_id; upload the video again")
        probe = upload["probe"]
        method = body.get("method", "delogo")
        if method not in METHODS:
            raise ValueError(f"method must be one of: {', '.join(METHODS)}")
        quality = body.get("quality", "balanced")
        if quality not in QUALITY_PRESETS:
            raise ValueError(f"quality must be one of: {', '.join(QUALITY_PRESETS)}")
        remove_pixel = body.get("remove_pixel") or None
        if remove_pixel not in (None, "ctrlregen", "diffusion"):
            raise ValueError("remove_pixel must be one of: ctrlregen, diffusion")
        if remove_pixel and not options_payload()["pixel_backends"][remove_pixel]:
            raise ValueError(f"pixel backend '{remove_pixel}' is not configured on this server")
        params = {
            "regions": normalize_regions(body.get("regions"), probe["width"], probe["height"]),
            "method": method,
            "quality": quality,
            "strip_metadata": bool(body.get("strip_metadata", True)),
            "keep_non_ai_metadata": bool(body.get("keep_non_ai_metadata", False)),
            "remove_pixel": remove_pixel,
        }
        job = Job(upload, params)
        with self._lock:
            self._jobs[job.id] = job
        threading.Thread(target=self._run, args=(job,), daemon=True, name=f"job-{job.id}").start()
        self._start_janitor()
        return job

    def get(self, job_id: str) -> Job | None:
        if not _valid_id(job_id):
            return None
        with self._lock:
            return self._jobs.get(job_id)

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        job.cancel_requested = True
        proc = job.proc
        if proc is not None and proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.kill()
        if job.status == "queued":
            job.status = "cancelled"
            job.finished = time.time()
        return job

    # -- worker -------------------------------------------------------------
    def _run(self, job: Job) -> None:
        with self._slots:
            if job.cancel_requested:
                job.status = "cancelled"
                job.finished = time.time()
                return
            job.status = "processing"
            job.started = time.time()
            try:
                self._pipeline(job)
                if job.cancel_requested:
                    raise _Cancelled()
                job.status = "completed"
                job.stage = None
            except _Cancelled:
                job.status = "cancelled"
                job.error = "cancelled by user"
                self._fail_running_stage(job, "cancelled")
            except Exception as e:  # surfaced verbatim to the client
                eprint(f"video job {job.id} failed: {e!r}")
                job.status = "failed"
                job.error = str(e) or e.__class__.__name__
                self._fail_running_stage(job, "failed")
            finally:
                job.proc = None
                job.finished = time.time()

    @staticmethod
    def _fail_running_stage(job: Job, status: str) -> None:
        with job.lock:
            for s in job.stages:
                if s["status"] == "running":
                    s["status"] = status

    def _pipeline(self, job: Job) -> None:
        src = Path(job.upload["path"])
        probe = job.upload["probe"]
        region_out = job.folder / "region.mp4"
        final = job.folder / "output.mp4"

        # 1. Visible watermark removal (ffmpeg).
        job._set_stage("remove_region", "running")
        t0 = time.time()
        self._ffmpeg_region(job, src, region_out, probe)
        job.report["remove_region"] = {
            "method": job.params["method"],
            "regions": job.params["regions"],
            "quality": job.params["quality"],
            "seconds": round(time.time() - t0, 2),
            "bytes_out": region_out.stat().st_size,
        }
        job._set_stage("remove_region", "done")
        current = region_out

        # 2. AI provenance metadata strip (existing av_meta.clean_av).
        if job.params["strip_metadata"]:
            if job.cancel_requested:
                raise _Cancelled()
            job._set_stage("strip_metadata", "running")
            job.stage_progress = None
            meta_out = job.folder / "meta.mp4"
            res = clean_av(
                current, meta_out, strip_all_metadata=not job.params["keep_non_ai_metadata"]
            )
            res.pop("input", None)
            res.pop("output", None)
            job.report["strip_metadata"] = res
            current = meta_out
            job._set_stage("strip_metadata", "done")

        # 3. Optional GPU pixel purification (existing clean_video.video_purify).
        if job.params["remove_pixel"]:
            if job.cancel_requested:
                raise _Cancelled()
            job._set_stage("pixel_purify", "running")
            job.stage_progress = None
            pix_out = job.folder / "purified.mp4"
            res = video_purify(current, pix_out, remove_pixel=job.params["remove_pixel"])
            job.report["pixel_purify"] = res
            if not res.get("available"):
                raise RuntimeError(
                    f"pixel purification failed: {res.get('error', 'unknown error')}"
                )
            current = pix_out
            job._set_stage("pixel_purify", "done")

        os.replace(current, final)
        for leftover in job.folder.glob("*.mp4"):
            if leftover != final:
                leftover.unlink(missing_ok=True)
        job.output = final
        job.output_size = final.stat().st_size
        try:
            job.report["output_probe"] = probe_video(final)
        except Exception as e:  # informational only
            job.report["output_probe"] = {"error": str(e)}

    def _ffmpeg_region(self, job: Job, src: Path, dest: Path, probe: dict[str, Any]) -> None:
        ffmpeg = ffmpeg_bin()
        assert ffmpeg
        graph, label = build_filter(job.params["regions"], job.params["method"])
        q = QUALITY_PRESETS[job.params["quality"]]
        args = [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-progress",
            "pipe:1",
            "-nostats",
            "-i",
            str(src),
            "-filter_complex",
            graph,
            "-map",
            f"[{label}]",
            "-map",
            "0:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            q["preset"],
            "-crf",
            str(q["crf"]),
        ]
        if probe.get("audio_codec") == "aac":
            args += ["-c:a", "copy"]
        else:
            args += ["-c:a", "aac", "-b:a", "192k"]
        args += ["-movflags", "+faststart", str(dest)]

        duration = probe.get("duration") or 0.0
        err_path = job.folder / "ffmpeg.log"
        deadline = time.monotonic() + JOB_TIMEOUT_SECONDS
        with err_path.open("w", encoding="utf-8", errors="replace") as err:
            proc = subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=err,
                text=True,
                encoding="utf-8",
                errors="replace",
                creationflags=subprocess_creationflags,
            )
            job.proc = proc
            if job.cancel_requested:
                proc.kill()
            assert proc.stdout is not None
            for line in proc.stdout:
                if time.monotonic() > deadline:
                    proc.kill()
                    break
                key, _, value = line.strip().partition("=")
                if key in ("out_time_us", "out_time_ms") and duration > 0:
                    try:
                        secs = int(value) / 1_000_000
                    except ValueError:
                        continue
                    job.stage_progress = round(max(0.0, min(secs / duration, 0.999)), 4)
                elif key == "progress" and value == "end":
                    job.stage_progress = 1.0
            rc = proc.wait()
        if job.cancel_requested:
            raise _Cancelled()
        if rc != 0 or not dest.exists():
            tail = err_path.read_text(encoding="utf-8", errors="replace").strip()[-800:]
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {tail or 'no error output'}")

    # -- housekeeping -------------------------------------------------------
    def _start_janitor(self) -> None:
        with self._lock:
            if self._janitor_started:
                return
            self._janitor_started = True
        threading.Thread(target=self._janitor, daemon=True, name="video-janitor").start()

    def _janitor(self) -> None:
        while True:
            time.sleep(300)
            cutoff = time.time() - JOB_TTL_SECONDS
            with self._lock:
                old = [j for j in self._jobs.values() if j.finished and j.finished < cutoff]
                for j in old:
                    self._jobs.pop(j.id, None)
            for j in old:
                shutil.rmtree(j.folder, ignore_errors=True)
            self.uploads.expire(cutoff)


class _Cancelled(Exception):
    pass


UPLOADS = UploadStore()
JOBS = JobManager(UPLOADS)
