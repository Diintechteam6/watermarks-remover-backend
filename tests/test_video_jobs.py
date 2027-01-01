"""Tests for the visible-watermark video job API (/video/*, video_jobs.py)."""

from __future__ import annotations

import http.client
import json
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "service" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import server
import video_jobs

HAVE_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


def test_normalize_regions_clamps_into_frame():
    out = video_jobs.normalize_regions(
        [{"x": -20, "y": 0, "width": 5000, "height": 40}], width=640, height=360
    )
    r = out[0]
    assert r["x"] >= 1 and r["y"] >= 1
    assert r["x"] + r["width"] < 640
    assert r["y"] + r["height"] < 360


@pytest.mark.parametrize("bad", [[], None, "x", [{"x": "a", "y": 1, "width": 2, "height": 2}]])
def test_normalize_regions_rejects_bad_input(bad):
    with pytest.raises(ValueError):
        video_jobs.normalize_regions(bad, width=640, height=360)


def test_build_filter_methods():
    regions = [{"x": 10, "y": 10, "width": 50, "height": 20}]
    graph, label = video_jobs.build_filter(regions, "delogo")
    assert "delogo=x=10:y=10:w=50:h=20" in graph and label == "out"
    graph, _ = video_jobs.build_filter(regions, "blur")
    assert "crop=50:20:10:10" in graph and "overlay=10:10" in graph
    with pytest.raises(ValueError):
        video_jobs.build_filter(regions, "nope")


@pytest.fixture
def conn(tmp_path, monkeypatch):
    monkeypatch.setattr(video_jobs, "JOBS_DIR", tmp_path)
    httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield httpd.server_address[1]
    httpd.shutdown()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request(method, path, body=body, headers=headers or {})
    r = c.getresponse()
    data = r.read()
    out = (r.status, dict(r.getheaders()), data)
    c.close()
    return out


def test_options_and_cors(conn):
    status, headers, data = _req(
        conn, "GET", "/video/options", headers={"Origin": "http://localhost:5173"}
    )
    body = json.loads(data)
    assert status == 200 and body["ok"]
    assert {m["id"] for m in body["methods"]} == {"delogo", "blur"}
    assert headers.get("Access-Control-Allow-Origin") == "http://localhost:5173"
    status, headers, _ = _req(
        conn, "OPTIONS", "/video/upload", headers={"Origin": "http://localhost:5173"}
    )
    assert status == 204 and "X-File-Name" in headers["Access-Control-Allow-Headers"]


def test_openapi_lists_video_paths(conn):
    _, _, data = _req(conn, "GET", "/openapi.json")
    paths = json.loads(data)["paths"]
    for p in ("/video/options", "/video/upload", "/video/jobs", "/video/jobs/{job_id}/output"):
        assert p in paths


def test_upload_rejects_unsupported_extension(conn):
    status, _, data = _req(conn, "POST", "/video/upload", b"abc", {"X-File-Name": "a.exe"})
    assert status == 400 and "unsupported" in json.loads(data)["error"]


def test_unknown_job_is_404(conn):
    status, _, _ = _req(conn, "GET", "/video/jobs/" + "0" * 32)
    assert status == 404


@pytest.mark.skipif(not HAVE_FFMPEG, reason="ffmpeg/ffprobe not on PATH")
def test_full_job_roundtrip(conn, tmp_path):
    src = tmp_path / "in.mp4"
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg
    subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=size=320x240:rate=10:duration=2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(src),
        ],
        check=True,
    )
    status, _, data = _req(
        conn, "POST", "/video/upload", src.read_bytes(), {"X-File-Name": "in.mp4"}
    )
    assert status == 201, data
    upload = json.loads(data)["upload"]
    assert upload["probe"]["width"] == 320

    payload = {
        "upload_id": upload["id"],
        "regions": [{"x": 200, "y": 10, "width": 100, "height": 40}],
        "quality": "fast",
    }
    status, _, data = _req(
        conn,
        "POST",
        "/video/jobs",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    assert status == 202
    job_id = json.loads(data)["id"]
    deadline = time.time() + 60
    while time.time() < deadline:
        job = json.loads(_req(conn, "GET", f"/video/jobs/{job_id}")[2])
        if job["status"] in ("completed", "failed"):
            break
        time.sleep(0.2)
    assert job["status"] == "completed", job.get("error")
    assert job["progress"] == 1.0
    assert "strip_metadata" in job["report"]

    status, headers, data = _req(
        conn, "GET", f"/video/jobs/{job_id}/output", headers={"Range": "bytes=0-15"}
    )
    assert status == 206 and data[4:8] == b"ftyp"
    assert headers["Content-Range"].startswith("bytes 0-15/")
