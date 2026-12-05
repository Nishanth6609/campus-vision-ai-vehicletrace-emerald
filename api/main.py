"""Local VehicleTrace API for the campus vehicle-tracking proof of concept."""

from __future__ import annotations

import base64
import hmac
import json
import os
import re
import urllib.error
import urllib.request
import sqlite3
import threading
import tempfile
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from ultralytics import YOLO

APP_DIR = Path(__file__).resolve().parent
load_dotenv(APP_DIR.parent / ".env")
MODEL_NAME = os.getenv("YOLO_MODEL", "yolo26n.pt")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_MB", "200")) * 1024 * 1024
MAX_FRAMES = int(os.getenv("MAX_VIDEO_FRAMES", "5400"))
ALLOWED_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
VEHICLE_CLASSES = {2, 3, 5, 7}  # COCO: car, motorcycle, bus, truck
DATABASE_PATH = Path(os.getenv("VEHICLETRACE_DB", str(APP_DIR / "vehicletrace.db")))
OUTPUT_DIR = Path(tempfile.gettempdir()) / "vehicletrace-outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
DATABASE_PATH.parent.mkdir(parents=True, exist_ok=True)
video_analysis_lock = threading.Lock()

app = FastAPI(title="VehicleTrace AI API", version="0.2.0")


def key_matches(header: str) -> bool:
    expected = os.getenv("API_ACCESS_TOKEN", "").strip()
    return not expected or hmac.compare_digest(header.encode(), f"Bearer {expected}".encode())


@app.middleware("http")
async def optional_api_key(request, call_next):
    """Require a shared bearer key when API_ACCESS_TOKEN is configured."""
    if request.method != "OPTIONS" and request.url.path != "/api/health":
        if not key_matches(request.headers.get("authorization", "")):
            return JSONResponse({"detail": "A valid API key is required."}, status_code=401)
    return await call_next(request)


# Added after the key check so CORS wraps it: browsers can then read 401 replies.
origins = [origin.strip().rstrip("/") for origin in os.getenv("CORS_ORIGINS", "*").split(",") if origin.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["*"],
)

model: YOLO | None = None
live_sessions: dict[str, dict[str, Any]] = {}
live_sessions_lock = threading.Lock()
inference_lock = threading.Lock()
LIVE_IDLE_SECONDS = max(15, int(os.getenv("LIVE_IDLE_SECONDS", "45")))


def drop_idle_sessions() -> None:
    """Free abandoned sessions (closed tab, lost network). Call with live_sessions_lock held."""
    now = time.monotonic()
    for key, item in list(live_sessions.items()):
        if not item["lock"].locked() and now - item["last_active"] > LIVE_IDLE_SECONDS:
            del live_sessions[key]


def db_connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database() -> None:
    with db_connect() as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS vehicle_tracks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                job_id TEXT NOT NULL,
                camera_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                track_id INTEGER NOT NULL,
                vehicle_type TEXT NOT NULL,
                colour TEXT NOT NULL,
                first_seen TEXT NOT NULL,
                last_seen TEXT NOT NULL,
                first_seconds REAL NOT NULL,
                last_seconds REAL NOT NULL,
                frames_seen INTEGER NOT NULL,
                average_confidence REAL NOT NULL,
                best_crop BLOB,
                created_at TEXT NOT NULL,
                UNIQUE(job_id, track_id)
            )"""
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_vehicle_tracks_search "
            "ON vehicle_tracks(vehicle_type, colour, camera_id, last_seen)"
        )


initialize_database()


def get_model() -> YOLO:
    global model
    if model is None:
        model = YOLO(MODEL_NAME)
    return model


def parse_clip_start(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Clip start time must be a valid date and time.") from exc


def display_time(seconds: float, clip_start: datetime | None) -> str:
    if clip_start is not None:
        return (clip_start + timedelta(seconds=seconds)).isoformat(timespec="seconds")
    total = max(0, int(seconds))
    hours, remainder = divmod(total, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02}:{minutes:02}:{secs:02}"


def estimate_colour(crop: Any) -> str:
    """Estimate dominant vehicle paint from a body-focused ROI, suppressing glass, tyres and glare."""
    if crop is None or getattr(crop, "size", 0) == 0:
        return "unknown"
    height, width = crop.shape[:2]
    if height < 6 or width < 6:
        return "unknown"

    # The upper and lower edges of a detector box often contain glass, road and tyres.
    # A central, slightly lower body sample is more representative of paint.
    x1, x2 = int(width * 0.14), max(int(width * 0.86), 1)
    y1, y2 = int(height * 0.22), max(int(height * 0.78), 1)
    region = crop[y1:y2, x1:x2]
    if region.size == 0:
        region = crop

    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    lab = cv2.cvtColor(region, cv2.COLOR_BGR2LAB)
    h, saturation, value = cv2.split(hsv)
    lightness = lab[:, :, 0].astype(np.float32)

    # Remove deep shadows and clipped highlights before estimating paint colour.
    valid = (value >= 28) & (value <= 250)
    if int(valid.sum()) < max(16, int(valid.size * 0.06)):
        valid = np.ones(value.shape, dtype=bool)
    if int(valid.sum()) < 9:
        return "unknown"

    median_l = float(np.median(lightness[valid]))
    median_s = float(np.median(saturation[valid]))
    chromatic = valid & (saturation >= 42) & (value >= 38) & (value <= 248)
    chroma_ratio = float(chromatic.sum()) / max(1, int(valid.sum()))

    # Neutral paint classification uses LAB lightness, less sensitive than HSV value
    # to small changes in exposure and camera white balance.
    if chroma_ratio < 0.13 or median_s < 34:
        if median_l < 58:
            return "black"
        if median_l > 210:
            return "white"
        return "silver / gray"

    # Saturation-weighted circular hue histogram gives vivid paint more influence
    # and smooths the 0/179 red boundary without splitting red into two peaks.
    hue_values = h[chromatic].astype(np.int32)
    hue_weights = saturation[chromatic].astype(np.float32)
    histogram = np.bincount(hue_values, weights=hue_weights, minlength=180)
    smoothed = sum(np.roll(histogram, shift) for shift in range(-4, 5))
    peak = int(np.argmax(smoothed))
    if peak < 8 or peak >= 172:
        return "red"
    if peak < 20:
        return "orange"
    if peak < 34:
        return "yellow"
    if peak < 86:
        return "green"
    if peak < 132:
        return "blue"
    return "purple"


def update_track_colour(record: dict[str, Any], crop: Any) -> str:
    """Use temporal consensus with hysteresis to prevent frame-to-frame colour flicker."""
    observed = estimate_colour(crop)
    if observed == "unknown":
        return record.get("colour", "unknown")
    votes = record.setdefault("colour_votes", [])
    votes.append(observed)
    del votes[:-45]

    from collections import Counter
    counts = Counter(votes)
    ranked = counts.most_common()
    winner, count = ranked[0]
    runner_up = ranked[1][1] if len(ranked) > 1 else 0
    # Require at least three matching observations and a lead over the next colour.
    if count >= 3 and count >= max(3, int(len(votes) * 0.30)) and count > runner_up:
        record["colour"] = winner
    elif record.get("colour", "unknown") == "unknown" and len(votes) < 3:
        record["colour"] = observed
    return record.get("colour", observed)

def encode_crop(crop: Any) -> bytes | None:
    if crop is None or crop.size == 0:
        return None
    height, width = crop.shape[:2]
    scale = min(1.0, 480 / max(width, height))
    if scale < 1:
        crop = cv2.resize(crop, (max(1, int(width * scale)), max(1, int(height * scale))))
    ok, encoded = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
    return encoded.tobytes() if ok else None


def crop_data_url(value: bytes | None) -> str | None:
    if not value:
        return None
    return "data:image/jpeg;base64," + base64.b64encode(value).decode("ascii")


def cleanup_old_outputs() -> None:
    cutoff = datetime.now().timestamp() - 6 * 60 * 60
    for output in OUTPUT_DIR.glob("*.mp4"):
        try:
            if output.stat().st_mtime < cutoff:
                output.unlink(missing_ok=True)
        except OSError:
            continue


def serialize_track(row: sqlite3.Row) -> dict[str, Any]:
    item = dict(row)
    crop = item.pop("best_crop", None)
    item["evidence_crop"] = crop_data_url(crop)
    item["average_confidence"] = round(float(item["average_confidence"]), 3)
    return item


@app.get("/api/health")
def health(request: Request) -> dict[str, Any]:
    return {
        "auth_required": bool(os.getenv("API_ACCESS_TOKEN", "").strip()),
        "auth_ok": key_matches(request.headers.get("authorization", "")),
        "status": "ready",
        "project": "VehicleTrace AI",
        "model": MODEL_NAME,
        "tracker": "ByteTrack",
        "vehicle_classes": ["car", "motorcycle", "bus", "truck"],
        "model_loaded": model is not None or bool(live_sessions),
    }


@app.post("/api/live/sessions")
def create_live_session(camera_id: str = Form("Browser camera")) -> dict[str, Any]:
    """Start one browser-camera tracking session with an isolated ByteTrack state."""
    camera_id = camera_id.strip()[:80] or "Browser camera"
    with live_sessions_lock:
        drop_idle_sessions()
        if live_sessions:
            raise HTTPException(status_code=409, detail="A live camera session is already running on this API. Stop it before starting another.")
        session_id = str(uuid.uuid4())
        try:
            session_model = YOLO(MODEL_NAME)
        except Exception as exc:
            raise HTTPException(status_code=503, detail=f"Could not load the YOLO model: {exc}") from exc
        started_at = datetime.now().astimezone()
        live_sessions[session_id] = {
            "model": session_model,
            "camera_id": camera_id,
            "started_at": started_at,
            "started_monotonic": time.monotonic(),
            "tracks": {},
            "lock": threading.Lock(),
            "last_active": time.monotonic(),
        }
    return {
        "session_id": session_id,
        "camera_id": camera_id,
        "started_at": started_at.isoformat(timespec="seconds"),
        "tracker": "ByteTrack",
        "message": "Live session started. Track IDs are temporary and local to this session.",
    }


@app.post("/api/live/sessions/{session_id}/frame")
def analyze_live_frame(session_id: str, frame: UploadFile = File(...)) -> dict[str, Any]:
    """Analyze one JPEG frame from the browser camera and update live sightings."""
    try:
        session_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Live camera session not found.") from exc
    with live_sessions_lock:
        session = live_sessions.get(session_id)
        if session is not None:
            session["last_active"] = time.monotonic()
    if session is None:
        raise HTTPException(status_code=404, detail="Live camera session has ended.")

    try:
        payload = frame.file.read(3 * 1024 * 1024 + 1)
        if len(payload) > 3 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="Live camera frame is too large.")
        image = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise HTTPException(status_code=415, detail="The live camera sent an unsupported frame.")

        height, width = image.shape[:2]
        elapsed = max(0.0, time.monotonic() - session["started_monotonic"])
        now = datetime.now().astimezone()
        detections: list[dict[str, Any]] = []
        with session["lock"], inference_lock:
            result = session["model"].track(
                image,
                persist=True,
                tracker="bytetrack.yaml",
                classes=sorted(VEHICLE_CLASSES),
                verbose=False,
            )[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                for track_id, xyxy, confidence, class_id in zip(ids, coords, confidences, class_ids):
                    x1, y1, x2, y2 = [int(value) for value in xyxy]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    vehicle_type = str(session["model"].names.get(class_id, f"vehicle {class_id}"))
                    current: dict[str, Any] = {
                        "track_id": int(track_id) if track_id is not None else None,
                        "vehicle_type": vehicle_type,
                        "confidence": round(float(confidence), 3),
                        "bbox": [x1, y1, x2, y2],
                    }
                    if track_id is not None:
                        track_id = int(track_id)
                        record = session["tracks"].setdefault(
                            track_id,
                            {
                                "vehicle_type": vehicle_type,
                                "colour": "unknown",
                                "colour_votes": [],
                                "first_seconds": elapsed,
                                "last_seconds": elapsed,
                                "frames_seen": 0,
                                "confidence_sum": 0.0,
                                "best_area": 0,
                                "best_crop": None,
                            },
                        )
                        record["last_seconds"] = elapsed
                        record["frames_seen"] += 1
                        record["confidence_sum"] += float(confidence)
                        crop = image[y1:y2, x1:x2]
                        area = max(0, x2 - x1) * max(0, y2 - y1)
                        # Sample every observed frame for temporal colour consensus.
                        update_track_colour(record, crop)
                        if area > record["best_area"]:
                            encoded_crop = encode_crop(crop)
                            if encoded_crop:
                                record["best_area"] = area
                                record["best_crop"] = encoded_crop
                        current["colour"] = record["colour"]
                    detections.append(current)

            response_tracks: list[dict[str, Any]] = []
            with db_connect() as connection:
                for track_id, record in sorted(session["tracks"].items()):
                    first_seen = (session["started_at"] + timedelta(seconds=record["first_seconds"])).isoformat(timespec="seconds")
                    last_seen = (session["started_at"] + timedelta(seconds=record["last_seconds"])).isoformat(timespec="seconds")
                    average_confidence = record["confidence_sum"] / max(1, record["frames_seen"])
                    connection.execute(
                        """INSERT OR REPLACE INTO vehicle_tracks
                        (job_id, camera_id, filename, track_id, vehicle_type, colour,
                         first_seen, last_seen, first_seconds, last_seconds, frames_seen,
                         average_confidence, best_crop, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            session_id, session["camera_id"], "Live browser camera", track_id,
                            record["vehicle_type"], record["colour"], first_seen, last_seen,
                            record["first_seconds"], record["last_seconds"], record["frames_seen"],
                            average_confidence, record["best_crop"],
                            session["started_at"].isoformat(timespec="seconds"),
                        ),
                    )
                    response_tracks.append(
                        {
                            "track_id": track_id,
                            "camera_id": session["camera_id"],
                            "vehicle_type": record["vehicle_type"],
                            "colour": record["colour"],
                            "first_seen": first_seen,
                            "last_seen": last_seen,
                            "first_seconds": round(record["first_seconds"], 1),
                            "last_seconds": round(record["last_seconds"], 1),
                            "frames_seen": record["frames_seen"],
                            "average_confidence": round(average_confidence, 3),
                            "evidence_crop": crop_data_url(record["best_crop"]),
                        }
                    )
        session["last_active"] = time.monotonic()
        return {
            "session_id": session_id,
            "camera_id": session["camera_id"],
            "frame_width": width,
            "frame_height": height,
            "detections": detections,
            "tracks": response_tracks,
        }
    finally:
        frame.file.close()


@app.delete("/api/live/sessions/{session_id}")
def stop_live_session(session_id: str) -> dict[str, Any]:
    try:
        session_id = str(uuid.UUID(session_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Live camera session not found.") from exc
    with live_sessions_lock:
        session = live_sessions.pop(session_id, None)
    if session is None:
        return {"stopped": True, "tracks_saved": 0}
    return {"stopped": True, "tracks_saved": len(session["tracks"]), "camera_id": session["camera_id"]}


@app.post("/api/analyze")
def analyze_video(
    file: UploadFile = File(...),
    camera_id: str = Form("CAM-01"),
    clip_start_time: str | None = Form(None),
    confidence_threshold: float = Form(0.25),
) -> dict[str, Any]:
    """Detect COCO vehicle classes and track them within one uploaded clip."""
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail="Upload an MP4, MOV, AVI, MKV, WEBM, or M4V video.")
    camera_id = camera_id.strip()[:80] or "Unspecified camera"
    if not 0.05 <= confidence_threshold <= 0.95:
        raise HTTPException(status_code=422, detail="Detection threshold must be between 0.05 and 0.95.")
    clip_start = parse_clip_start(clip_start_time)

    job_id = str(uuid.uuid4())
    temp_path: Path | None = None
    output_path = OUTPUT_DIR / f"{job_id}.mp4"
    capture: cv2.VideoCapture | None = None
    writer: cv2.VideoWriter | None = None
    video_lock_acquired = False
    video_width = 0
    video_height = 0
    try:
        with tempfile.NamedTemporaryFile(prefix="vehicletrace-", suffix=suffix, delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            total_bytes = 0
            while chunk := file.file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
                temp_file.write(chunk)

        capture = cv2.VideoCapture(str(temp_path))
        if not capture.isOpened():
            raise HTTPException(status_code=422, detail="OpenCV could not read this video file.")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0 or fps > 120:
            fps = 25.0
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if frame_count > MAX_FRAMES:
            raise HTTPException(status_code=413, detail=f"Video has {frame_count} frames; the limit is {MAX_FRAMES}.")

        # ByteTrack state belongs to one clip. Serialize clips using the shared
        # model so simultaneous uploads cannot mix their temporary track IDs.
        video_analysis_lock.acquire()
        video_lock_acquired = True
        tracker_model = get_model()
        # Each request gets a new tracker state. IDs must never carry over between clips.
        if tracker_model.predictor is not None:
            tracker_model.predictor.trackers = None
        track_records: dict[int, dict[str, Any]] = {}
        processed_frames = 0

        while True:
            ok, frame = capture.read()
            if not ok:
                break
            processed_frames += 1
            if processed_frames > MAX_FRAMES:
                raise HTTPException(status_code=413, detail=f"Video exceeds the {MAX_FRAMES}-frame processing limit.")
            if writer is None:
                height, width = frame.shape[:2]
                video_width, video_height = width, height
                writer = cv2.VideoWriter(
                    str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
                )
                if not writer.isOpened():
                    raise HTTPException(status_code=500, detail="OpenCV could not create the annotated MP4 output.")

            with inference_lock:
                result = tracker_model.track(
                    frame,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=sorted(VEHICLE_CLASSES),
                    conf=confidence_threshold,
                    verbose=False,
                )[0]
            boxes = result.boxes
            if boxes is not None and len(boxes):
                coords = boxes.xyxy.cpu().tolist()
                confidences = boxes.conf.cpu().tolist()
                class_ids = boxes.cls.int().cpu().tolist()
                ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
                for track_id, xyxy, confidence, class_id in zip(ids, coords, confidences, class_ids):
                    x1, y1, x2, y2 = [int(value) for value in xyxy]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(frame.shape[1], x2), min(frame.shape[0], y2)
                    label = str(tracker_model.names.get(class_id, f"vehicle {class_id}"))
                    color = (58, 173, 112)
                    if track_id is not None:
                        relative_seconds = max(0.0, (processed_frames - 1) / fps)
                        record = track_records.setdefault(
                            int(track_id),
                            {
                                "vehicle_type": label,
                                "colour": "unknown",
                                "colour_votes": [],
                                "first_seconds": relative_seconds,
                                "last_seconds": relative_seconds,
                                "frames_seen": 0,
                                "confidence_sum": 0.0,
                                "best_area": 0,
                                "best_crop": None,
                            },
                        )
                        record["last_seconds"] = relative_seconds
                        record["frames_seen"] += 1
                        record["confidence_sum"] += float(confidence)
                        vehicle_crop = frame[y1:y2, x1:x2]
                        area = max(0, x2 - x1) * max(0, y2 - y1)
                        # Update colour from every tracked frame; keep the best crop separately.
                        update_track_colour(record, vehicle_crop)
                        if area > record["best_area"]:
                            encoded_crop = encode_crop(vehicle_crop)
                            if encoded_crop:
                                record["best_area"] = area
                                record["best_crop"] = encoded_crop
                    id_text = f" #{int(track_id)}" if track_id is not None else ""
                    display = f"{label}{id_text} {float(confidence):.2f}"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                    cv2.putText(frame, display, (x1, max(18, y1 - 7)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            writer.write(frame)

        if processed_frames == 0 or writer is None:
            raise HTTPException(status_code=422, detail="The uploaded video contains no readable frames.")

        capture.release()
        capture = None
        writer.release()
        writer = None

        original_filename = Path(file.filename or "video").name
        created_at = datetime.now().astimezone().isoformat(timespec="seconds")
        tracks: list[dict[str, Any]] = []
        with db_connect() as connection:
            for track_id, record in sorted(track_records.items()):
                first_seen = display_time(record["first_seconds"], clip_start)
                last_seen = display_time(record["last_seconds"], clip_start)
                average_confidence = record["confidence_sum"] / max(1, record["frames_seen"])
                connection.execute(
                    """INSERT OR REPLACE INTO vehicle_tracks
                    (job_id, camera_id, filename, track_id, vehicle_type, colour,
                     first_seen, last_seen, first_seconds, last_seconds, frames_seen,
                     average_confidence, best_crop, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        job_id, camera_id, original_filename, track_id,
                        record["vehicle_type"], record["colour"], first_seen, last_seen,
                        record["first_seconds"], record["last_seconds"], record["frames_seen"],
                        average_confidence, record["best_crop"], created_at,
                    ),
                )
                tracks.append(
                    {
                        "track_id": track_id,
                        "camera_id": camera_id,
                        "vehicle_type": record["vehicle_type"],
                        "colour": record["colour"],
                        "first_seen": first_seen,
                        "last_seen": last_seen,
                        "first_seconds": round(record["first_seconds"], 2),
                        "last_seconds": round(record["last_seconds"], 2),
                        "frames_seen": record["frames_seen"],
                        "observed_span_seconds": round(max(0.0, record["last_seconds"] - record["first_seconds"]), 2),
                        "average_confidence": round(average_confidence, 3),
                        "evidence_crop": crop_data_url(record["best_crop"]),
                    }
                )

        cleanup_old_outputs()
        return {
            "job_id": job_id,
            "filename": original_filename,
            "camera_id": camera_id,
            "model": MODEL_NAME,
            "tracker": "ByteTrack",
            "class_filter": ["car", "motorcycle", "bus", "truck"],
            "video_fps": round(fps, 2),
            "video_width": video_width,
            "video_height": video_height,
            "video_duration_seconds": round(processed_frames / fps, 3),
            "confidence_threshold": confidence_threshold,
            "frames_processed": processed_frames,
            "unique_clip_tracks": len(tracks),
            "annotated_video_url": f"/api/jobs/{job_id}/video",
            "tracks": tracks,
            "privacy_note": "Vehicle IDs apply only within this uploaded clip. License plates are not read, and no cross-camera identity match is claimed.",
        }
    except Exception:
        # Release OpenCV's writer before removing its output. Windows keeps
        # the MP4 locked until release(), which otherwise masks the real error.
        if capture is not None:
            capture.release()
            capture = None
        if writer is not None:
            writer.release()
            writer = None
        output_path.unlink(missing_ok=True)
        raise
    finally:
        if capture is not None:
            capture.release()
        if writer is not None:
            writer.release()
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        file.file.close()
        if video_lock_acquired:
            video_analysis_lock.release()


@app.get("/api/jobs/{job_id}/video")
def annotated_video(job_id: str) -> FileResponse:
    try:
        safe_job_id = str(uuid.UUID(job_id))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Annotated clip not found.") from exc
    path = OUTPUT_DIR / f"{safe_job_id}.mp4"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Annotated clip has expired or was not found.")
    return FileResponse(path, media_type="video/mp4", filename=f"vehicletrace-{safe_job_id}.mp4")


@app.get("/api/tracks")
def search_tracks(
    vehicle_type: str | None = Query(None, max_length=30),
    colour: str | None = Query(None, max_length=30),
    camera_id: str | None = Query(None, max_length=80),
    after_seconds: float | None = Query(None, ge=0),
    before_seconds: float | None = Query(None, ge=0),
    job_id: str | None = Query(None, max_length=36),
) -> dict[str, Any]:
    """Search indexed sightings by broad vehicle attributes and clip time."""
    clauses: list[str] = []
    values: list[Any] = []
    for column, value in (("vehicle_type", vehicle_type), ("colour", colour), ("camera_id", camera_id)):
        if value:
            clauses.append(f"lower({column}) LIKE ?")
            values.append(f"%{value.strip().lower()}%")
    if after_seconds is not None:
        clauses.append("last_seconds >= ?")
        values.append(after_seconds)
    if before_seconds is not None:
        clauses.append("first_seconds <= ?")
        values.append(before_seconds)
    if job_id:
        try:
            values.append(str(uuid.UUID(job_id)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Clip ID is not valid.") from exc
        clauses.append("job_id = ?")

    query = "SELECT * FROM vehicle_tracks"
    if clauses:
        query += " WHERE " + " AND ".join(clauses)
    query += " ORDER BY created_at DESC, first_seconds ASC LIMIT 100"
    with db_connect() as connection:
        rows = connection.execute(query, values).fetchall()
    return {"count": len(rows), "tracks": [serialize_track(row) for row in rows]}


def _rule_based_vehicle_query(text: str) -> dict[str, Any]:
    """Small safe fallback parser used when neither AI provider is reachable."""
    q = text.lower()
    result: dict[str, Any] = {}
    for colour in ("silver / gray", "silver", "grey", "gray", "white", "black", "red", "orange", "yellow", "green", "blue", "purple"):
        if colour in q:
            result["colour"] = "silver / gray" if colour in ("silver", "grey", "gray", "silver / gray") else colour
            break
    for kind, words in {
        "car": ("car", "sedan", "suv", "hatchback", "jeep"),
        "motorcycle": ("motorcycle", "motorbike", "bike", "scooter"),
        "bus": ("bus", "coach"),
        "truck": ("truck", "lorry", "pickup"),
    }.items():
        if any(re.search(r"\b" + re.escape(word) + r"\b", q) for word in words):
            result["vehicle_type"] = kind
            break
    camera = re.search(r"(?:camera|cam)\s*[-#]?\s*([a-z0-9_-]+)", q)
    if camera:
        result["camera_id"] = camera.group(1)
    for gate in ("north gate", "south gate", "main entrance", "parking area", "parking", "library", "hostel"):
        if gate in q:
            result["camera_id"] = gate
            break
    return result


def _ask_vehicle_ai(prompt: str) -> tuple[dict[str, Any], str]:
    """Automatic routing: local Ollama first, then Gemini, without exposing credentials."""
    ollama_url = os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/")
    ollama_model = os.getenv("OLLAMA_MODEL", "qwen2.5:3b")
    try:
        payload = json.dumps({
            "model": ollama_model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0}
        }).encode()
        request = urllib.request.Request(ollama_url + "/api/chat", data=payload,
                                        headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=2.5) as response:
            body = json.loads(response.read().decode())
        content = body.get("message", {}).get("content", "")
        parsed = _extract_filter_json(content)
        if parsed is not None:
            return parsed, "ollama"
    except Exception:
        pass

    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key:
        try:
            model_name = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
            payload = json.dumps({
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"}
            }).encode()
            request = urllib.request.Request(
                url, data=payload,
                headers={"Content-Type": "application/json", "x-goog-api-key": api_key}
            )
            with urllib.request.urlopen(request, timeout=12) as response:
                body = json.loads(response.read().decode())
            content = body["candidates"][0]["content"]["parts"][0]["text"]
            parsed = _extract_filter_json(content)
            if parsed is not None:
                return parsed, "gemini"
        except Exception:
            pass
    return {}, "rules"


def _extract_filter_json(content: str) -> dict[str, Any] | None:
    try:
        match = re.search(r"\{.*\}", content, re.S)
        data = json.loads(match.group(0) if match else content)
        allowed = {"vehicle_type", "colour", "camera_id"}
        result = {key: str(value).strip() for key, value in data.items()
                  if key in allowed and isinstance(value, (str, int, float)) and str(value).strip()}
        if "vehicle_type" in result and result["vehicle_type"].lower() not in {"car", "motorcycle", "bus", "truck"}:
            result.pop("vehicle_type")
        if "colour" in result and result["colour"].lower() not in {"white", "silver / gray", "black", "red", "orange", "yellow", "green", "blue", "purple", "unknown"}:
            result.pop("colour")
        if "camera_id" in result:
            result["camera_id"] = result["camera_id"][:80]
        return result
    except Exception:
        return None


@app.get("/api/ai/status")
def ai_status() -> dict[str, Any]:
    """Report provider availability without revealing API keys."""
    local_ready = False
    try:
        request = urllib.request.Request(os.getenv("OLLAMA_BASE_URL", os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")).rstrip("/") + "/api/tags")
        with urllib.request.urlopen(request, timeout=1.5):
            local_ready = True
    except Exception:
        pass
    return {
        "mode": "automatic",
        "local_ollama_available": local_ready,
        "gemini_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "preferred_provider": "ollama" if local_ready else ("gemini" if os.getenv("GEMINI_API_KEY", "").strip() else "rules")
    }


@app.post("/api/search/natural")
async def natural_language_search(request: Request) -> dict[str, Any]:
    """Translate plain-English vehicle requests into safe indexed filters."""
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Send a JSON search request.") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Search body must be a JSON object.")
    question = str(body.get("query", "")).strip()[:500]
    if not question:
        raise HTTPException(status_code=422, detail="Enter a vehicle description to search.")
    prompt = (
        "Convert this campus vehicle-sighting request into JSON database filters. "
        "Return ONLY JSON with optional string keys vehicle_type (car, motorcycle, bus, truck), "
        "colour (white, silver / gray, black, red, orange, yellow, green, blue, purple), "
        "camera_id (a camera/zone explicitly mentioned). Never invent a filter. "
        "Ignore times, dates and unsupported visual details rather than guessing. "
        "Use synonyms: SUV/sedan/car=car; bike/scooter=motorcycle; grey/silver=silver / gray. "
        f"Request: {question!r}"
    )
    ai_filters, provider = _ask_vehicle_ai(prompt)
    filters = ai_filters or _rule_based_vehicle_query(question)
    clauses: list[str] = []
    values: list[Any] = []
    for column in ("vehicle_type", "colour", "camera_id"):
        value = filters.get(column)
        if value:
            clauses.append(f"lower({column}) LIKE ?")
            values.append(f"%{value.lower()}%")
    sql = "SELECT * FROM vehicle_tracks"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY created_at DESC, first_seconds ASC LIMIT 100"
    with db_connect() as connection:
        rows = connection.execute(sql, values).fetchall()
    return {
        "query": question,
        "provider": provider,
        "filters": filters,
        "count": len(rows),
        "tracks": [serialize_track(row) for row in rows],
        "note": "Search matches recorded sightings only; unsupported time or appearance details are not guessed."
    }

