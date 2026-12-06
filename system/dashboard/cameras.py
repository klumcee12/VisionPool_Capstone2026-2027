"""Live detection on the cameras administrators add under Cameras.

Each enabled camera (a video file, webcam index or RTSP/HTTP stream) gets one
background worker, shared by every open dashboard tab, with two threads:

* the player reads the source (video files at real-time speed, looping), draws the
  latest detection boxes onto each frame and publishes it as a JPEG for the MJPEG stream;
* the detector runs the trained YOLOv8 model on the newest frame through the shared
  DetectionPipeline (per-person tracking, staff filter, two-arm wristband check) and
  records each new violation with a screenshot.

Outside the operating hours set under Settings the detector sleeps, no violation is
recorded, and the feed shows a "pool closed" banner.

YOLO is slower than the video on a CPU, so detection runs on whichever frame is newest;
the boxes trail the picture by one inference (~0.1-0.3 s). A worker stops itself once
nobody has watched its feed for IDLE_STOP_SEC seconds.
"""

import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from django.conf import settings
from django.db import close_old_connections, connection

from detection.run_detection import (
    MODEL_PATH,
    VIOLATION_LABELS,
    DetectionPipeline,
    draw_closed_banner,
    draw_overlays,
    load_pose_model,
)

FRAME_WIDTH = 1280      # frames are downscaled to this width for detection and streaming
JPEG_QUALITY = 80
MAX_STREAM_FPS = 15     # cap on frames published per second per camera
IDLE_STOP_SEC = 30
RECONNECT_SEC = 5       # live sources: wait this long before reopening a lost stream
SETTINGS_REFRESH_SEC = 15
SCREENSHOT_DIR = Path(settings.MEDIA_ROOT) / 'demo_detections'


def _resize(frame):
    height, width = frame.shape[:2]
    if width <= FRAME_WIDTH:
        return frame
    return cv2.resize(frame, (FRAME_WIDTH, int(height * FRAME_WIDTH / width)),
                      interpolation=cv2.INTER_AREA)


def _placeholder(text):
    frame = np.full((360, 640, 3), (35, 23, 15), dtype=np.uint8)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.6, 1)
    cv2.putText(frame, text, ((640 - tw) // 2, 185), cv2.FONT_HERSHEY_DUPLEX, 0.6,
                (180, 180, 180), 1, cv2.LINE_AA)
    return cv2.imencode('.jpg', frame)[1].tobytes()


def _resolve_model_path():
    path = Path(MODEL_PATH)
    return path if path.is_absolute() else Path(settings.BASE_DIR) / path


class CameraWorker:
    def __init__(self, pk, code, source, is_file):
        self.pk = pk
        self.camera_id = code
        self.source = source
        self.is_file = is_file
        self._cond = threading.Condition()
        self._generation = 0      # bumped on each start so stale threads exit
        self._running = False
        self._retired = False     # camera edited/removed: never restart
        self._last_viewed = 0.0
        self._frame = None        # newest downscaled frame, for the detector
        self._frame_seq = 0
        self._jpeg = None         # newest annotated JPEG, for viewers
        self._jpeg_seq = 0
        self._overlays = []
        self._closed = False      # outside operating hours

    def _alive(self, generation):
        return self._running and self._generation == generation and not self._retired

    def ensure_running(self):
        with self._cond:
            self._last_viewed = time.monotonic()
            if self._running or self._retired:
                return
            self._running = True
            self._generation += 1
            generation = self._generation
            self._jpeg, self._overlays = None, []
        threading.Thread(target=self._play, args=(generation,), daemon=True,
                         name=f'camera-player-{self.camera_id}').start()
        if settings.DEMO_DETECTION:
            threading.Thread(target=self._detect, args=(generation,), daemon=True,
                             name=f'camera-detector-{self.camera_id}').start()

    def retire(self):
        with self._cond:
            self._retired = True
            self._running = False
            self._cond.notify_all()

    def _stop(self, generation):
        with self._cond:
            if self._generation == generation:
                self._running = False
            self._cond.notify_all()

    def _publish(self, jpeg):
        with self._cond:
            self._jpeg = jpeg
            self._jpeg_seq += 1
            self._cond.notify_all()

    def mjpeg_stream(self):
        """Yield the camera's annotated frames as an MJPEG stream for one viewer."""
        seen = 0
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._jpeg_seq != seen or not self._running, timeout=5)
                if not self._running:
                    return
                self._last_viewed = time.monotonic()
                if self._jpeg_seq == seen or self._jpeg is None:
                    continue
                seen, jpeg = self._jpeg_seq, self._jpeg
            yield b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpeg + b'\r\n'

    # -- player thread -------------------------------------------------------

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            return None
        return cap

    def _play(self, generation):
        cap = None
        try:
            min_publish_gap = 1.0 / MAX_STREAM_FPS
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            started, frame_no, last_published, fps = time.monotonic(), 0, 0.0, 30.0

            while self._alive(generation):
                if time.monotonic() - self._last_viewed > IDLE_STOP_SEC:
                    break  # nobody is watching any more
                if cap is None:
                    cap = self._open()
                    if cap is None:
                        print(f'[camera {self.camera_id}] could not open {self.source!r}')
                        self._publish(_placeholder(f'{self.camera_id} offline - retrying'))
                        if self.is_file:
                            time.sleep(RECONNECT_SEC * 2)
                        else:
                            time.sleep(RECONNECT_SEC)
                        continue
                    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                    started, frame_no = time.monotonic(), 0

                ok, frame = cap.read()
                if not ok:
                    if self.is_file:   # end of the recording: loop
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        started, frame_no = time.monotonic(), 0
                    else:              # live stream dropped: reconnect
                        cap.release()
                        cap = None
                        self._publish(_placeholder(f'{self.camera_id} signal lost - reconnecting'))
                        time.sleep(RECONNECT_SEC)
                    continue

                now = time.monotonic()
                if self.is_file:
                    frame_no += 1
                    due = started + frame_no / fps
                    if due > now:  # ahead of real time: wait for this frame's moment
                        time.sleep(due - now)
                        now = due
                if now - last_published < min_publish_gap:
                    continue  # behind real time or over the fps cap: drop this frame
                last_published = now

                frame = _resize(frame)
                with self._cond:
                    self._frame = frame
                    self._frame_seq += 1
                    overlays, closed = self._overlays, self._closed
                    self._cond.notify_all()
                annotated = frame.copy()
                if closed:
                    draw_closed_banner(annotated)
                else:
                    draw_overlays(annotated, overlays)
                ok, buf = cv2.imencode('.jpg', annotated, encode_params)
                if ok:
                    self._publish(buf.tobytes())
        finally:
            if cap is not None:
                cap.release()
            self._stop(generation)

    # -- detector thread -----------------------------------------------------

    def _load_settings(self):
        from .models import SiteSettings
        close_old_connections()
        return SiteSettings.load()

    def _detect(self, generation):
        try:
            from ultralytics import YOLO
            model = YOLO(str(_resolve_model_path()))
        except Exception as exc:  # the feed still plays, just without boxes
            print(f'[camera {self.camera_id}] detection disabled: {exc}')
            return
        pose_path = settings.POSE_MODEL_PATH
        if pose_path and not Path(pose_path).is_absolute() and (Path(settings.BASE_DIR) / pose_path).exists():
            pose_path = str(Path(settings.BASE_DIR) / pose_path)
        pipeline = DetectionPipeline(model, load_pose_model(pose_path))

        seen, site, site_loaded = 0, None, 0.0
        try:
            while True:
                if time.monotonic() - site_loaded > SETTINGS_REFRESH_SEC:
                    try:
                        site = self._load_settings()
                        pipeline.configure(site.ignore_staff, site.staff_uniform_color, site.confidence_threshold)
                    except Exception as exc:
                        print(f'[camera {self.camera_id}] could not read settings: {exc}')
                    site_loaded = time.monotonic()
                closed = site is not None and not site.is_open()

                with self._cond:
                    self._closed = closed
                    if closed:
                        self._overlays = []
                    self._cond.wait_for(
                        lambda: self._frame_seq != seen or not self._alive(generation), timeout=1)
                    if not self._alive(generation):
                        return
                    if self._frame_seq == seen:
                        continue
                    seen, frame = self._frame_seq, self._frame
                if closed:
                    time.sleep(1)   # no detection while the pool is closed
                    continue

                # Each camera has its own model, so persist=True keeps that camera's tracks.
                overlays, flags = pipeline.process(frame, time.monotonic())
                with self._cond:
                    self._overlays = overlays
                if flags and settings.DEMO_RECORD_VIOLATIONS:
                    self._record(frame, overlays, flags)
        finally:
            connection.close()

    def _record(self, frame, overlays, flags):
        from .models import ViolationIncident

        # This thread outlives requests, so drop a connection the database closed (restart,
        # timeout) or that exceeded CONN_MAX_AGE before writing.
        close_old_connections()

        annotated = frame.copy()
        draw_overlays(annotated, overlays)
        SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
        for label, conf in flags:
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
            shot = SCREENSHOT_DIR / f'{self.camera_id}_{label}_{stamp}.jpg'
            cv2.imwrite(str(shot), annotated)
            incident = ViolationIncident.objects.create(
                violation_type=label,
                confidence=round(conf, 3),
                screenshot_path=str(shot),
                camera_id=self.camera_id,
            )
            print(f'[camera {self.camera_id}] FLAGGED {VIOLATION_LABELS[label]} '
                  f'conf={conf:.0%} db_id={incident.id}')


_workers = {}
_workers_lock = threading.Lock()


def get_worker(camera):
    """Return the shared worker for a Camera row, replacing it if the camera was edited."""
    with _workers_lock:
        worker = _workers.get(camera.pk)
        if worker is not None and (worker.source, worker.camera_id) != (camera.parsed_source, camera.code):
            worker.retire()
            worker = None
        if worker is None:
            worker = _workers[camera.pk] = CameraWorker(
                camera.pk, camera.code, camera.parsed_source, camera.is_file)
        return worker


def stop_worker(pk):
    """Stop a camera's worker (camera removed or disabled)."""
    with _workers_lock:
        worker = _workers.pop(pk, None)
    if worker is not None:
        worker.retire()
