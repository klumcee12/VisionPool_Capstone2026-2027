"""YOLO detection on the dashboard's demo camera feeds.

When no live camera is connected, the dashboard shows the recorded demo videos as if
they were cameras CAM-01, CAM-02, ... Each demo camera gets one background worker,
shared by every open dashboard tab, with two threads:

* the player decodes the video at real-time speed, draws the latest detection boxes
  onto each frame and publishes it as a JPEG for the MJPEG stream;
* the detector runs the trained YOLOv8 model on the newest frame, keeps the boxes
  for the player, and records each new violation (with a screenshot) so it shows up
  in the dashboard's alert panel and the violation log.

YOLO is slower than the video on a CPU, so detection runs on whichever frame is newest
instead of every frame; the boxes trail the picture by one inference (~0.1-0.3 s).
A worker stops itself once nobody has watched its feed for IDLE_STOP_SEC seconds.
"""

import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
from django.conf import settings
from django.db import close_old_connections, connection

from detection.run_detection import (
    CONTEXT_CLASSES,
    MODEL_PATH,
    TRACK_CONF,
    TRACKER_CONFIG,
    VIOLATION_LABELS,
    ViolationTracker,
    parse_tracked_results,
)

FRAME_WIDTH = 1280      # frames are downscaled to this width for detection and streaming
JPEG_QUALITY = 80
MAX_STREAM_FPS = 15     # cap on frames published per second per camera
IDLE_STOP_SEC = 30
SCREENSHOT_DIR = Path(settings.MEDIA_ROOT) / 'demo_detections'

VIOLATION_COLOR = (0, 0, 255)   # BGR red, same as run_detection.py
CONTEXT_COLOR = (0, 200, 0)


def _resize(frame):
    height, width = frame.shape[:2]
    if width <= FRAME_WIDTH:
        return frame
    return cv2.resize(frame, (FRAME_WIDTH, int(height * FRAME_WIDTH / width)),
                      interpolation=cv2.INTER_AREA)


def _draw_boxes(frame, boxes):
    for x1, y1, x2, y2, label, conf in boxes:
        if label in CONTEXT_CLASSES:
            cv2.rectangle(frame, (x1, y1), (x2, y2), CONTEXT_COLOR, 1)
            continue
        text = f'{VIOLATION_LABELS[label]} {conf:.0%}'
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        ty = max(y1, th + 6)
        tx = max(0, min(x1, frame.shape[1] - tw - 6))  # keep the label inside the frame
        cv2.rectangle(frame, (x1, y1), (x2, y2), VIOLATION_COLOR, 2)
        cv2.rectangle(frame, (tx, ty - th - 6), (tx + tw + 6, ty), VIOLATION_COLOR, -1)
        cv2.putText(frame, text, (tx + 3, ty - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (255, 255, 255), 1, cv2.LINE_AA)


def _resolve_model_path():
    path = Path(MODEL_PATH)
    return path if path.is_absolute() else Path(settings.BASE_DIR) / path


class DemoCamera:
    def __init__(self, index, path):
        self.index = index
        self.path = Path(path)
        self.camera_id = f'CAM-{index + 1:02d}'
        self._cond = threading.Condition()
        self._generation = 0      # bumped on each start so stale threads exit
        self._running = False
        self._last_viewed = 0.0
        self._frame = None        # newest downscaled frame, for the detector
        self._frame_seq = 0
        self._jpeg = None         # newest annotated JPEG, for viewers
        self._jpeg_seq = 0
        self._boxes = []          # newest detections: (x1, y1, x2, y2, label, conf)

    def _alive(self, generation):
        return self._running and self._generation == generation

    def ensure_running(self):
        with self._cond:
            self._last_viewed = time.monotonic()
            if self._running:
                return
            self._running = True
            self._generation += 1
            generation = self._generation
            self._jpeg, self._boxes = None, []
        threading.Thread(target=self._play, args=(generation,), daemon=True,
                         name=f'demo-player-{self.camera_id}').start()
        if settings.DEMO_DETECTION:
            threading.Thread(target=self._detect, args=(generation,), daemon=True,
                             name=f'demo-detector-{self.camera_id}').start()

    def _stop(self, generation):
        with self._cond:
            if self._generation == generation:
                self._running = False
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

    def _play(self, generation):
        cap = cv2.VideoCapture(str(self.path))
        try:
            if not cap.isOpened():
                print(f'[demo {self.camera_id}] could not open {self.path.name}')
                return
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_interval = 1.0 / fps
            min_publish_gap = 1.0 / MAX_STREAM_FPS
            encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
            started, frame_no, last_published = time.monotonic(), 0, 0.0

            while self._alive(generation):
                if time.monotonic() - self._last_viewed > IDLE_STOP_SEC:
                    break  # nobody is watching any more
                ok, frame = cap.read()
                if not ok:  # end of the recording: loop
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    started, frame_no = time.monotonic(), 0
                    continue
                frame_no += 1
                due = started + frame_no * frame_interval
                now = time.monotonic()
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
                    boxes = self._boxes
                    self._cond.notify_all()
                annotated = frame.copy()
                _draw_boxes(annotated, boxes)
                ok, buf = cv2.imencode('.jpg', annotated, encode_params)
                if not ok:
                    continue
                with self._cond:
                    self._jpeg = buf.tobytes()
                    self._jpeg_seq += 1
                    self._cond.notify_all()
        finally:
            cap.release()
            self._stop(generation)

    # -- detector thread -----------------------------------------------------

    def _detect(self, generation):
        try:
            from ultralytics import YOLO
            model = YOLO(str(_resolve_model_path()))
        except Exception as exc:  # the feed still plays, just without boxes
            print(f'[demo {self.camera_id}] detection disabled: {exc}')
            return

        tracker = ViolationTracker()
        seen = 0
        try:
            while True:
                with self._cond:
                    self._cond.wait_for(
                        lambda: self._frame_seq != seen or not self._alive(generation), timeout=1)
                    if not self._alive(generation):
                        return
                    if self._frame_seq == seen:
                        continue
                    seen, frame = self._frame_seq, self._frame

                # Each camera has its own model, so persist=True keeps that camera's tracks.
                result = model.track(frame, conf=TRACK_CONF, persist=True,
                                     tracker=TRACKER_CONFIG, verbose=False)[0]
                people, violations = parse_tracked_results(model, result)
                boxes = [(*box, CONTEXT_CLASSES[0], 1.0) for _, box in people]
                boxes += [(*box, label, conf) for label, conf, box, _ in violations]
                # One incident per person per violation type, as in run_detection.py.
                flags = [(label, conf) for label, conf, _, _
                         in tracker.update(time.monotonic(), people, violations)]

                with self._cond:
                    self._boxes = boxes
                if flags and settings.DEMO_RECORD_VIOLATIONS:
                    self._record(frame, boxes, flags)
        finally:
            connection.close()

    def _record(self, frame, boxes, flags):
        from .models import ViolationIncident

        # This thread outlives requests, so drop a connection the database closed (restart,
        # timeout) or that exceeded CONN_MAX_AGE before writing.
        close_old_connections()

        annotated = frame.copy()
        _draw_boxes(annotated, boxes)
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
            print(f'[demo {self.camera_id}] FLAGGED {VIOLATION_LABELS[label]} '
                  f'conf={conf:.0%} db_id={incident.id}')


_cameras = {}
_cameras_lock = threading.Lock()


def get_camera(index):
    """Return the shared DemoCamera for settings.DEMO_VIDEOS[index]."""
    with _cameras_lock:
        camera = _cameras.get(index)
        if camera is None:
            camera = _cameras[index] = DemoCamera(index, settings.DEMO_VIDEOS[index])
        return camera
