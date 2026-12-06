"""
VisionPool Detection Script
===========================
Run alongside the Django server:
    python detection/run_detection.py

The dashboard can also run detection itself on every camera added under Cameras; use
this script when the camera is attached to a different machine than the web server.

Environment variables (all optional):
    VISIONPOOL_API    Django API endpoint  (default: http://127.0.0.1:8000/api/violations/)
    CAMERA_SOURCE     Webcam index, RTSP URL, or path to a recorded video file (default: 0)
    CAMERA_ID         Camera code recorded with each violation (default: CAM-01)
    MODEL_PATH        Path to trained YOLOv8 .pt file (default: best.pt)
    POSE_MODEL_PATH   YOLOv8 pose model for the two-arm wristband check
                      (default: yolov8n-pose.pt, downloaded once; empty = disabled)
    CONF_THRESHOLD    Detection confidence threshold 0-1 (default: 0.70; the admin's dashboard
                      slider overrides it once the server is reachable)
    DETECTION_MODE    simulation | camera | full (default: simulation)
    LOOP_VIDEO        1 = restart a recorded video when it ends (default: 0)
    SHOW_WINDOW       0 = no preview window (default: 1)
    COOLDOWN_SEC      Fallback: seconds before the same violation type is flagged again at the
                      same spot when no person can be tracked (default: 5)
    PERSON_REFLAG_SEC Seconds before the SAME tracked person is recorded again for the same
                      violation type, if they are still violating (default: 300)
    VISIONPOOL_API_KEY Shared secret sent as X-API-Key; must match the Django server's .env

Operating hours and the staff-uniform colour are read from the server (/api/detection-config/)
every 30 seconds, so the script pauses detection while the pool is closed.

Modes:
    simulation  No camera or model needed. Generates random violations and posts
                them to Django. Best for testing the dashboard end-to-end.
    camera      Opens the webcam and saves screenshots, but uses simulated detections.
    full        Full pipeline: real webcam + trained YOLOv8 model.
"""

import os
import sys
import time
import random
from collections import namedtuple
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / '.env')

API_URL           = os.environ.get('VISIONPOOL_API',    'http://127.0.0.1:8000/api/violations/')
CONFIG_URL        = API_URL.rsplit('/violations/', 1)[0] + '/detection-config/'
CAMERA_SOURCE_RAW = os.environ.get('CAMERA_SOURCE',    '0')
CAMERA_ID         = os.environ.get('CAMERA_ID',        'CAM-01')
MODEL_PATH        = os.environ.get('MODEL_PATH',        'best.pt')
POSE_MODEL_PATH   = os.environ.get('POSE_MODEL_PATH',   'yolov8n-pose.pt')
CONF_THRESHOLD    = float(os.environ.get('CONF_THRESHOLD', '0.70'))
DETECTION_MODE    = os.environ.get('DETECTION_MODE',   'simulation')

# Try to parse as int (webcam index); fall back to string (RTSP URL)
try:
    CAMERA_SOURCE = int(CAMERA_SOURCE_RAW)
except ValueError:
    CAMERA_SOURCE = CAMERA_SOURCE_RAW

SCREENSHOT_DIR = Path(__file__).resolve().parent.parent / 'screenshots/test7'

VIOLATION_TYPES = ['danger_height', 'diving', 'improper_attire', 'jumping', 'missing_wristband']
CONTEXT_CLASSES = ['person']   # drawn on screen for context, NEVER posted as a violation
STAFF_CLASSES = ['staff']      # used automatically if a future model is trained with it
WRISTBAND_CLASSES = ['wristband']  # a visible wristband, if a future model has this class
VIOLATION_LABELS = {
    'danger_height':    'Height-to-depth risk (staff review)',
    'diving':           'Diving in restricted zone',
    'improper_attire':  'Improper attire',
    'jumping':          'Prohibited jumping',
    'missing_wristband': 'Missing wristband',
}
SHORT_LABELS = {
    'danger_height':    'HEIGHT RISK',
    'diving':           'DIVING',
    'improper_attire':  'IMPROPER ATTIRE',
    'jumping':          'JUMPING',
    'missing_wristband': 'NO WRISTBAND',
}

# One bright colour per violation, chosen to stand out against blue/teal pool water.
# The dashboard legend and alert icons use the same hex values.
VIOLATION_HEX = {
    'danger_height':    '#a3e635',   # lime
    'diving':           '#ef4444',   # red
    'improper_attire':  '#d946ef',   # fuchsia
    'jumping':          '#f97316',   # orange
    'missing_wristband': '#facc15',  # yellow
}


def _hex_to_bgr(value):
    value = value.lstrip('#')
    r, g, b = (int(value[i:i + 2], 16) for i in (0, 2, 4))
    return (b, g, r)


VIOLATION_COLORS = {label: _hex_to_bgr(h) for label, h in VIOLATION_HEX.items()}
PERSON_COLOR = (235, 235, 235)
STAFF_COLOR = (150, 150, 150)

# Optional per-class confidence thresholds. Classes not listed use CONF_THRESHOLD.
# Example: {'missing_wristband': 0.60, 'improper_attire': 0.75}
PER_CLASS_CONF: dict = {}

COOLDOWN_SEC = float(os.environ.get('COOLDOWN_SEC', '5'))
PERSON_REFLAG_SEC = float(os.environ.get('PERSON_REFLAG_SEC', '300'))

# Tracking: the tracker is fed weak detections too (TRACK_CONF) so a person keeps one ID
# through splashes and partial occlusion; only violations above CONF_THRESHOLD are recorded,
# and people below PERSON_MIN_CONF are not drawn or used for matching.
TRACKER_CONFIG = str(Path(__file__).resolve().parent / 'visionpool_tracker.yaml')
TRACK_CONF = 0.1
PERSON_MIN_CONF = 0.3
API_KEY = os.environ.get('VISIONPOOL_API_KEY', '')

# Recorded-video testing:  CAMERA_SOURCE=path/to/video.mp4
# LOOP_VIDEO=1 restarts the video when it ends; SHOW_WINDOW=0 disables the preview window.
IS_FILE    = isinstance(CAMERA_SOURCE, str) and not CAMERA_SOURCE.lower().startswith(('rtsp://', 'http://', 'https://'))
LOOP_VIDEO = os.environ.get('LOOP_VIDEO', '0') == '1'
SHOW_WINDOW = os.environ.get('SHOW_WINDOW', '1') == '1'


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def _overlap(inner, outer):
    """Fraction of box `inner` that lies inside box `outer` (boxes are x1, y1, x2, y2)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    area = max(1, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return intersection / area


def _iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def _owner(box, people, min_overlap=0.5):
    """Track id of the person whose box contains most of `box`, or None."""
    best_id, best = None, min_overlap
    for track_id, person_box in people:
        if track_id is None:
            continue
        score = _overlap(box, person_box)
        if score >= best:
            best_id, best = track_id, score
    return best_id


# ---------------------------------------------------------------------------
# Parsing model output
# ---------------------------------------------------------------------------

Detections = namedtuple('Detections', 'people violations staff wristbands')


def parse_detections(model, result, threshold=None):
    """Split one tracked YOLO result.

    people     = [(track_id, box)]
    violations = [(label, conf, box, track_id)]   (above the recording threshold)
    staff      = [box]   boxes of a 'staff' class, if the model has one
    wristbands = [box]   boxes of a 'wristband' class, if the model has one
    box = (x1, y1, x2, y2); track_id is None for boxes the tracker has not confirmed yet.
    threshold: minimum confidence to record a violation (default CONF_THRESHOLD).
    """
    threshold = CONF_THRESHOLD if threshold is None else threshold
    people, violations, staff, wristbands = [], [], [], []
    ids = result.boxes.id
    for i, box in enumerate(result.boxes):
        label = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        xyxy = tuple(map(int, box.xyxy[0].tolist()))
        track_id = int(ids[i]) if ids is not None else None
        if label in CONTEXT_CLASSES:
            if conf >= PERSON_MIN_CONF:
                people.append((track_id, xyxy))
        elif label in STAFF_CLASSES:
            if conf >= PERSON_MIN_CONF:
                staff.append(xyxy)
        elif label in WRISTBAND_CLASSES:
            if conf >= PERSON_MIN_CONF:
                wristbands.append(xyxy)
        elif label in VIOLATION_TYPES and conf >= PER_CLASS_CONF.get(label, threshold):
            violations.append((label, conf, xyxy, track_id))
    return Detections(people, violations, staff, wristbands)


def parse_tracked_results(model, result):
    """Backwards-compatible: (people, violations) only."""
    d = parse_detections(model, result)
    return d.people, d.violations


# ---------------------------------------------------------------------------
# Per-person violation tracking
# ---------------------------------------------------------------------------

class ViolationTracker:
    """Decides which detections become new incidents: one per person per violation type.

    Each violation box is attached to the tracked person it overlaps most. That person is
    recorded once for that violation type, and again only if they are still violating
    after PERSON_REFLAG_SEC. Because trackers sometimes give a person a new ID (after
    being hidden, splashing, etc.), the same violation at the same spot within a few
    seconds is treated as the same person. Violations that can't be matched to any person
    fall back to the old rule: once per type per spot every COOLDOWN_SEC.
    """

    MATCH_OVERLAP = 0.5    # part of the violation box that must lie inside the person box
    SAME_SPOT_IOU = 0.4    # how close two boxes must be to count as the same spot
    ID_SWITCH_SEC = 3.0    # window in which a new ID at the same spot is the same person

    def __init__(self, reflag_sec=PERSON_REFLAG_SEC, cooldown_sec=COOLDOWN_SEC):
        self.reflag_sec = reflag_sec
        self.cooldown_sec = cooldown_sec
        self._flagged = {}   # (person key, label) -> time last recorded
        self._recent = []    # (time, label, box) of recent records, for spot checks

    def reset(self):
        self._flagged.clear()
        self._recent.clear()

    def _person_for(self, box, people):
        return _owner(box, people, self.MATCH_OVERLAP)

    def _seen_here(self, now, label, box, window):
        return any(label == l and now - t < window and _iou(box, b) >= self.SAME_SPOT_IOU
                   for t, l, b in self._recent)

    def update(self, now, people, violations):
        """Return the violations to record now: [(label, conf, box, person_id)]."""
        horizon = max(self.reflag_sec, self.cooldown_sec, self.ID_SWITCH_SEC)
        self._recent = [r for r in self._recent if now - r[0] < horizon]
        self._flagged = {k: t for k, t in self._flagged.items() if now - t < self.reflag_sec}

        new = []
        for label, conf, box, own_id in violations:
            person_id = self._person_for(box, people)
            key = f'person-{person_id}' if person_id is not None else (
                f'box-{own_id}' if own_id is not None else None)
            if key is not None:
                if (key, label) in self._flagged:
                    continue
                if self._seen_here(now, label, box, self.ID_SWITCH_SEC):
                    self._flagged[(key, label)] = now   # same person, new tracker ID
                    continue
                self._flagged[(key, label)] = now
            elif self._seen_here(now, label, box, self.cooldown_sec):
                continue
            self._recent.append((now, label, box))
            new.append((label, conf, box, person_id))
        return new


# ---------------------------------------------------------------------------
# Staff exclusion by uniform colour
# ---------------------------------------------------------------------------

def uniform_mask(hsv, color_hex):
    """Boolean mask of the pixels in an HSV image that look like the uniform colour."""
    import cv2
    import numpy as np

    b, g, r = _hex_to_bgr(color_hex)
    th, ts, tv = (int(x) for x in cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2HSV)[0, 0])
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    if ts < 60:   # white, grey or black uniform: match on brightness, not hue
        if tv >= 170:
            return (s <= 60) & (v >= 160)
        if tv <= 70:
            return v <= 70
        return (s <= 60) & (abs(v - tv) <= 40)
    hue_gap = abs(h - th)
    hue_gap = np.minimum(hue_gap, 180 - hue_gap)
    return (hue_gap <= 12) & (s >= 70) & (v >= 50)


class StaffFilter:
    """Recognises staff by the colour of the shirt area of each person box.

    A tracked person whose torso is mostly the uniform colour in two of their last few
    checks is treated as staff for HOLD_SEC (so a splash or a turn doesn't un-mark them).
    Violations on staff are dropped and the person is drawn grey with a STAFF tag.
    """

    MATCH_FRACTION = 0.30
    HOLD_SEC = 15.0
    VOTES_NEEDED = 2
    VOTE_WINDOW = 5

    def __init__(self, enabled=False, color_hex='#1d4ed8'):
        self.enabled = enabled
        self.color_hex = color_hex
        self._votes = {}      # track_id -> list of recent bools
        self._staff_until = {}

    def configure(self, enabled, color_hex):
        if (enabled, color_hex) != (self.enabled, self.color_hex):
            self._votes.clear()
            self._staff_until.clear()
        self.enabled, self.color_hex = enabled, color_hex

    def looks_like_uniform(self, frame, box):
        import cv2

        x1, y1, x2, y2 = box
        w, h = x2 - x1, y2 - y1
        if w < 8 or h < 16:
            return False
        # Shirt area: the middle of the upper body.
        tx1, tx2 = x1 + int(w * 0.25), x2 - int(w * 0.25)
        ty1, ty2 = y1 + int(h * 0.18), y1 + int(h * 0.50)
        crop = frame[max(ty1, 0):max(ty2, 0), max(tx1, 0):max(tx2, 0)]
        if crop.size == 0:
            return False
        mask = uniform_mask(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), self.color_hex)
        return float(mask.mean()) >= self.MATCH_FRACTION

    def staff_ids(self, now, frame, people, staff_boxes=()):
        """Return the set of track ids (and untracked boxes) considered staff this frame."""
        staff = set()
        for track_id, box in people:
            is_staff = any(_iou(box, s) >= 0.5 for s in staff_boxes)
            if self.enabled and not is_staff:
                matched = self.looks_like_uniform(frame, box)
                if track_id is None:
                    is_staff = matched
                else:
                    votes = (self._votes.get(track_id, []) + [matched])[-self.VOTE_WINDOW:]
                    self._votes[track_id] = votes
                    if sum(votes) >= self.VOTES_NEEDED:
                        self._staff_until[track_id] = now + self.HOLD_SEC
            if track_id is not None and (is_staff or self._staff_until.get(track_id, 0) > now):
                if is_staff:
                    self._staff_until[track_id] = now + self.HOLD_SEC
                staff.add(track_id)
            elif track_id is None and is_staff:
                staff.add(box)
        self._staff_until = {k: t for k, t in self._staff_until.items() if t > now}
        return staff

    @staticmethod
    def drop_staff_violations(violations, people, staff):
        if not staff:
            return violations
        staff_boxes = [box for tid, box in people if tid in staff or box in staff]
        return [v for v in violations
                if not any(_overlap(v[2], s) >= 0.5 for s in staff_boxes)]


# ---------------------------------------------------------------------------
# Two-arm wristband check
# ---------------------------------------------------------------------------

L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10   # COCO keypoint indices
OTHER_ARM = {'L': 'R', 'R': 'L'}
ARM_NAMES = {'L': 'left arm', 'R': 'right arm'}


def arm_box(elbow, wrist, person_box):
    """Box around the forearm and wrist, from (x, y, conf) keypoints."""
    x1, y1, x2, y2 = person_box
    pad = max(14, int((y2 - y1) * 0.06))
    if elbow is not None:
        ex, ey, wx, wy = elbow[0], elbow[1], wrist[0], wrist[1]
        # reach a little past the wrist, where the band sits
        hx, hy = wx + (wx - ex) * 0.25, wy + (wy - ey) * 0.25
        xs, ys = (ex, wx, hx), (ey, wy, hy)
        box = (min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad)
    else:
        r = max(pad, int((y2 - y1) * 0.12))
        box = (wrist[0] - r, wrist[1] - r, wrist[0] + r, wrist[1] + r)
    return tuple(int(v) for v in box)


def pose_arms(pose_model, frame, people, kp_conf=0.5):
    """Run the pose model and return {track_id: {'L': box|None, 'R': box|None}}."""
    result = pose_model(frame, verbose=False, conf=0.3)[0]
    if result.keypoints is None or result.boxes is None or not len(result.boxes):
        return {}
    kps = result.keypoints.data.tolist()
    boxes = [tuple(map(int, b)) for b in result.boxes.xyxy.tolist()]
    arms = {}
    for track_id, person_box in people:
        if track_id is None:
            continue
        best, best_iou = None, 0.3
        for i, b in enumerate(boxes):
            score = _iou(person_box, b)
            if score > best_iou:
                best, best_iou = i, score
        if best is None:
            continue
        kp = kps[best]
        found = {}
        for side, e_i, w_i in (('L', L_ELBOW, L_WRIST), ('R', R_ELBOW, R_WRIST)):
            wrist = kp[w_i]
            if wrist[2] < kp_conf:
                found[side] = None
                continue
            elbow = kp[e_i] if kp[e_i][2] >= kp_conf else None
            found[side] = arm_box(elbow, wrist, person_box)
        arms[track_id] = found
    return arms


class WristbandChecker:
    """Checks one arm, then the other, before calling a missing wristband.

    A guest only needs a band on ONE arm. For each tracked person:
      1. the first arm on which the model sees `missing_wristband` (BARE_HITS times) is
         marked bare, and the check moves on to the other arm;
      2. if the other arm is also bare -> violation. The record and its screenshot box
         only that one arm;
      3. if the other arm is seen clearly without a missing_wristband box (CLEAR_HITS
         times), or a 'wristband' box is on it, the guest is cleared for OK_HOLD_SEC;
      4. if the other arm is not seen within SECOND_ARM_TIMEOUT the check starts over.
    """

    BARE_HITS = 2
    CLEAR_HITS = 4
    SECOND_ARM_TIMEOUT = 20.0
    OK_HOLD_SEC = 120.0
    FORGET_SEC = 30.0
    ARM_MATCH = 0.3

    def __init__(self, pose_model=None):
        self.pose_model = pose_model
        self._state = {}   # track_id -> dict

    @property
    def enabled(self):
        return self.pose_model is not None

    def needs_pose(self, missing):
        return bool(missing) or any(s['stage'] == 'second' for s in self._state.values())

    def _fresh(self, now):
        return {'stage': 'first', 'seen': now, 'since': now, 'first': None, 'first_box': None,
                'first_conf': 0.0, 'bare': {'L': 0, 'R': 0}, 'clear': {'L': 0, 'R': 0}}

    def _arm_hit(self, arm, boxes):
        """Best (conf, box) of the boxes that sit on this arm, or None."""
        best = None
        for conf, box in boxes:
            if _overlap(arm, box) >= self.ARM_MATCH or _overlap(box, arm) >= self.ARM_MATCH:
                if best is None or conf > best[0]:
                    best = (conf, box)
        return best

    def update(self, now, people, missing, arms, wristbands=()):
        """missing = [(label, conf, box, track_id)] of missing_wristband detections.
        arms = {track_id: {'L': box|None, 'R': box|None}} from pose_arms().

        Returns (confirmed, overlays): confirmed = [(label, conf, arm_box, person_id)],
        overlays = [Overlay] for arms under check.
        """
        if not self.enabled:
            return list(missing), [Overlay(box, label, conf, 'violation', None)
                                   for label, conf, box, _ in missing]

        hits = [(conf, box) for _, conf, box, _ in missing]
        bands = [(1.0, box) for box in wristbands]
        confirmed, overlays = [], []
        for track_id, sides in arms.items():
            st = self._state.get(track_id)
            if st is None or (st['stage'] == 'ok' and now > st['ok_until']):
                st = self._state[track_id] = self._fresh(now)
            st['seen'] = now
            if st['stage'] == 'ok':
                continue

            for side in ('L', 'R'):
                arm = sides.get(side)
                if arm is None:
                    continue
                if self._arm_hit(arm, bands):
                    st.update(stage='ok', ok_until=now + self.OK_HOLD_SEC)
                    break
                hit = self._arm_hit(arm, hits)
                if hit:
                    st['bare'][side] += 1
                    st['clear'][side] = 0
                else:
                    st['clear'][side] += 1

                if st['stage'] == 'first' and hit and st['bare'][side] >= self.BARE_HITS:
                    st.update(stage='second', first=side, first_box=arm, first_conf=hit[0], since=now)
                elif st['stage'] == 'second' and side == OTHER_ARM[st['first']]:
                    if hit and st['bare'][side] >= self.BARE_HITS:
                        conf, use_box = max((hit[0], arm), (st['first_conf'], st['first_box']))
                        confirmed.append(('missing_wristband', conf, use_box, track_id))
                        overlays.append(Overlay(use_box, 'missing_wristband', conf, 'violation',
                                                f'NO WRISTBAND {conf:.0%}'))
                        self._state[track_id] = self._fresh(now)
                        break
                    if st['clear'][side] >= self.CLEAR_HITS:
                        st.update(stage='ok', ok_until=now + self.OK_HOLD_SEC)
                        break

            st = self._state.get(track_id)
            if st and st['stage'] == 'second':
                if now - st['since'] > self.SECOND_ARM_TIMEOUT:
                    self._state[track_id] = self._fresh(now)
                else:
                    overlays.append(Overlay(st['first_box'], 'missing_wristband', st['first_conf'],
                                            'pending', f"WRISTBAND CHECK 1/2 · {ARM_NAMES[st['first']]} bare"))

        self._state = {k: s for k, s in self._state.items() if now - s['seen'] < self.FORGET_SEC
                       or (s['stage'] == 'ok' and now < s['ok_until'])}
        return confirmed, overlays


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

# kind: 'person' | 'staff' | 'violation' | 'pending' (a check still in progress)
Overlay = namedtuple('Overlay', 'box label conf kind text')


def _text_color(bgr):
    b, g, r = bgr
    return (20, 20, 20) if (0.299 * r + 0.587 * g + 0.114 * b) > 150 else (255, 255, 255)


def draw_overlays(frame, overlays):
    """Draw detection boxes: thick colour-coded frames with a dark outline, a light tint,
    corner brackets and a filled label, scaled to the frame size."""
    import cv2

    fh, fw = frame.shape[:2]
    scale = max(0.6, fw / 1280)
    thick = max(2, round(3 * scale))
    font, font_scale = cv2.FONT_HERSHEY_DUPLEX, 0.55 * scale

    for o in overlays:
        x1, y1, x2, y2 = (int(v) for v in o.box)
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw - 1, x2), min(fh - 1, y2)
        if x2 <= x1 or y2 <= y1:
            continue

        if o.kind == 'person':
            cv2.rectangle(frame, (x1, y1), (x2, y2), PERSON_COLOR, 1, cv2.LINE_AA)
            continue

        if o.kind == 'staff':
            color, width, text = STAFF_COLOR, max(1, thick - 1), o.text or 'STAFF'
        else:
            color = VIOLATION_COLORS.get(o.label, (0, 0, 255))
            width = thick if o.kind == 'violation' else max(1, thick - 1)
            text = o.text or f'{SHORT_LABELS.get(o.label, o.label)} {o.conf:.0%}'

        if o.kind == 'violation':
            roi = frame[y1:y2, x1:x2]
            tint = roi.copy()
            tint[:] = color
            cv2.addWeighted(tint, 0.18, roi, 0.82, 0, dst=roi)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 0), width + 2, cv2.LINE_AA)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, width, cv2.LINE_AA)
        if o.kind == 'violation':
            arm = max(10, min(x2 - x1, y2 - y1) // 4)
            for cx, cy, dx, dy in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x1, y2, 1, -1), (x2, y2, -1, -1)):
                cv2.line(frame, (cx, cy), (cx + dx * arm, cy), color, width + 3, cv2.LINE_AA)
                cv2.line(frame, (cx, cy), (cx, cy + dy * arm), color, width + 3, cv2.LINE_AA)

        (tw, th), base = cv2.getTextSize(text, font, font_scale, 1)
        pad = max(4, int(5 * scale))
        lx = max(0, min(x1, fw - tw - 2 * pad))
        ly = y1 - th - base - 2 * pad
        if ly < 0:                       # no room above the box: put the label inside it
            ly = y1
        cv2.rectangle(frame, (lx, ly), (lx + tw + 2 * pad, ly + th + base + 2 * pad), color, -1)
        cv2.rectangle(frame, (lx, ly), (lx + tw + 2 * pad, ly + th + base + 2 * pad), (0, 0, 0), 1)
        cv2.putText(frame, text, (lx + pad, ly + pad + th), font, font_scale,
                    _text_color(color), 1, cv2.LINE_AA)


def draw_closed_banner(frame, text='POOL CLOSED - detection paused'):
    import cv2

    fh, fw = frame.shape[:2]
    scale = max(0.6, fw / 1280)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8 * scale, 1)
    x, y = (fw - tw) // 2, int(40 * scale)
    cv2.rectangle(frame, (x - 14, y - th - 12), (x + tw + 14, y + 12), (30, 30, 30), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_DUPLEX, 0.8 * scale, (255, 255, 255), 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Full pipeline shared by this script and the dashboard cameras
# ---------------------------------------------------------------------------

def load_pose_model(path=POSE_MODEL_PATH):
    """The YOLOv8 pose model, or None if it is disabled or cannot be loaded."""
    if not path:
        return None
    try:
        from ultralytics import YOLO
        return YOLO(path)
    except Exception as exc:
        print(f'[WARNING] Pose model {path!r} unavailable ({exc}); '
              'missing_wristband boxes will be recorded without the two-arm check.')
        return None


class DetectionPipeline:
    """One camera's detection: model + tracker + staff filter + two-arm wristband check.

    process(frame, now) -> (overlays, flags), where flags = [(label, conf)] are the new
    incidents to record for this frame.
    """

    def __init__(self, model, pose_model=None):
        self.model = model
        self.tracker = ViolationTracker()
        self.staff = StaffFilter()
        self.wristband = WristbandChecker(pose_model)
        self.threshold = CONF_THRESHOLD   # set from the admin's dashboard slider

    def configure(self, ignore_staff, uniform_color, threshold=None):
        self.staff.configure(ignore_staff, uniform_color)
        if threshold is not None:
            self.threshold = threshold

    def reset(self):
        self.tracker.reset()

    def process(self, frame, now, persist=True):
        result = self.model.track(frame, conf=TRACK_CONF, persist=persist,
                                  tracker=TRACKER_CONFIG, verbose=False)[0]
        d = parse_detections(self.model, result, self.threshold)

        staff = self.staff.staff_ids(now, frame, d.people, d.staff)
        violations = StaffFilter.drop_staff_violations(d.violations, d.people, staff)

        missing = [v for v in violations if v[0] == 'missing_wristband']
        others = [v for v in violations if v[0] != 'missing_wristband']
        arms = {}
        if self.wristband.enabled and self.wristband.needs_pose(missing):
            try:
                arms = pose_arms(self.wristband.pose_model, frame,
                                 [p for p in d.people if p[0] not in staff])
            except Exception as exc:
                print(f'[WARNING] pose model failed: {exc}')
        wrist_flags, wrist_overlays = self.wristband.update(now, d.people, missing, arms, d.wristbands)

        overlays = []
        for track_id, box in d.people:
            if track_id in staff or box in staff:
                overlays.append(Overlay(box, 'staff', 1.0, 'staff', 'STAFF'))
            else:
                overlays.append(Overlay(box, 'person', 1.0, 'person', None))
        overlays += [Overlay(box, label, conf, 'violation', None) for label, conf, box, _ in others]
        overlays += wrist_overlays

        new = self.tracker.update(now, d.people, others + wrist_flags)
        return overlays, [(label, conf) for label, conf, _, _ in new]


# ---------------------------------------------------------------------------
# Talking to the Django server
# ---------------------------------------------------------------------------

def post_violation(vtype: str, confidence: float, screenshot_path: str = '', camera_id: str = CAMERA_ID):
    """Send one violation. Returns False when the server says the pool is closed."""
    import requests

    payload = {
        'type':            vtype,
        'confidence':      round(confidence, 3),
        'screenshot_path': screenshot_path,
        'camera_id':       camera_id,
    }
    try:
        r = requests.post(API_URL, json=payload, timeout=3, headers={'X-API-Key': API_KEY})
        if r.status_code == 401:
            print(f"[{datetime.now():%H:%M:%S}]  ERROR    Django refused the API key. Set the same "
                  "VISIONPOOL_API_KEY in system/.env for both the server and this script.")
            return True
        if r.status_code == 409:
            print(f"[{datetime.now():%H:%M:%S}]  SKIPPED  {VIOLATION_LABELS[vtype]} - the pool is closed.")
            return False
        r.raise_for_status()
        inc_id = r.json().get('id', '?')
        print(f"[{datetime.now():%H:%M:%S}]  FLAGGED  {VIOLATION_LABELS[vtype]:<30}  conf={confidence:.0%}  db_id={inc_id}")
    except requests.exceptions.ConnectionError:
        print(f"[{datetime.now():%H:%M:%S}]  ERROR    Cannot reach Django at {API_URL}  — is the server running?")
    except Exception as exc:
        print(f"[{datetime.now():%H:%M:%S}]  ERROR    {exc}")
    return True


class ServerConfig:
    """Operating hours and staff-uniform settings, fetched from the server every 30 s."""

    REFRESH_SEC = 30

    def __init__(self):
        self.is_open, self.ignore_staff, self.uniform_color = True, False, '#1d4ed8'
        self.threshold = CONF_THRESHOLD
        self._fetched = 0.0

    def refresh(self):
        if time.time() - self._fetched < self.REFRESH_SEC:
            return
        self._fetched = time.time()
        try:
            import requests
            data = requests.get(CONFIG_URL, timeout=3, headers={'X-API-Key': API_KEY}).json()
            self.is_open = bool(data.get('is_open', True))
            self.ignore_staff = bool(data.get('ignore_staff', False))
            self.uniform_color = data.get('staff_uniform_color') or self.uniform_color
            self.threshold = float(data.get('confidence_threshold', self.threshold))
        except Exception:
            pass   # keep the last known values


def _open_fullscreen_window(cv2, title: str):
    cv2.namedWindow(title, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(title, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)


# ---------------------------------------------------------------------------
# Mode 1 – Headless simulation (no camera, no model)
# ---------------------------------------------------------------------------

def run_simulation():
    print(f"[INFO] Mode: simulation  |  API: {API_URL}")
    print("[INFO] Generating random violations. Press Ctrl+C to stop.\n")
    cooldown: dict = {}
    while True:
        time.sleep(random.uniform(4, 12))
        vtype = random.choice(VIOLATION_TYPES)
        now = time.time()
        if now - cooldown.get(vtype, 0) < 8:
            continue
        cooldown[vtype] = now
        conf = round(random.uniform(0.72, 0.97), 2)
        post_violation(vtype, conf)


# ---------------------------------------------------------------------------
# Mode 2 – Camera + simulated detections (no model)
# ---------------------------------------------------------------------------

def run_camera_simulation():
    try:
        import cv2
    except ImportError:
        print("[WARNING] opencv-python not installed. Falling back to headless simulation.")
        run_simulation()
        return

    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        print(f"[WARNING] Camera source '{CAMERA_SOURCE}' not available. Falling back to headless simulation.")
        run_simulation()
        return

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[INFO] Mode: camera simulation  |  Camera={CAMERA_SOURCE}  |  API: {API_URL}")
    print("[INFO] Press Q in the OpenCV window to stop.\n")

    window_name = 'VisionPool — Camera Feed'
    _open_fullscreen_window(cv2, window_name)
    frame_no = 0
    cooldown: dict = {}

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARNING] Frame read failed — retrying...")
            time.sleep(0.3)
            continue

        frame_no += 1
        cv2.putText(frame, 'VisionPool  (simulation mode)', (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 90), 1)

        # Simulate a detection roughly once every 5 seconds at 30 fps (~150 frames)
        if frame_no % 150 == 0 or (frame_no % 30 == 0 and random.random() < 0.04):
            vtype = random.choice(VIOLATION_TYPES)
            now = time.time()
            if now - cooldown.get(vtype, 0) >= 6:
                cooldown[vtype] = now
                conf = round(random.uniform(0.72, 0.97), 2)
                h_f, w_f = frame.shape[:2]
                x1, y1 = random.randint(30, w_f//2), random.randint(30, h_f//2)
                x2, y2 = x1 + random.randint(60, 120), y1 + random.randint(80, 150)
                draw_overlays(frame, [Overlay((x1, y1, x2, y2), vtype, conf, 'violation', None)])
                ts = datetime.now().strftime('%Y%m%d_%H%M%S')
                shot = SCREENSHOT_DIR / f"{vtype}_{ts}.jpg"
                cv2.imwrite(str(shot), frame)
                post_violation(vtype, conf, str(shot))

        cv2.imshow(window_name, frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Mode 3 – Full pipeline: trained YOLOv8 model + camera
# ---------------------------------------------------------------------------

def _fatal(msg: str):
    print(f"[ERROR] {msg}")
    print("[ERROR] Full mode will not fall back to simulation, so fake violations never reach the dashboard.")
    sys.exit(1)


def run_full(model_path: str):
    try:
        import cv2
        from ultralytics import YOLO
    except ImportError as exc:
        _fatal(f"Missing dependency: {exc}")

    if not Path(model_path).exists():
        _fatal(f"Model not found at '{model_path}'.")

    if IS_FILE and not Path(CAMERA_SOURCE).exists():
        _fatal(f"Video file not found: '{CAMERA_SOURCE}'.")

    model = YOLO(model_path)
    cap = cv2.VideoCapture(CAMERA_SOURCE)
    if not cap.isOpened():
        _fatal(f"Camera/video source '{CAMERA_SOURCE}' could not be opened.")

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0

    src_kind = 'video file' if IS_FILE else 'live camera'
    print(f"[INFO] Mode: full  |  Model={model_path}  |  Source={CAMERA_SOURCE} ({src_kind}, {fps:.0f} fps)  |  API: {API_URL}")
    print("[INFO] Press Q in the OpenCV window to stop.\n")

    window_name = 'VisionPool — Detection Feed'
    if SHOW_WINDOW:
        _open_fullscreen_window(cv2, window_name)

    pipeline = DetectionPipeline(model, load_pose_model())
    config = ServerConfig()
    persist = True
    frame_idx = 0
    wall_start = time.time()

    while True:
        ret, frame = cap.read()
        if not ret:
            if IS_FILE:
                if LOOP_VIDEO:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    frame_idx, wall_start = 0, time.time()
                    pipeline.reset()
                    persist = False   # start fresh tracks when the recording restarts
                    continue
                print("[INFO] End of video.")
                break
            time.sleep(0.3)   # live stream hiccup: retry
            continue

        # Clock used for the cooldown: video time for files, wall time for live cameras.
        now = (frame_idx / fps) if IS_FILE else time.time()
        frame_idx += 1

        config.refresh()
        if not config.is_open:
            draw_closed_banner(frame)
        else:
            pipeline.configure(config.ignore_staff, config.uniform_color, config.threshold)
            overlays, flags = pipeline.process(frame, now, persist)
            persist = True
            draw_overlays(frame, overlays)

            # Save the annotated frame once per new flag, then post it.
            for label, conf in flags:
                ts   = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
                shot = SCREENSHOT_DIR / f"{label}_{ts}.jpg"
                cv2.imwrite(str(shot), frame)
                if not post_violation(label, conf, str(shot)):
                    shot.unlink(missing_ok=True)
                    config.is_open = False

        if SHOW_WINDOW:
            cv2.imshow(window_name, frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Pace recorded video to its real speed (only if inference is faster than real time).
        if IS_FILE:
            ahead = (wall_start + frame_idx / fps) - time.time()
            if ahead > 0:
                time.sleep(ahead)

    cap.release()
    cv2.destroyAllWindows()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    mode = DETECTION_MODE.lower()
    print('=' * 55)
    print('  VisionPool Detection Script')
    print('=' * 55)

    if mode == 'full':
        run_full(MODEL_PATH)
    elif mode == 'camera':
        run_camera_simulation()
    else:
        run_simulation()
