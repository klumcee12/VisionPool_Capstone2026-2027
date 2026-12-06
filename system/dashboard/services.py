"""Screenshot lookup and false-alarm retention, shared by views and management commands."""

import threading
import time
from datetime import timedelta
from pathlib import Path, PureWindowsPath

from django.conf import settings
from django.utils import timezone

from .models import ViolationIncident

PURGE_INTERVAL_SEC = 600   # automatic purge runs at most this often per server process
_last_purge = 0.0
_purge_lock = threading.Lock()


def resolve_screenshot(stored_path):
    """Find an incident's screenshot inside MEDIA_ROOT, or return None.

    Older records hold absolute paths from where the project used to live, so if the
    stored path is gone, look for the same file under the current screenshots folder.
    Anything that resolves outside MEDIA_ROOT is refused.
    """
    if not stored_path:
        return None
    media_root = Path(settings.MEDIA_ROOT).resolve()
    parts = PureWindowsPath(stored_path).parts
    candidates = [Path(stored_path)]
    lowered = [part.lower() for part in parts]
    if 'screenshots' in lowered:
        last = len(lowered) - 1 - lowered[::-1].index('screenshots')
        candidates.append(media_root.joinpath(*parts[last + 1:]))
    if parts:
        candidates.append(media_root / parts[-1])
    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file() and resolved.is_relative_to(media_root):
            return resolved
    return None


def ensure_default_cameras():
    """First run only: turn the old DEMO_VIDEOS / CAMERA_SOURCE settings into Camera rows,
    so existing setups keep their feeds. After that, cameras are managed on the Cameras page."""
    from .models import Camera, SiteSettings

    site = SiteSettings.load()
    if site.cameras_seeded:
        return
    if not Camera.objects.exists():
        sources = []
        if str(settings.CAMERA_SOURCE).lower() not in {'', 'none'}:
            sources.append((str(settings.CAMERA_SOURCE), 'Pool deck', 'Live camera'))
        for path in settings.DEMO_VIDEOS:
            if Path(path).is_file():
                try:
                    shown = str(Path(path).relative_to(settings.BASE_DIR))
                except ValueError:
                    shown = str(path)
                sources.append((shown, Path(path).stem, 'Demo recording'))
        for order, (source, name, area) in enumerate(sources):
            Camera.objects.create(code=Camera.next_code(), name=name, pool_area=area,
                                  source=source, sort_order=order)
    site.cameras_seeded = True
    site.save(update_fields=['cameras_seeded'])


def available_video_files():
    """Video files in the project folder, offered as suggestions when adding a camera."""
    base = Path(settings.BASE_DIR)
    return sorted(str(p.relative_to(base)) for ext in ('*.mp4', '*.avi', '*.mov', '*.mkv')
                  for p in base.glob(ext))


def false_alarm_cutoff():
    return timezone.now() - timedelta(days=settings.FALSE_ALARM_RETENTION_DAYS)


def purge_expired_false_alarms():
    """Delete rejected incidents detected more than FALSE_ALARM_RETENTION_DAYS ago,
    together with their screenshot files. Returns (incidents deleted, files deleted)."""
    expired = ViolationIncident.objects.filter(
        review_status=ViolationIncident.REJECTED,
        timestamp__lt=false_alarm_cutoff(),
    )
    paths = set(expired.exclude(screenshot_path='').values_list('screenshot_path', flat=True))
    deleted, _ = expired.delete()

    files = 0
    still_used = set(
        ViolationIncident.objects.filter(screenshot_path__in=paths).values_list('screenshot_path', flat=True)
    )
    for stored in paths - still_used:
        path = resolve_screenshot(stored)
        if path is None:
            continue
        try:
            path.unlink()
            files += 1
        except OSError:
            pass
    return deleted, files


def purge_expired_false_alarms_if_due():
    """Run the purge from a request, at most once every PURGE_INTERVAL_SEC."""
    global _last_purge
    now = time.monotonic()
    if _last_purge and now - _last_purge < PURGE_INTERVAL_SEC:
        return
    with _purge_lock:
        if _last_purge and now - _last_purge < PURGE_INTERVAL_SEC:
            return
        _last_purge = now
    purge_expired_false_alarms()
