import os
from datetime import time as dtime
from pathlib import Path

from django.conf import settings
from django.core.files.storage import FileSystemStorage
from django.db import models
from django.utils import timezone

# Resort branding and showcase photos are public (shown on the sign-in page), so they are
# stored apart from the violation screenshots, which stay private under MEDIA_ROOT.
class ResortStorage(FileSystemStorage):
    """Reads RESORT_MEDIA_ROOT/URL on every use, so settings overrides (tests) apply."""

    @property
    def base_location(self):
        return str(settings.RESORT_MEDIA_ROOT)

    @property
    def location(self):
        return os.path.abspath(self.base_location)

    @property
    def base_url(self):
        url = settings.RESORT_MEDIA_URL
        return url if url.endswith('/') else url + '/'


_resort_storage = ResortStorage()


def resort_storage():
    # A callable keeps the absolute folder path out of the migrations.
    return _resort_storage

WEEKDAYS = [(0, 'Mon'), (1, 'Tue'), (2, 'Wed'), (3, 'Thu'), (4, 'Fri'), (5, 'Sat'), (6, 'Sun')]


class ViolationIncident(models.Model):
    # Must match the classes of the trained model (detection/run_detection.py).
    TYPES = [
        ('danger_height',     'Height-to-depth risk (staff review)'),
        ('diving',            'Diving in restricted zone'),
        ('improper_attire',   'Improper attire'),
        ('jumping',           'Prohibited jumping'),
        ('missing_wristband', 'Missing wristband'),
    ]

    PENDING, APPROVED, REJECTED = 'pending', 'approved', 'rejected'
    REVIEW_STATUSES = [
        (PENDING,  'Pending review'),
        (APPROVED, 'Approved'),
        (REJECTED, 'Rejected'),
    ]

    violation_type  = models.CharField(max_length=50, choices=TYPES)
    confidence      = models.FloatField()
    timestamp       = models.DateTimeField(auto_now_add=True)
    screenshot_path = models.CharField(max_length=500, blank=True)
    camera_id       = models.CharField(max_length=50, default='CAM-01')
    notes           = models.TextField(blank=True)
    cottage_number  = models.CharField(max_length=50, blank=True)
    customer_name   = models.CharField(max_length=150, blank=True)
    customer_phone  = models.CharField(max_length=30, blank=True)
    customer_address = models.CharField(max_length=255, blank=True)
    review_status   = models.CharField(max_length=10, choices=REVIEW_STATUSES, default=PENDING, db_index=True)
    reviewed_by     = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True,
                                        on_delete=models.SET_NULL, related_name='reviewed_violations')
    # Role of the reviewer at the time of the decision ('Pool staff' / 'Pool administrator').
    reviewed_by_role = models.CharField(max_length=30, blank=True)
    reviewed_at     = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ['-timestamp']

    @property
    def deletes_on(self):
        """When a rejected (false alarm) incident is removed by the retention purge."""
        from datetime import timedelta
        return self.timestamp + timedelta(days=settings.FALSE_ALARM_RETENTION_DAYS)

    @property
    def confidence_percent(self):
        """Confidence is stored as a 0-1 fraction; this is the 0-100 value for display."""
        return round(self.confidence * 100)

    def __str__(self):
        return f"{self.get_violation_type_display()} @ {self.timestamp:%H:%M:%S}"


class ReviewAction(models.Model):
    """Audit trail: every approve / reject / reset decision, who made it and their role."""
    DECISIONS = [('approve', 'Approved'), ('reject', 'Rejected'), ('reset', 'Reset to pending'),
                 ('details', 'Updated customer details')]

    incident   = models.ForeignKey(ViolationIncident, on_delete=models.CASCADE, related_name='review_actions')
    user       = models.ForeignKey(settings.AUTH_USER_MODEL, null=True, blank=True, on_delete=models.SET_NULL)
    username   = models.CharField(max_length=150)       # kept if the account is deleted later
    role       = models.CharField(max_length=30)
    decision   = models.CharField(max_length=10, choices=DECISIONS)
    violation_type = models.CharField(max_length=50)
    notes      = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.username} ({self.role}) {self.decision} #{self.incident_id}'


class SiteSettings(models.Model):
    """Single row of resort-wide settings edited by pool administrators."""
    AVAILABILITY = [
        ('open',        'Open to guests'),
        ('limited',     'Limited slots'),
        ('full',        'Fully booked'),
        ('maintenance', 'Closed for maintenance'),
    ]

    # Sign-in page showcase
    resort_name   = models.CharField(max_length=120, default='VisionPool Resort')
    tagline       = models.CharField(max_length=200, blank=True, default='Safe swimming, monitored by AI.')
    address       = models.CharField(max_length=255, blank=True)
    contact_phone = models.CharField(max_length=40, blank=True)
    contact_email = models.EmailField(blank=True)
    about         = models.TextField(blank=True)
    logo          = models.ImageField(upload_to='branding/', storage=resort_storage, blank=True)
    availability_status = models.CharField(max_length=12, choices=AVAILABILITY, default='open')
    availability_note   = models.CharField(max_length=255, blank=True)

    # Operating hours: no violations are detected outside them.
    opening_time = models.TimeField(default=dtime(0, 0))
    closing_time = models.TimeField(default=dtime(0, 0))   # same as opening = 24 hours
    open_days    = models.CharField(max_length=7, default='0123456',
                                    help_text='Weekday numbers the pool is open, Monday = 0.')

    # Staff are recognised by uniform colour and never flagged.
    ignore_staff        = models.BooleanField(default=False)
    staff_uniform_color = models.CharField(max_length=7, default='#1d4ed8')

    # Minimum model confidence (0-1) for a detection to be recorded as a violation.
    # Set by administrators with the Threshold slider on the live dashboard.
    confidence_threshold = models.FloatField(default=0.70)

    cameras_seeded = models.BooleanField(default=False)

    class Meta:
        verbose_name = verbose_name_plural = 'Site settings'

    @classmethod
    def load(cls):
        obj, _ = cls.objects.get_or_create(pk=1)
        return obj

    @property
    def open_day_numbers(self):
        return {int(d) for d in self.open_days if d.isdigit()}

    def is_open(self, when=None):
        """True when `when` (default: now, local time) is inside the operating hours.
        A closing time earlier than the opening time means the pool is open past midnight."""
        when = timezone.localtime(when) if when else timezone.localtime()
        start, end, now = self.opening_time, self.closing_time, when.time()
        if start == end:
            return when.weekday() in self.open_day_numbers   # open all day
        if start < end:
            return when.weekday() in self.open_day_numbers and start <= now < end
        # Overnight: after opening belongs to today, before closing belongs to yesterday.
        if now >= start:
            return when.weekday() in self.open_day_numbers
        if now < end:
            return (when.weekday() - 1) % 7 in self.open_day_numbers
        return False

    @property
    def hours_label(self):
        if self.opening_time == self.closing_time:
            return 'Open 24 hours'
        fmt = lambda t: t.strftime('%I:%M %p').lstrip('0')
        return f'{fmt(self.opening_time)} – {fmt(self.closing_time)}'

    @property
    def open_days_label(self):
        days = sorted(self.open_day_numbers)
        if len(days) == 7:
            return 'Daily'
        if not days:
            return 'Closed'
        names = dict(WEEKDAYS)
        return ', '.join(names[d] for d in days)

    def __str__(self):
        return self.resort_name


class ResortPhoto(models.Model):
    image      = models.ImageField(upload_to='photos/', storage=resort_storage)
    caption    = models.CharField(max_length=150, blank=True)
    sort_order = models.PositiveIntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['sort_order', 'id']

    def __str__(self):
        return self.caption or self.image.name


class Camera(models.Model):
    """A monitored pool area. `source` is a webcam index, an RTSP/HTTP URL, or a video file."""
    code       = models.CharField(max_length=20, unique=True)     # CAM-01, CAM-02 ...
    name       = models.CharField(max_length=100)
    pool_area  = models.CharField(max_length=100, blank=True)
    source     = models.CharField(max_length=500)
    enabled    = models.BooleanField(default=True)
    sort_order = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['sort_order', 'code']

    @classmethod
    def next_code(cls):
        used = set(cls.objects.values_list('code', flat=True))
        n = 1
        while f'CAM-{n:02d}' in used:
            n += 1
        return f'CAM-{n:02d}'

    @property
    def parsed_source(self):
        """int for a webcam index, a URL string, or an absolute file path string."""
        raw = self.source.strip()
        if raw.isdigit():
            return int(raw)
        if raw.lower().startswith(('rtsp://', 'rtmp://', 'http://', 'https://')):
            return raw
        path = Path(raw)
        return str(path if path.is_absolute() else settings.BASE_DIR / path)

    @property
    def is_file(self):
        return isinstance(self.parsed_source, str) and not self.parsed_source.lower().startswith(
            ('rtsp://', 'rtmp://', 'http://', 'https://'))

    @property
    def source_kind(self):
        src = self.parsed_source
        if isinstance(src, int):
            return 'Webcam'
        return 'Video file' if self.is_file else 'Network stream'

    def __str__(self):
        return f'{self.code} · {self.name}'
