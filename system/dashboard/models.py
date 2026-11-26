from django.conf import settings
from django.db import models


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
