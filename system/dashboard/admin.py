from django.contrib import admin
from .models import Camera, ResortPhoto, ReviewAction, SiteSettings, ViolationIncident


@admin.register(ViolationIncident)
class ViolationIncidentAdmin(admin.ModelAdmin):
    list_display  = ('violation_type', 'confidence_pct', 'timestamp', 'camera_id', 'review_status',
                     'reviewed_by', 'reviewed_by_role', 'cottage_number', 'customer_name')
    list_filter   = ('violation_type', 'camera_id', 'review_status', 'reviewed_by_role')
    search_fields = ('violation_type', 'notes', 'cottage_number', 'customer_name', 'customer_phone', 'customer_address')
    ordering      = ('-timestamp',)
    readonly_fields = ('timestamp',)

    def confidence_pct(self, obj):
        return f"{obj.confidence * 100:.0f}%"
    confidence_pct.short_description = 'Confidence'


@admin.register(ReviewAction)
class ReviewActionAdmin(admin.ModelAdmin):
    list_display = ('created_at', 'username', 'role', 'decision', 'violation_type', 'incident')
    list_filter = ('role', 'decision', 'violation_type')
    search_fields = ('username', 'notes')


@admin.register(Camera)
class CameraAdmin(admin.ModelAdmin):
    list_display = ('code', 'name', 'pool_area', 'source', 'enabled')


admin.site.register(SiteSettings)
admin.site.register(ResortPhoto)
