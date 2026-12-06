from django.conf import settings
from django.contrib import admin
from django.urls import include, path, re_path
from django.views.static import serve


def resort_media(request, path):
    return serve(request, path, document_root=settings.RESORT_MEDIA_ROOT)

# Screenshots are not served publicly: staff view them through the login-protected
# violations/<id>/screenshot/ page (dashboard.views.violation_screenshot).
# The resort logo and showcase photos ARE public: the sign-in page shows them.
urlpatterns = [
    path('admin/', admin.site.urls),
    re_path(r'^resort-media/(?P<path>.+)$', resort_media),
    path('', include('dashboard.urls')),
]
