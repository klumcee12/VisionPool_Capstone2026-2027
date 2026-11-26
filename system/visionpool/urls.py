from django.contrib import admin
from django.urls import path, include

# Screenshots are not served publicly: staff view them through the login-protected
# violations/<id>/screenshot/ page (dashboard.views.violation_screenshot).
urlpatterns = [
    path('admin/', admin.site.urls),
    path('', include('dashboard.urls')),
]
