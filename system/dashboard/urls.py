from django.urls import path
from . import views

urlpatterns = [
    path('login/',              views.sign_in,         name='login'),
    path('logout/',             views.sign_out,        name='logout'),
    path('',                  views.dashboard,      name='dashboard'),
    path('reports/',           views.analytics,       name='analytics'),
    path('reports/type/<str:vtype>/', views.type_report, name='type_report'),
    path('violations/',        views.violation_log,   name='violation_log'),
    path('false-alarms/',       views.false_alarms,    name='false_alarms'),
    path('violations/<int:pk>/screenshot/', views.violation_screenshot, name='violation_screenshot'),
    path('violations/<int:pk>/review/', views.review_violation, name='review_violation'),
    path('violations/<int:pk>/customer/', views.update_violation_customer, name='update_violation_customer'),
    path('accounts/',          views.manage_accounts,  name='manage_accounts'),
    path('settings/',          views.site_settings,    name='site_settings'),
    path('settings/photos/<int:pk>/delete/', views.delete_photo, name='delete_photo'),
    path('cameras/',           views.manage_cameras,   name='manage_cameras'),
    path('cameras/<int:pk>/edit/',   views.edit_camera,   name='edit_camera'),
    path('cameras/<int:pk>/delete/', views.delete_camera, name='delete_camera'),
    path('cameras/<int:pk>/feed/',   views.camera_feed,   name='camera_feed'),
    path('api/violations/',   views.violations_api, name='violations_api'),
    path('api/detection-config/', views.detection_config_api, name='detection_config_api'),
    path('api/threshold/',    views.threshold_api,  name='threshold_api'),
    path('api/status/',       views.status_api,     name='status_api'),
]
