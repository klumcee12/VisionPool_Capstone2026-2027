from django.urls import path
from . import views

urlpatterns = [
    path('login/',              views.sign_in,         name='login'),
    path('logout/',             views.sign_out,        name='logout'),
    path('',                  views.dashboard,      name='dashboard'),
    path('reports/',           views.analytics,       name='analytics'),
    path('violations/',        views.violation_log,   name='violation_log'),
    path('violations/<int:pk>/customer/', views.update_violation_customer, name='update_violation_customer'),
    path('accounts/',          views.manage_accounts,  name='manage_accounts'),
    path('api/violations/',   views.violations_api, name='violations_api'),
    path('api/status/',       views.status_api,     name='status_api'),
    path('video_feed/',       views.video_feed,     name='video_feed'),
]
