import os
from pathlib import Path

from django.core.exceptions import ImproperlyConfigured
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

# Local settings and secrets live in system/.env (git-ignored); see .env.example.
load_dotenv(BASE_DIR / '.env')


def _env_flag(name, default):
    return os.environ.get(name, default).strip().lower() in {'1', 'true', 'yes', 'on'}


def _env_list(name, default):
    return [item.strip() for item in os.environ.get(name, default).split(',') if item.strip()]

# RTSP URL or webcam index for the live camera feed (same source run_detection.py uses).
CAMERA_SOURCE_RAW = os.environ.get('CAMERA_SOURCE', 'none')
try:
    CAMERA_SOURCE = int(CAMERA_SOURCE_RAW)
except ValueError:
    CAMERA_SOURCE = CAMERA_SOURCE_RAW

# Cameras are managed on the Cameras page (admin). On the very first run, CAMERA_SOURCE and
# DEMO_VIDEOS are imported as the starting cameras; after that these two settings are unused.
# DEMO_VIDEOS: comma-separated paths (relative to the project folder or absolute); by
# default every demo*.mp4 in the project folder.
_demo_videos_raw = os.environ.get('DEMO_VIDEOS', '').strip()
if _demo_videos_raw:
    DEMO_VIDEOS = [BASE_DIR / p.strip() for p in _demo_videos_raw.split(',') if p.strip()]
else:
    DEMO_VIDEOS = sorted(BASE_DIR.glob('demo*.mp4'))

# Run the trained YOLO model on the camera feeds and draw its boxes (0 = plain video).
DEMO_DETECTION = os.environ.get('DEMO_DETECTION', '1') == '1'
# Save camera detections as violation incidents so they appear in the alerts and the log.
DEMO_RECORD_VIOLATIONS = os.environ.get('DEMO_RECORD_VIOLATIONS', '1') == '1'

# DEBUG is off unless DJANGO_DEBUG=1 is set (the local .env sets it for development).
DEBUG = _env_flag('DJANGO_DEBUG', '0')

SECRET_KEY = os.environ.get('DJANGO_SECRET_KEY', '')
if not SECRET_KEY:
    if not DEBUG:
        raise ImproperlyConfigured('Set DJANGO_SECRET_KEY (see .env.example) before running with DEBUG off.')
    SECRET_KEY = 'django-insecure-visionpool-local-development-only'

ALLOWED_HOSTS = _env_list('DJANGO_ALLOWED_HOSTS', 'localhost,127.0.0.1')
CSRF_TRUSTED_ORIGINS = _env_list('DJANGO_CSRF_TRUSTED_ORIGINS', '')

# Shared secret the detection script sends (X-API-Key header) to record violations.
# Empty = the API only accepts violations from signed-in dashboard users.
VISIONPOOL_API_KEY = os.environ.get('VISIONPOOL_API_KEY', '')

# Rejected (false-alarm) incidents are deleted this many days after they were detected.
FALSE_ALARM_RETENTION_DAYS = int(os.environ.get('FALSE_ALARM_RETENTION_DAYS', '45'))

# Set DJANGO_HTTPS=1 when the site is served over HTTPS (directly or behind a proxy).
if _env_flag('DJANGO_HTTPS', '0'):
    SECURE_SSL_REDIRECT = True
    SECURE_PROXY_SSL_HEADER = ('HTTP_X_FORWARDED_PROTO', 'https')
    SESSION_COOKIE_SECURE = True
    CSRF_COOKIE_SECURE = True
    SECURE_HSTS_SECONDS = int(os.environ.get('DJANGO_HSTS_SECONDS', '3600'))
SESSION_COOKIE_HTTPONLY = True
X_FRAME_OPTIONS = 'DENY'
SECURE_CONTENT_TYPE_NOSNIFF = True
SECURE_REFERRER_POLICY = 'same-origin'

INSTALLED_APPS = [
    'django.contrib.admin',
    'django.contrib.auth',
    'django.contrib.contenttypes',
    'django.contrib.sessions',
    'django.contrib.messages',
    'django.contrib.staticfiles',
    'dashboard',
]

MIDDLEWARE = [
    'django.middleware.security.SecurityMiddleware',
    'django.contrib.sessions.middleware.SessionMiddleware',
    'django.middleware.common.CommonMiddleware',
    'django.middleware.csrf.CsrfViewMiddleware',
    'django.contrib.auth.middleware.AuthenticationMiddleware',
    'django.contrib.messages.middleware.MessageMiddleware',
    'django.middleware.clickjacking.XFrameOptionsMiddleware',
]

ROOT_URLCONF = 'visionpool.urls'

TEMPLATES = [
    {
        'BACKEND': 'django.template.backends.django.DjangoTemplates',
        'DIRS': [],
        'APP_DIRS': True,
        'OPTIONS': {
            'context_processors': [
                'django.template.context_processors.debug',
                'django.template.context_processors.request',
                'django.contrib.auth.context_processors.auth',
                'django.contrib.messages.context_processors.messages',
                'dashboard.context_processors.visionpool',
            ],
        },
    },
]

WSGI_APPLICATION = 'visionpool.wsgi.application'

# Database: SQLite by default; set DB_ENGINE=postgres (and the DB_* values) in .env
# to use PostgreSQL. See POSTGRES_SETUP.md for the full switch-over steps.
DB_ENGINE = os.environ.get('DB_ENGINE', 'sqlite').strip().lower()
if DB_ENGINE in {'postgres', 'postgresql'}:
    if not os.environ.get('DB_PASSWORD'):
        raise ImproperlyConfigured('DB_ENGINE=postgres needs DB_PASSWORD (and usually DB_NAME/DB_USER) in .env.')
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.postgresql',
            'NAME': os.environ.get('DB_NAME', 'visionpool'),
            'USER': os.environ.get('DB_USER', 'visionpool'),
            'PASSWORD': os.environ['DB_PASSWORD'],
            'HOST': os.environ.get('DB_HOST', 'localhost'),
            'PORT': os.environ.get('DB_PORT', '5432'),
            # Reuse connections for a minute instead of reconnecting on every request.
            'CONN_MAX_AGE': int(os.environ.get('DB_CONN_MAX_AGE', '60')),
            'CONN_HEALTH_CHECKS': True,
            'OPTIONS': {
                'sslmode': os.environ.get('DB_SSLMODE', 'prefer'),
                'connect_timeout': int(os.environ.get('DB_CONNECT_TIMEOUT', '10')),
            },
        },
    }
    # The old SQLite file stays reachable as the 'sqlite' alias so
    # `python manage.py move_to_postgres` can copy its data across. Nothing else uses it.
    _sqlite_source = BASE_DIR / os.environ.get('SQLITE_PATH', 'db.sqlite3')
    if _sqlite_source.is_file():
        DATABASES['sqlite'] = {'ENGINE': 'django.db.backends.sqlite3', 'NAME': _sqlite_source}
elif DB_ENGINE == 'sqlite':
    DATABASES = {
        'default': {
            'ENGINE': 'django.db.backends.sqlite3',
            'NAME': BASE_DIR / os.environ.get('SQLITE_PATH', 'db.sqlite3'),
        }
    }
else:
    raise ImproperlyConfigured(f"DB_ENGINE must be 'sqlite' or 'postgres', not {DB_ENGINE!r}.")

AUTH_PASSWORD_VALIDATORS = [
    {'NAME': 'django.contrib.auth.password_validation.UserAttributeSimilarityValidator'},
    {'NAME': 'django.contrib.auth.password_validation.MinimumLengthValidator'},
    {'NAME': 'django.contrib.auth.password_validation.CommonPasswordValidator'},
    {'NAME': 'django.contrib.auth.password_validation.NumericPasswordValidator'},
]

LANGUAGE_CODE = 'en-us'
TIME_ZONE = 'Asia/Manila'
USE_I18N = True
USE_TZ = True

STATIC_URL = '/static/'
STATIC_ROOT = BASE_DIR / 'staticfiles'

MEDIA_URL = '/screenshots/'
MEDIA_ROOT = BASE_DIR / 'screenshots'

# Resort logo and showcase photos uploaded by administrators. Unlike the screenshots these
# are public: the sign-in page shows them to anyone.
RESORT_MEDIA_URL = '/resort-media/'
RESORT_MEDIA_ROOT = BASE_DIR / 'resort_media'

# Pose model used to find each arm for the two-arm wristband check. Ultralytics downloads
# the default file once on first use (internet needed). Empty = old behaviour: every
# missing_wristband box is recorded directly.
POSE_MODEL_PATH = os.environ.get('POSE_MODEL_PATH', 'yolov8n-pose.pt')

DEFAULT_AUTO_FIELD = 'django.db.models.BigAutoField'

LOGIN_URL = 'login'
LOGIN_REDIRECT_URL = 'dashboard'
LOGOUT_REDIRECT_URL = 'login'
