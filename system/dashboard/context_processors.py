from .forms import POOL_ADMIN_GROUP


def is_pool_admin(user):
    return bool(user and user.is_authenticated and (
        user.is_superuser or user.groups.filter(name=POOL_ADMIN_GROUP).exists()))


def role_label(user):
    return 'Pool administrator' if is_pool_admin(user) else 'Pool staff'


def visionpool(request):
    """Role flags and resort branding for every template (navigation, page headers)."""
    from .models import SiteSettings

    user = getattr(request, 'user', None)
    admin = is_pool_admin(user)
    try:
        site = SiteSettings.load()
    except Exception:   # e.g. before migrations have run
        site = None
    return {
        'is_pool_admin': admin,
        'user_role': role_label(user) if user and user.is_authenticated else '',
        'site': site,
    }
