import calendar
import json
import secrets
from collections import Counter
from datetime import date, datetime, timedelta
from functools import wraps
from pathlib import Path

import django
from django.conf import settings
from django.contrib import messages
from django.contrib.auth import get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm
from django.core.paginator import Paginator
from django.db.models import Avg, Q
from django.http import (
    FileResponse, Http404, HttpResponseForbidden, JsonResponse, StreamingHttpResponse,
)
from django.middleware.csrf import CsrfViewMiddleware
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods

from detection.run_detection import VIOLATION_HEX
from .context_processors import is_pool_admin as _is_pool_admin, role_label
from .forms import (
    AccountCreationForm, CameraForm, OperatingHoursForm, POOL_ADMIN_GROUP, ResortPhotoForm,
    ResortProfileForm, StaffUniformForm, ViolationCustomerForm,
)
from .models import Camera, ResortPhoto, ReviewAction, SiteSettings, ViolationIncident
from .services import (
    available_video_files, ensure_default_cameras, purge_expired_false_alarms_if_due,
    resolve_screenshot,
)

LOG_PAGE_SIZE = 25
TYPE_TABLE_ROWS = 8

# Report colours: the theme's sky blue first, then the dataviz reference palette's
# validated categorical order. Colour follows the violation type everywhere in the report.
REPORT_COLORS = {
    'danger_height':     '#0284c7',
    'diving':            '#f47230',
    'improper_attire':   '#00b894',
    'jumping':           '#f2a600',
    'missing_wristband': '#ee7fac',
}
TYPE_ICONS = {
    'danger_height':     'ti-ruler-measure',
    'diving':            'ti-arrow-bar-down',
    'improper_attire':   'ti-shirt',
    'jumping':           'ti-run',
    'missing_wristband': 'ti-id-badge-2',
}
PERIODS = [('day', 'Day'), ('week', 'Week'), ('month', 'Month'), ('quarter', 'Quarter'), ('year', 'Year')]


def admin_required(view):
    """Pages only pool administrators may open (staff get a 403)."""
    @login_required
    @wraps(view)
    def wrapper(request, *args, **kwargs):
        if not _is_pool_admin(request.user):
            return HttpResponseForbidden('Only pool administrators can open this page.')
        return view(request, *args, **kwargs)
    return wrapper


def _active_incidents():
    """Incidents that count as violations: everything except rejected false alarms."""
    return ViolationIncident.objects.exclude(review_status=ViolationIncident.REJECTED)


def _approved():
    return ViolationIncident.objects.filter(review_status=ViolationIncident.APPROVED)


def _today_stats():
    today = _active_incidents().filter(timestamp__date=timezone.localdate())
    average = today.aggregate(value=Avg('confidence'))['value']
    return today.count(), (round(average * 100) if average is not None else None)


def _session_info():
    try:
        import cv2
        opencv = cv2.__version__
    except ImportError:
        opencv = 'not installed'
    from detection.run_detection import MODEL_PATH
    return {
        'model_file': Path(MODEL_PATH).name,
        'django_version': django.get_version(),
        'opencv_version': opencv,
        'class_count': len(ViolationIncident.TYPES),
    }


# ---------------------------------------------------------------------------
# Sign-in page: the resort showcase
# ---------------------------------------------------------------------------

def sign_in(request):
    if request.user.is_authenticated:
        return redirect('dashboard')

    form = AuthenticationForm(request, data=request.POST or None)
    form.fields['username'].widget.attrs.update({'autofocus': True, 'autocomplete': 'username'})
    form.fields['password'].widget.attrs.update({'autocomplete': 'current-password'})
    if request.method == 'POST' and form.is_valid():
        login(request, form.get_user())
        next_url = request.GET.get('next', '')
        if url_has_allowed_host_and_scheme(next_url, allowed_hosts={request.get_host()}):
            return redirect(next_url)
        return redirect('dashboard')
    site = SiteSettings.load()
    return render(request, 'dashboard/login.html', {
        'form': form,
        'site': site,
        'photos': ResortPhoto.objects.all(),
        'open_now': site.is_open(),
        # Open the sign-in window straight away for staff sent here from a protected page,
        # after a failed attempt, or from a direct "?signin" link.
        'show_signin': request.method == 'POST' or 'next' in request.GET or 'signin' in request.GET,
    })


@require_http_methods(['POST'])
def sign_out(request):
    logout(request)
    return redirect('login')


# ---------------------------------------------------------------------------
# Live dashboard
# ---------------------------------------------------------------------------

@login_required
def dashboard(request):
    purge_expired_false_alarms_if_due()
    ensure_default_cameras()
    last = ViolationIncident.objects.order_by('-id').first()
    total_today, avg_conf_today = _today_stats()
    site = SiteSettings.load()
    return render(request, 'dashboard/index.html', {
        'last_violation_id': last.id if last else 0,
        'total_today': total_today,
        'avg_conf_today': avg_conf_today,
        'session_info': _session_info(),
        'cameras': Camera.objects.filter(enabled=True),
        'pool_open': site.is_open(),
        'threshold_percent': round(site.confidence_threshold * 100),
        'legend': [(value, label, VIOLATION_HEX[value]) for value, label in ViolationIncident.TYPES],
        'violation_hex': VIOLATION_HEX,
        'pending_count': ViolationIncident.objects.filter(review_status=ViolationIncident.PENDING).count(),
    })


@login_required
def camera_feed(request, pk):
    """MJPEG stream of one camera, with YOLO detection boxes drawn on it."""
    from .cameras import get_worker

    camera = get_object_or_404(Camera, pk=pk, enabled=True)
    worker = get_worker(camera)
    worker.ensure_running()
    return StreamingHttpResponse(
        worker.mjpeg_stream(),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )


# ---------------------------------------------------------------------------
# System report (administrators)
# ---------------------------------------------------------------------------

def _add_months(d, months):
    month = d.month - 1 + months
    year = d.year + month // 12
    month = month % 12 + 1
    return date(year, month, min(d.day, calendar.monthrange(year, month)[1]))


def _period_bounds(period, anchor):
    """(start, end, label) of the calendar period containing `anchor`, end inclusive."""
    if period == 'week':
        start = anchor - timedelta(days=anchor.weekday())
        end = start + timedelta(days=6)
        label = f'{start:%b} {start.day} – {end:%b} {end.day}, {end.year}'
    elif period == 'month':
        start = anchor.replace(day=1)
        end = anchor.replace(day=calendar.monthrange(anchor.year, anchor.month)[1])
        label = f'{anchor:%B %Y}'
    elif period == 'quarter':
        q = (anchor.month - 1) // 3
        start = date(anchor.year, 3 * q + 1, 1)
        end = _add_months(start, 3) - timedelta(days=1)
        label = f'Q{q + 1} {anchor.year} ({start:%b}–{end:%b})'
    elif period == 'year':
        start, end, label = date(anchor.year, 1, 1), date(anchor.year, 12, 31), str(anchor.year)
    else:
        start = end = anchor
        label = f'{anchor:%A, %B} {anchor.day}, {anchor.year}'
    return start, end, label


def _period_context(request):
    period = request.GET.get('period', 'day')
    if period not in dict(PERIODS):
        period = 'day'
    today = timezone.localdate()
    try:
        anchor = date.fromisoformat(request.GET.get('date', ''))
    except ValueError:
        anchor = today
    anchor = min(anchor, today)
    start, end, label = _period_bounds(period, anchor)
    prev_anchor = start - timedelta(days=1)
    next_anchor = end + timedelta(days=1)
    return {
        'period': period,
        'periods': PERIODS,
        'anchor': anchor,
        'start': start,
        'end': end,
        'period_label': label,
        'prev_date': prev_anchor.isoformat(),
        'next_date': next_anchor.isoformat() if next_anchor <= today else '',
        'is_current': end >= today,
        'period_query': f'period={period}&date={anchor.isoformat()}',
    }


def _trend_buckets(period, start, end, anchor):
    """Buckets for the trend bar chart: [(first day, last day, label)]."""
    if period == 'day':      # the 7 days ending on the chosen day
        days = [anchor - timedelta(days=offset) for offset in range(6, -1, -1)]
        return [(d, d, f'{d:%b} {d.day}') for d in days]
    if period in ('week', 'month'):
        days = [start + timedelta(days=i) for i in range((end - start).days + 1)]
        fmt = (lambda d: f'{d:%a} {d.day}') if period == 'week' else (lambda d: str(d.day))
        return [(d, d, fmt(d)) for d in days]
    if period == 'quarter':  # weeks, Monday to Sunday, clipped to the quarter
        buckets, d = [], start
        while d <= end:
            week_end = min(d + timedelta(days=6 - d.weekday()), end)
            buckets.append((d, week_end, f'{d:%b} {d.day}'))
            d = week_end + timedelta(days=1)
        return buckets
    return [(date(start.year, m, 1), _add_months(date(start.year, m, 1), 1) - timedelta(days=1),
             calendar.month_abbr[m]) for m in range(1, 13)]


def _local_days(qs):
    return [timezone.localtime(ts).date() for ts in qs.values_list('timestamp', flat=True)]


def _hour_counts(qs):
    counts = Counter(timezone.localtime(ts).hour for ts in qs.values_list('timestamp', flat=True))
    return [counts.get(h, 0) for h in range(24)]


HOUR_LABELS = [f'{(h % 12) or 12} {"AM" if h < 12 else "PM"}' for h in range(24)]


def _chart_data(qs, ctx):
    """Trend bars and hour-of-day line for a queryset already limited to approved incidents."""
    buckets = _trend_buckets(ctx['period'], ctx['start'], ctx['end'], ctx['anchor'])
    days = Counter(_local_days(qs.filter(timestamp__date__range=(buckets[0][0], buckets[-1][1]))))
    trend_values = [sum(n for day, n in days.items() if a <= day <= b) for a, b, _ in buckets]
    in_period = qs.filter(timestamp__date__range=(ctx['start'], ctx['end']))
    hours = _hour_counts(in_period)
    busiest = max(range(24), key=lambda h: hours[h]) if any(hours) else None
    titles = {'day': 'Last 7 days', 'week': 'Each day this week', 'month': 'Each day of the month',
              'quarter': 'Each week of the quarter', 'year': 'Each month of the year'}
    return {
        'trend_title': titles[ctx['period']],
        'trend_labels': [label for _, _, label in buckets],
        'trend_values': trend_values,
        'hour_labels': HOUR_LABELS,
        'hour_values': hours,
        'busiest_hour': (f'{HOUR_LABELS[busiest]}–{HOUR_LABELS[(busiest + 1) % 24]}'
                         if busiest is not None else None),
    }


def _percent(value):
    return round(value * 100) if value is not None else None


@admin_required
def analytics(request):
    purge_expired_false_alarms_if_due()
    ctx = _period_context(request)
    span = (ctx['start'], ctx['end'])
    approved = _approved().filter(timestamp__date__range=span)
    pending = ViolationIncident.objects.filter(review_status=ViolationIncident.PENDING)
    pending_in_period = pending.filter(timestamp__date__range=span)

    # Previous period of the same length, for the comparison line on the first card.
    prev_start, prev_end, _ = _period_bounds(ctx['period'], ctx['start'] - timedelta(days=1))
    previous_total = _approved().filter(timestamp__date__range=(prev_start, prev_end)).count()

    type_labels = dict(ViolationIncident.TYPES)
    counts = Counter(approved.values_list('violation_type', flat=True))
    type_sections = []
    for value, label in ViolationIncident.TYPES:
        rows = approved.filter(violation_type=value).select_related('reviewed_by')
        type_sections.append({
            'value': value,
            'label': label,
            'color': REPORT_COLORS[value],
            'icon': TYPE_ICONS[value],
            'count': counts.get(value, 0),
            'rows': list(rows[:TYPE_TABLE_ROWS]),
            'url': f"{reverse('type_report', args=[value])}?{ctx['period_query']}",
        })
    chart_types = [s for s in type_sections if s['count']]

    ctx.update(_chart_data(_approved(), ctx))
    ctx.update({
        'total_approved': approved.count(),
        'previous_total': previous_total,
        'pending_period': pending_in_period.count(),
        'pending_all': pending.count(),
        'false_alarm_count': ViolationIncident.objects.filter(
            review_status=ViolationIncident.REJECTED, timestamp__date__range=span).count(),
        'average_confidence': _percent(approved.aggregate(value=Avg('confidence'))['value']),
        'camera_count': approved.values('camera_id').distinct().count(),
        'type_sections': type_sections,
        'type_chart': {
            'labels': [s['label'] for s in chart_types],
            'values': [s['count'] for s in chart_types],
            'colors': [s['color'] for s in chart_types],
            'urls': [s['url'] for s in chart_types],
        },
        'type_labels': type_labels,
    })
    return render(request, 'dashboard/analytics.html', ctx)


@admin_required
def type_report(request, vtype):
    labels = dict(ViolationIncident.TYPES)
    if vtype not in labels:
        raise Http404('Unknown violation type.')
    ctx = _period_context(request)
    span = (ctx['start'], ctx['end'])
    of_type = _approved().filter(violation_type=vtype)
    in_period = of_type.filter(timestamp__date__range=span).select_related('reviewed_by')
    page = Paginator(in_period, LOG_PAGE_SIZE).get_page(request.GET.get('page'))

    ctx.update(_chart_data(of_type, ctx))
    ctx.update({
        'vtype': vtype,
        'label': labels[vtype],
        'color': REPORT_COLORS[vtype],
        'icon': TYPE_ICONS[vtype],
        'total_period': in_period.count(),
        'total_all': of_type.count(),
        'pending_type': ViolationIncident.objects.filter(
            review_status=ViolationIncident.PENDING, violation_type=vtype).count(),
        'average_confidence': _percent(in_period.aggregate(value=Avg('confidence'))['value']),
        'camera_rows': Counter(in_period.values_list('camera_id', flat=True)).most_common(),
        'page': page,
        'other_types': [(v, l) for v, l in ViolationIncident.TYPES if v != vtype],
    })
    return render(request, 'dashboard/type_report.html', ctx)


# ---------------------------------------------------------------------------
# Violation review (staff and administrators)
# ---------------------------------------------------------------------------

NEEDS_DETAILS = 'needs_details'


def _missing_details_q():
    """Approved violations still missing the cottage, payer name or address."""
    return Q(cottage_number='') | Q(customer_name='') | Q(customer_address='')


def _filtered_incident_page(request, incidents, allowed_statuses):
    """Apply the log's search / type / status / date filters and pagination."""
    violation_type = request.GET.get('type', '')
    status = request.GET.get('status', '')
    search = request.GET.get('q', '').strip()
    valid_types = {value for value, _ in ViolationIncident.TYPES}

    if violation_type in valid_types:
        incidents = incidents.filter(violation_type=violation_type)
    else:
        violation_type = ''
    if status == NEEDS_DETAILS and allowed_statuses:
        incidents = incidents.filter(review_status=ViolationIncident.APPROVED).filter(_missing_details_q())
    elif status in {value for value, _ in allowed_statuses}:
        incidents = incidents.filter(review_status=status)
    else:
        status = ''

    dates = {}
    for key in ('date_from', 'date_to'):
        try:
            dates[key] = date.fromisoformat(request.GET.get(key, ''))
        except ValueError:
            dates[key] = None
    if dates['date_from']:
        incidents = incidents.filter(timestamp__date__gte=dates['date_from'])
    if dates['date_to']:
        incidents = incidents.filter(timestamp__date__lte=dates['date_to'])

    if search:
        query = (Q(cottage_number__icontains=search)
                 | Q(customer_name__icontains=search)
                 | Q(customer_phone__icontains=search)
                 | Q(customer_address__icontains=search)
                 | Q(camera_id__icontains=search)
                 | Q(notes__icontains=search)
                 | Q(reviewed_by__username__icontains=search))
        if search.lstrip('#').isdigit():
            query |= Q(pk=int(search.lstrip('#')))
        incidents = incidents.filter(query)

    page = Paginator(incidents, LOG_PAGE_SIZE).get_page(request.GET.get('page'))
    filter_query = request.GET.copy()
    filter_query.pop('page', None)
    statuses = list(allowed_statuses)
    if allowed_statuses:
        statuses.append((NEEDS_DETAILS, 'Approved – customer details missing'))
    return {
        'page': page,
        'incidents': page.object_list,
        'violation_types': ViolationIncident.TYPES,
        'review_statuses': statuses,
        'selected_type': violation_type,
        'selected_status': status,
        'search': search,
        'date_from': dates['date_from'],
        'date_to': dates['date_to'],
        'filtered': bool(violation_type or status or search or dates['date_from'] or dates['date_to']),
        'filter_query': filter_query.urlencode(),
    }


@login_required
def violation_log(request):
    purge_expired_false_alarms_if_due()
    statuses = [s for s in ViolationIncident.REVIEW_STATUSES if s[0] != ViolationIncident.REJECTED]
    context = _filtered_incident_page(
        request, _active_incidents().select_related('reviewed_by'), statuses)
    context.update({
        'mode': 'log',
        'total_count': _active_incidents().count(),
        'today_count': _active_incidents().filter(timestamp__date=timezone.localdate()).count(),
        'pending_count': ViolationIncident.objects.filter(review_status=ViolationIncident.PENDING).count(),
        'needs_details_count': ViolationIncident.objects.filter(
            review_status=ViolationIncident.APPROVED).filter(_missing_details_q()).count(),
    })
    return render(request, 'dashboard/violation_log.html', context)


@admin_required
def false_alarms(request):
    purge_expired_false_alarms_if_due()
    rejected = ViolationIncident.objects.filter(
        review_status=ViolationIncident.REJECTED).select_related('reviewed_by')
    context = _filtered_incident_page(request, rejected, [])
    soon = timezone.now() - timedelta(days=settings.FALSE_ALARM_RETENTION_DAYS - 7)
    context.update({
        'mode': 'false_alarms',
        'total_count': rejected.count(),
        'expiring_count': rejected.filter(timestamp__lt=soon).count(),
        'retention_days': settings.FALSE_ALARM_RETENTION_DAYS,
    })
    return render(request, 'dashboard/violation_log.html', context)


def _redirect_back(request, target='violation_log'):
    query = request.GET.urlencode()
    return redirect(f"{reverse(target)}?{query}" if query else target)


@login_required
def violation_screenshot(request, pk):
    incident = get_object_or_404(ViolationIncident, pk=pk)
    if incident.review_status == ViolationIncident.REJECTED and not _is_pool_admin(request.user):
        raise Http404('Screenshot not found.')
    path = resolve_screenshot(incident.screenshot_path)
    if path is None:
        raise Http404('Screenshot not found.')
    return FileResponse(open(path, 'rb'), content_type='image/jpeg')


REQUIRED_FOR_APPROVAL = {
    'cottage_number': 'cottage number',
    'customer_name': 'name of the payer / violator',
    'customer_address': 'address',
}


def _log_review(request, incident, decision, role):
    ReviewAction.objects.create(
        incident=incident, user=request.user, username=request.user.get_username(), role=role,
        decision=decision, violation_type=incident.violation_type, notes=incident.notes,
    )


def _details_summary(incident):
    parts = [f'Cottage {incident.cottage_number}' if incident.cottage_number else '',
             incident.customer_name, incident.customer_address, incident.customer_phone]
    return ' · '.join(p for p in parts if p)


@login_required
@require_http_methods(['POST'])
def review_violation(request, pk):
    """Approve / reject / reset a detection, or save the violator's details.

    The review window sends the cottage number, payer name, address and telephone with
    the decision, so the details are always stored on the violation being reviewed.
    Approving needs the cottage number, payer name and address (telephone is optional).
    """
    incident = get_object_or_404(ViolationIncident, pk=pk)
    back = 'false_alarms' if request.POST.get('next') == 'false_alarms' else 'violation_log'
    if incident.review_status == ViolationIncident.REJECTED and not _is_pool_admin(request.user):
        return HttpResponseForbidden('Only pool administrators can change a rejected violation.')

    decision = request.POST.get('decision')
    if decision not in {'approve', 'reject', 'reset', 'details'}:
        messages.error(request, 'Unknown review decision.')
        return _redirect_back(request, back)

    sent_details = any(field in request.POST for field in ViolationCustomerForm.Meta.fields)
    if sent_details:
        form = ViolationCustomerForm(
            {f: request.POST.get(f, getattr(incident, f)).strip() for f in ViolationCustomerForm.Meta.fields},
            instance=incident)
        if not form.is_valid():
            messages.error(request, f'Violation #{incident.id} was not saved: one of the customer '
                                    'details is too long.')
            return _redirect_back(request, back)
        form.save(commit=False)   # copies the cleaned values onto `incident`

    if decision == 'approve':
        missing = [label for field, label in REQUIRED_FOR_APPROVAL.items() if not getattr(incident, field)]
        if missing:
            messages.error(request, f'Violation #{incident.id} was not approved. Ask the guest and enter '
                                    f'the {", ".join(missing)} first.')
            return _redirect_back(request, back)

    role = role_label(request.user)
    fields = list(ViolationCustomerForm.Meta.fields) if sent_details else []
    if decision != 'details':
        incident.review_status = {'approve': ViolationIncident.APPROVED, 'reject': ViolationIncident.REJECTED,
                                  'reset': ViolationIncident.PENDING}[decision]
        if incident.review_status == ViolationIncident.PENDING:
            incident.reviewed_by, incident.reviewed_at, incident.reviewed_by_role = None, None, ''
        else:
            incident.reviewed_by, incident.reviewed_at = request.user, timezone.now()
            incident.reviewed_by_role = role
        incident.notes = request.POST.get('notes', incident.notes).strip()
        fields += ['review_status', 'reviewed_by', 'reviewed_at', 'reviewed_by_role', 'notes']
    elif 'notes' in request.POST:
        incident.notes = request.POST['notes'].strip()
        fields.append('notes')
    if fields:
        incident.save(update_fields=fields)
    _log_review(request, incident, decision, role)

    if decision == 'reject':
        text = (f'Violation #{incident.id} rejected as a false alarm. It was moved to False alarms '
                f'and will be deleted on {timezone.localtime(incident.deletes_on):%b %d, %Y}.')
    elif decision == 'approve':
        text = f'Violation #{incident.id} approved — {_details_summary(incident)}.'
    elif decision == 'details':
        text = f'Details saved for violation #{incident.id}: {_details_summary(incident) or "cleared"}.'
    else:
        text = f'Violation #{incident.id} marked as pending review.'
    messages.success(request, text)
    return _redirect_back(request, back)


@login_required
@require_http_methods(['POST'])
def update_violation_customer(request, pk):
    incident = get_object_or_404(ViolationIncident, pk=pk)
    if incident.review_status == ViolationIncident.REJECTED and not _is_pool_admin(request.user):
        return HttpResponseForbidden('Only pool administrators can change a rejected violation.')
    form = ViolationCustomerForm(request.POST, instance=incident)
    if form.is_valid():
        form.save()
        _log_review(request, incident, 'details', role_label(request.user))
        messages.success(request, f'Details saved for violation #{incident.id}.')
    else:
        messages.error(request, 'Customer details were not saved. Check the field lengths and try again.')
    return _redirect_back(request)


# ---------------------------------------------------------------------------
# Administration: accounts, resort settings, cameras
# ---------------------------------------------------------------------------

@admin_required
def manage_accounts(request):
    form = AccountCreationForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        form.save()
        return redirect('manage_accounts')

    users = list(
        get_user_model().objects.prefetch_related('groups').order_by('username')
    )
    for user in users:
        user.pool_role = 'Pool administrator' if (
            user.is_superuser or POOL_ADMIN_GROUP in {group.name for group in user.groups.all()}
        ) else 'Pool staff'
    return render(request, 'dashboard/accounts.html', {
        'form': form,
        'users': users,
        'recent_reviews': ReviewAction.objects.select_related('incident')[:15],
    })


@admin_required
def site_settings(request):
    site = SiteSettings.load()
    section = request.POST.get('section') if request.method == 'POST' else None
    forms = {
        'profile': ResortProfileForm(instance=site, prefix='profile'),
        'hours': OperatingHoursForm(instance=site, prefix='hours'),
        'staff': StaffUniformForm(instance=site, prefix='staff'),
        'photo': ResortPhotoForm(prefix='photo'),
    }
    form_classes = {'profile': ResortProfileForm, 'hours': OperatingHoursForm,
                    'staff': StaffUniformForm, 'photo': ResortPhotoForm}
    done = {'profile': 'Resort profile saved. The sign-in page now shows the changes.',
            'hours': 'Operating hours saved. Cameras pick up the change within 15 seconds.',
            'staff': 'Staff uniform setting saved.',
            'photo': 'Photo added to the sign-in page.'}
    if section in form_classes:
        kwargs = {'prefix': section, 'data': request.POST, 'files': request.FILES}
        if section != 'photo':
            kwargs['instance'] = site
        form = form_classes[section](**kwargs)
        if form.is_valid():
            if section == 'photo':
                photo = form.save(commit=False)
                photo.sort_order = ResortPhoto.objects.count()
                photo.save()
            else:
                form.save()
            messages.success(request, done[section])
            return redirect(f"{reverse('site_settings')}#{section}")
        forms[section] = form
        messages.error(request, 'Please fix the highlighted fields.')
    return render(request, 'dashboard/settings.html', {
        **{f'{name}_form': f for name, f in forms.items()},
        'photos': ResortPhoto.objects.all(),
        'open_now': site.is_open(),
    })


@admin_required
@require_http_methods(['POST'])
def delete_photo(request, pk):
    photo = get_object_or_404(ResortPhoto, pk=pk)
    photo.image.delete(save=False)
    photo.delete()
    messages.success(request, 'Photo removed.')
    return redirect(f"{reverse('site_settings')}#photos")


@admin_required
def manage_cameras(request):
    ensure_default_cameras()
    form = CameraForm(request.POST or None)
    if request.method == 'POST' and form.is_valid():
        camera = form.save(commit=False)
        camera.code = Camera.next_code()
        camera.sort_order = Camera.objects.count()
        camera.save()
        messages.success(request, f'{camera.code} · {camera.name} added. It appears on the live dashboard.')
        return redirect('manage_cameras')
    return render(request, 'dashboard/cameras.html', {
        'form': form,
        'cameras': Camera.objects.all(),
        'video_files': available_video_files(),
    })


@admin_required
@require_http_methods(['POST'])
def edit_camera(request, pk):
    from .cameras import stop_worker

    camera = get_object_or_404(Camera, pk=pk)
    form = CameraForm(request.POST, instance=camera)
    if form.is_valid():
        form.save()
        stop_worker(camera.pk)   # restarted with the new source on the next view
        messages.success(request, f'{camera.code} saved.')
    else:
        errors = '; '.join(e for errs in form.errors.values() for e in errs)
        messages.error(request, f'{camera.code} was not saved: {errors}')
    return redirect('manage_cameras')


@admin_required
@require_http_methods(['POST'])
def delete_camera(request, pk):
    from .cameras import stop_worker

    camera = get_object_or_404(Camera, pk=pk)
    stop_worker(camera.pk)
    camera.delete()
    messages.success(request, f'{camera.code} · {camera.name} removed. Its past violations stay in the log.')
    return redirect('manage_cameras')


# ---------------------------------------------------------------------------
# JSON API
# ---------------------------------------------------------------------------

def _valid_api_key(request):
    expected = settings.VISIONPOOL_API_KEY
    supplied = request.headers.get('X-API-Key', '')
    return bool(expected) and secrets.compare_digest(supplied.encode(), expected.encode())


def _csrf_rejection(request):
    """CSRF check for dashboard (session) POSTs; the view is csrf_exempt for the API key path."""
    return CsrfViewMiddleware(lambda req: None).process_view(request, None, (), {})


def _text(body, key, max_length, default=''):
    value = body.get(key)
    return str(value)[:max_length] if value not in (None, '') else default


@csrf_exempt
@require_http_methods(["GET", "POST"])
def violations_api(request):
    if request.method == 'GET':
        if not request.user.is_authenticated:
            return JsonResponse({'error': 'Authentication required.'}, status=401)
        try:
            since_id = int(request.GET.get('since_id', 0))
        except ValueError:
            return JsonResponse({'error': 'since_id must be a whole number.'}, status=400)
        qs = ViolationIncident.objects.filter(id__gt=since_id).order_by('id')[:50]
        data = [
            {
                'id':        v.id,
                'type':      v.violation_type,
                'label':     v.get_violation_type_display(),
                'confidence': round(v.confidence, 2),
                'timestamp': timezone.localtime(v.timestamp).strftime('%H:%M:%S'),
                'camera_id': v.camera_id,
                'has_screenshot': bool(v.screenshot_path),
            }
            for v in qs
        ]
        total_today, avg_conf_today = _today_stats()
        return JsonResponse({
            'violations': data,
            'total': total_today,
            'avg_confidence_today': avg_conf_today,
            'pool_open': SiteSettings.load().is_open(),
            'pending': ViolationIncident.objects.filter(review_status=ViolationIncident.PENDING).count(),
        })

    # Recording a violation: the detection script authenticates with the shared API key;
    # signed-in dashboard users may also post (with a CSRF token).
    if not _valid_api_key(request):
        if not request.user.is_authenticated:
            return JsonResponse({'error': 'A valid X-API-Key header is required.'}, status=401)
        if _csrf_rejection(request) is not None:
            return JsonResponse({'error': 'CSRF check failed.'}, status=403)

    try:
        body = json.loads(request.body)
        confidence = float(body.get('confidence', 0.0))
    except (ValueError, TypeError, AttributeError):
        return JsonResponse({'error': 'Send a JSON object with a numeric confidence.'}, status=400)
    if body.get('type') not in {value for value, _ in ViolationIncident.TYPES}:
        return JsonResponse({'error': f"Unknown violation type: {body.get('type')!r}."}, status=400)
    if not 0.0 <= confidence <= 1.0:
        return JsonResponse({'error': 'confidence must be a fraction between 0 and 1.'}, status=400)
    if not SiteSettings.load().is_open():
        return JsonResponse({'error': 'The pool is closed: violations are not recorded outside '
                                      'the operating hours.', 'status': 'closed'}, status=409)
    incident = ViolationIncident.objects.create(
        violation_type=body['type'],
        confidence=confidence,
        screenshot_path=_text(body, 'screenshot_path', 500),
        camera_id=_text(body, 'camera_id', 50, 'CAM-01'),
        cottage_number=_text(body, 'cottage_number', 50),
        customer_name=_text(body, 'customer_name', 150),
        customer_phone=_text(body, 'customer_phone', 30),
        customer_address=_text(body, 'customer_address', 255),
    )
    return JsonResponse({'id': incident.id, 'status': 'created'}, status=201)


def detection_config_api(request):
    """Settings the standalone detection script needs: operating hours and staff uniform."""
    if not (_valid_api_key(request) or request.user.is_authenticated):
        return JsonResponse({'error': 'A valid X-API-Key header is required.'}, status=401)
    site = SiteSettings.load()
    return JsonResponse({
        'is_open': site.is_open(),
        'opening_time': site.opening_time.strftime('%H:%M'),
        'closing_time': site.closing_time.strftime('%H:%M'),
        'open_days': site.open_days,
        'ignore_staff': site.ignore_staff,
        'staff_uniform_color': site.staff_uniform_color,
        'confidence_threshold': site.confidence_threshold,
    })


THRESHOLD_MIN, THRESHOLD_MAX = 50, 95   # percent, same range as the dashboard slider


@admin_required
@require_http_methods(['POST'])
def threshold_api(request):
    """Save the detection confidence threshold (percent) from the dashboard slider."""
    try:
        percent = int(json.loads(request.body).get('percent'))
    except (ValueError, TypeError, AttributeError):
        return JsonResponse({'error': 'Send {"percent": 50-95}.'}, status=400)
    if not THRESHOLD_MIN <= percent <= THRESHOLD_MAX:
        return JsonResponse({'error': f'The threshold must be {THRESHOLD_MIN}-{THRESHOLD_MAX}%.'}, status=400)
    site = SiteSettings.load()
    site.confidence_threshold = percent / 100
    site.save(update_fields=['confidence_threshold'])
    return JsonResponse({'percent': percent})


@login_required
def status_api(request):
    total_today, _ = _today_stats()
    return JsonResponse({
        'status': 'running',
        'model':  _session_info()['model_file'],
        'total_today': total_today,
        'total_all':   _active_incidents().count(),
        'pool_open': SiteSettings.load().is_open(),
    })
