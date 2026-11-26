import json
import secrets
import time
from datetime import timedelta
from pathlib import Path

import django
from django.conf import settings
from django.contrib.auth import get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm
from django.contrib import messages
from django.core.paginator import Paginator
from django.db.models import Avg, Count, Q
from django.db.models.functions import TruncDate
from django.http import (
    FileResponse, Http404, HttpResponse, HttpResponseForbidden, JsonResponse, StreamingHttpResponse,
)
from django.middleware.csrf import CsrfViewMiddleware
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils import timezone

from .forms import AccountCreationForm, POOL_ADMIN_GROUP, ViolationCustomerForm
from .models import ViolationIncident
from .services import purge_expired_false_alarms_if_due, resolve_screenshot

LOG_PAGE_SIZE = 25


def _is_pool_admin(user):
    return user.is_superuser or user.groups.filter(name=POOL_ADMIN_GROUP).exists()


def _active_incidents():
    """Incidents that count as violations: everything except rejected false alarms."""
    return ViolationIncident.objects.exclude(review_status=ViolationIncident.REJECTED)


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
    return render(request, 'dashboard/login.html', {'form': form})


@require_http_methods(['POST'])
def sign_out(request):
    logout(request)
    return redirect('login')


@login_required
def dashboard(request):
    purge_expired_false_alarms_if_due()
    last = ViolationIncident.objects.order_by('-id').first()
    total_today, avg_conf_today = _today_stats()
    context = {
        'last_violation_id': last.id if last else 0,
        'total_today': total_today,
        'avg_conf_today': avg_conf_today,
        'session_info': _session_info(),
        'is_pool_admin': _is_pool_admin(request.user),
        'demo_videos': [
            {
                'url': reverse('demo_feed', args=[index]),
                'camera_id': f'CAM-{index + 1:02d}',
                'name': path.stem,
            }
            for index, path in enumerate(settings.DEMO_VIDEOS)
            if path.is_file()
        ],
    }
    return render(request, 'dashboard/index.html', context)


@login_required
def analytics(request):
    purge_expired_false_alarms_if_due()
    today = timezone.localdate()
    first_day = today - timedelta(days=6)
    incidents = _active_incidents()
    daily_counts = {
        row['day']: row['total']
        for row in incidents.filter(
            timestamp__date__gte=first_day,
            timestamp__date__lte=today,
        ).annotate(
            day=TruncDate('timestamp', tzinfo=timezone.get_current_timezone()),
        ).values('day').annotate(total=Count('id')).order_by('day')
    }

    type_labels = dict(ViolationIncident.TYPES)
    type_rows = incidents.values('violation_type').annotate(total=Count('id')).order_by('-total')
    chart_type_labels = [
        type_labels.get(row['violation_type'], row['violation_type'].replace('_', ' ').title())
        for row in type_rows
    ]
    week_dates = [first_day + timedelta(days=offset) for offset in range(7)]
    average_confidence = incidents.aggregate(value=Avg('confidence'))['value']

    return render(request, 'dashboard/analytics.html', {
        'is_pool_admin': _is_pool_admin(request.user),
        'total_all': incidents.count(),
        'total_today': incidents.filter(timestamp__date=today).count(),
        'false_alarm_count': ViolationIncident.objects.filter(
            review_status=ViolationIncident.REJECTED).count(),
        'average_confidence': round(average_confidence * 100) if average_confidence is not None else None,
        'camera_count': incidents.values('camera_id').distinct().count(),
        'daily_labels': [f'{day:%b} {day.day}' for day in week_dates],
        'daily_values': [daily_counts.get(day, 0) for day in week_dates],
        'type_labels': chart_type_labels,
        'type_values': [row['total'] for row in type_rows],
    })


def _filtered_incident_page(request, incidents, allowed_statuses):
    """Apply the log's search/type/status filters and pagination."""
    violation_type = request.GET.get('type', '')
    status = request.GET.get('status', '')
    search = request.GET.get('q', '').strip()
    valid_types = {value for value, _ in ViolationIncident.TYPES}

    if violation_type in valid_types:
        incidents = incidents.filter(violation_type=violation_type)
    else:
        violation_type = ''
    if status in {value for value, _ in allowed_statuses}:
        incidents = incidents.filter(review_status=status)
    else:
        status = ''
    if search:
        incidents = incidents.filter(
            Q(cottage_number__icontains=search)
            | Q(customer_name__icontains=search)
            | Q(customer_phone__icontains=search)
            | Q(customer_address__icontains=search)
            | Q(camera_id__icontains=search)
            | Q(notes__icontains=search)
        )

    page = Paginator(incidents, LOG_PAGE_SIZE).get_page(request.GET.get('page'))
    filter_query = request.GET.copy()
    filter_query.pop('page', None)
    return {
        'page': page,
        'incidents': page.object_list,
        'violation_types': ViolationIncident.TYPES,
        'review_statuses': allowed_statuses,
        'selected_type': violation_type,
        'selected_status': status,
        'search': search,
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
        'is_pool_admin': _is_pool_admin(request.user),
    })
    return render(request, 'dashboard/violation_log.html', context)


@login_required
def false_alarms(request):
    if not _is_pool_admin(request.user):
        return HttpResponseForbidden('Only pool administrators can view false alarms.')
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
        'is_pool_admin': True,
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


@login_required
@require_http_methods(['POST'])
def review_violation(request, pk):
    incident = get_object_or_404(ViolationIncident, pk=pk)
    back = 'false_alarms' if request.POST.get('next') == 'false_alarms' else 'violation_log'
    if incident.review_status == ViolationIncident.REJECTED and not _is_pool_admin(request.user):
        return HttpResponseForbidden('Only pool administrators can change a rejected violation.')

    decision = request.POST.get('decision')
    if decision == 'approve':
        incident.review_status = ViolationIncident.APPROVED
    elif decision == 'reject':
        incident.review_status = ViolationIncident.REJECTED
    elif decision == 'reset':
        incident.review_status = ViolationIncident.PENDING
    else:
        messages.error(request, 'Unknown review decision.')
        return _redirect_back(request, back)

    if incident.review_status == ViolationIncident.PENDING:
        incident.reviewed_by, incident.reviewed_at = None, None
    else:
        incident.reviewed_by, incident.reviewed_at = request.user, timezone.now()
    incident.notes = request.POST.get('notes', incident.notes).strip()
    incident.save(update_fields=['review_status', 'reviewed_by', 'reviewed_at', 'notes'])

    if incident.review_status == ViolationIncident.REJECTED:
        text = (f'Violation #{incident.id} rejected as a false alarm. It was moved to False alarms '
                f'and will be deleted on {timezone.localtime(incident.deletes_on):%b %d, %Y}.')
    else:
        text = f'Violation #{incident.id} marked as {incident.get_review_status_display().lower()}.'
    messages.success(request, text)
    return _redirect_back(request, back)


@login_required
@require_http_methods(['POST'])
def update_violation_customer(request, pk):
    incident = get_object_or_404(ViolationIncident, pk=pk)
    form = ViolationCustomerForm(request.POST, instance=incident)
    if form.is_valid():
        form.save()
        messages.success(request, 'Customer details saved.')
    else:
        messages.error(request, 'Customer details were not saved. Check the field lengths and try again.')
    return _redirect_back(request)


@login_required
def manage_accounts(request):
    if not _is_pool_admin(request.user):
        return HttpResponseForbidden('Only pool administrators can manage accounts.')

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
        'is_pool_admin': True,
    })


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


def _mjpeg_frames(cap):
    import cv2

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.3)
                continue
            ok, buf = cv2.imencode('.jpg', frame)
            if not ok:
                continue
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buf.tobytes() + b'\r\n')
    finally:
        cap.release()


@login_required
def video_feed(request):
    import cv2

    cap = cv2.VideoCapture(settings.CAMERA_SOURCE)
    if not cap.isOpened():
        cap.release()
        # A non-image error response makes the dashboard switch to the demo videos.
        return HttpResponse('Camera unavailable.', status=503, content_type='text/plain')
    return StreamingHttpResponse(
        _mjpeg_frames(cap),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )


@login_required
def demo_feed(request, index):
    """MJPEG stream of a demo video, with YOLO detection boxes drawn on it."""
    from .demo_cameras import get_camera

    if index < 0 or index >= len(settings.DEMO_VIDEOS):
        raise Http404('Unknown demo video.')
    if not settings.DEMO_VIDEOS[index].is_file():
        raise Http404('Demo video file not found.')

    camera = get_camera(index)
    camera.ensure_running()
    return StreamingHttpResponse(
        camera.mjpeg_stream(),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )


@login_required
def status_api(request):
    total_today, _ = _today_stats()
    return JsonResponse({
        'status': 'running',
        'model':  _session_info()['model_file'],
        'total_today': total_today,
        'total_all':   _active_incidents().count(),
    })
