import json
import time
from datetime import timedelta

from django.conf import settings
from django.contrib.auth import get_user_model, login, logout
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import AuthenticationForm
from django.contrib import messages
from django.db.models import Avg, Count, Q
from django.db.models.functions import TruncDate
from django.http import HttpResponseForbidden, JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.utils.http import url_has_allowed_host_and_scheme
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.utils import timezone

from .forms import AccountCreationForm, POOL_ADMIN_GROUP, ViolationCustomerForm
from .models import ViolationIncident


def _is_pool_admin(user):
    return user.is_superuser or user.groups.filter(name=POOL_ADMIN_GROUP).exists()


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
    last = ViolationIncident.objects.order_by('-id').first()
    today = timezone.localdate()
    context = {
        'last_violation_id': last.id if last else 0,
        'total_today': ViolationIncident.objects.filter(timestamp__date=today).count(),
        'is_pool_admin': _is_pool_admin(request.user),
    }
    return render(request, 'dashboard/index.html', context)


@login_required
def analytics(request):
    today = timezone.localdate()
    first_day = today - timedelta(days=6)
    incidents = ViolationIncident.objects.all()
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
        'average_confidence': round(average_confidence * 100) if average_confidence is not None else None,
        'camera_count': incidents.values('camera_id').distinct().count(),
        'daily_labels': [f'{day:%b} {day.day}' for day in week_dates],
        'daily_values': [daily_counts.get(day, 0) for day in week_dates],
        'type_labels': chart_type_labels,
        'type_values': [row['total'] for row in type_rows],
    })


@login_required
def violation_log(request):
    incidents = ViolationIncident.objects.all()
    violation_type = request.GET.get('type', '')
    search = request.GET.get('q', '').strip()
    valid_types = {value for value, _ in ViolationIncident.TYPES}

    if violation_type in valid_types:
        incidents = incidents.filter(violation_type=violation_type)
    else:
        violation_type = ''
    if search:
        incidents = incidents.filter(
            Q(cottage_number__icontains=search)
            | Q(customer_name__icontains=search)
            | Q(customer_phone__icontains=search)
            | Q(customer_address__icontains=search)
            | Q(camera_id__icontains=search)
        )

    return render(request, 'dashboard/violation_log.html', {
        'incidents': incidents,
        'violation_types': ViolationIncident.TYPES,
        'selected_type': violation_type,
        'search': search,
        'total_count': ViolationIncident.objects.count(),
        'today_count': ViolationIncident.objects.filter(
            timestamp__date=timezone.localdate(),
        ).count(),
        'is_pool_admin': _is_pool_admin(request.user),
    })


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

    query = request.GET.urlencode()
    return redirect(f"{reverse('violation_log')}?{query}" if query else 'violation_log')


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


@csrf_exempt
@require_http_methods(["GET", "POST"])
def violations_api(request):
    if request.method == 'GET':
        if not request.user.is_authenticated:
            return JsonResponse({'error': 'Authentication required.'}, status=401)
        since_id = int(request.GET.get('since_id', 0))
        qs = ViolationIncident.objects.filter(id__gt=since_id).order_by('id')[:50]
        today = timezone.localdate()
        data = [
            {
                'id':        v.id,
                'type':      v.violation_type,
                'label':     v.get_violation_type_display(),
                'confidence': round(v.confidence, 2),
                'timestamp': v.timestamp.strftime('%H:%M:%S'),
                'camera_id': v.camera_id,
            }
            for v in qs
        ]
        return JsonResponse({
            'violations': data,
            'total': ViolationIncident.objects.filter(timestamp__date=today).count(),
        })

    body = json.loads(request.body)
    incident = ViolationIncident.objects.create(
        violation_type=body.get('type', 'running'),
        confidence=float(body.get('confidence', 0.0)),
        screenshot_path=body.get('screenshot_path', ''),
        camera_id=body.get('camera_id', 'CAM-01'),
        cottage_number=body.get('cottage_number') or '',
        customer_name=body.get('customer_name') or '',
        customer_phone=body.get('customer_phone') or '',
        customer_address=body.get('customer_address') or '',
    )
    return JsonResponse({'id': incident.id, 'status': 'created'}, status=201)


def _mjpeg_frames():
    import cv2

    cap = cv2.VideoCapture(settings.CAMERA_SOURCE)
    if not cap.isOpened():
        return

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
    return StreamingHttpResponse(
        _mjpeg_frames(),
        content_type='multipart/x-mixed-replace; boundary=frame',
    )


@login_required
def status_api(request):
    today = timezone.localdate()
    return JsonResponse({
        'status': 'running',
        'model':  'YOLOv8n',
        'total_today': ViolationIncident.objects.filter(timestamp__date=today).count(),
        'total_all':   ViolationIncident.objects.count(),
    })
