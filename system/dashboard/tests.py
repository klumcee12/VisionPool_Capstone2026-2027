import json

from django.contrib.auth.models import Group, User
from django.test import TestCase, override_settings

from .forms import POOL_ADMIN_GROUP
from .models import ViolationIncident

# Violator details staff collect from the guest when approving.
DETAILS = {'cottage_number': 'C-12', 'customer_name': 'Juan Dela Cruz',
           'customer_address': 'Brgy. Pansol, Calamba, Laguna', 'customer_phone': ''}


class AuthenticationAndReportsTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser(
            username='pool_admin',
            email='admin@example.com',
            password='SecureAdmin2026!Access',
        )
        self.staff = User.objects.create_user(
            username='pool_staff',
            password='SecureStaff2026!Access',
        )

    def test_dashboard_redirects_to_login_for_anonymous_users(self):
        response = self.client.get('/')

        self.assertRedirects(response, '/login/?next=/')
        landing = self.client.get('/login/')
        self.assertEqual(landing.status_code, 200)
        self.assertFalse(landing.context['show_signin'])          # guests see the showcase
        self.assertTrue(self.client.get('/login/?next=/').context['show_signin'])
        bad = self.client.post('/login/', {'username': 'pool_staff', 'password': 'wrong'})
        self.assertTrue(bad.context['show_signin'])               # error stays visible

    def test_staff_can_sign_in_and_open_dashboard(self):
        response = self.client.post('/login/', {
            'username': 'pool_staff',
            'password': 'SecureStaff2026!Access',
        })

        self.assertRedirects(response, '/')
        self.assertContains(self.client.get('/'), 'Pool staff')

    def test_only_administrators_can_manage_accounts(self):
        self.client.force_login(self.staff)
        self.assertEqual(self.client.get('/accounts/').status_code, 403)

        self.client.force_login(self.admin)
        self.assertContains(self.client.get('/accounts/'), 'Create account')
        response = self.client.post('/accounts/', {
            'username': 'new_guard',
            'email': 'guard@example.com',
            'role': 'staff',
            'password1': 'PoolGuard2026!Password',
            'password2': 'PoolGuard2026!Password',
        })

        self.assertRedirects(response, '/accounts/')
        self.assertTrue(User.objects.filter(username='new_guard').exists())

    def test_administrator_accounts_receive_admin_group(self):
        self.client.force_login(self.admin)
        response = self.client.post('/accounts/', {
            'username': 'new_manager',
            'email': 'manager@example.com',
            'role': 'admin',
            'password1': 'PoolManager2026!Password',
            'password2': 'PoolManager2026!Password',
        })

        self.assertRedirects(response, '/accounts/')
        manager = User.objects.get(username='new_manager')
        self.assertTrue(manager.groups.filter(name=POOL_ADMIN_GROUP).exists())
        self.assertTrue(Group.objects.filter(name=POOL_ADMIN_GROUP).exists())
        self.client.force_login(manager)
        self.assertEqual(self.client.get('/accounts/').status_code, 200)

    def test_report_counts_approved_only_and_is_admin_only(self):
        approved = ViolationIncident.APPROVED
        ViolationIncident.objects.create(violation_type='jumping', confidence=0.8,
                                         camera_id='CAM-01', review_status=approved)
        ViolationIncident.objects.create(violation_type='diving', confidence=0.6,
                                         camera_id='CAM-02', review_status=approved)
        ViolationIncident.objects.create(violation_type='diving', confidence=0.9)   # pending

        self.assertEqual(self.client.get('/api/violations/').status_code, 401)
        self.client.force_login(self.staff)
        self.assertEqual(self.client.get('/reports/').status_code, 403)

        self.client.force_login(self.admin)
        response = self.client.get('/reports/')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['period'], 'day')
        self.assertEqual(response.context['total_approved'], 2)
        self.assertEqual(response.context['pending_period'], 1)
        self.assertEqual(response.context['camera_count'], 2)
        self.assertEqual(response.context['average_confidence'], 70)
        self.assertEqual(response.context['trend_values'][-1], 2)
        self.assertEqual(sum(response.context['hour_values']), 2)
        counts = {s['value']: s['count'] for s in response.context['type_sections']}
        self.assertEqual(counts, {'danger_height': 0, 'diving': 1, 'improper_attire': 0,
                                  'jumping': 1, 'missing_wristband': 0})
        self.assertEqual(len(response.context['type_chart']['urls']), 2)
        self.assertIn('/reports/type/diving/', response.context['type_chart']['urls'][0])

    def test_violation_log_shows_customer_details_and_supports_search(self):
        incident = ViolationIncident.objects.create(
            violation_type='running',
            confidence=0.91,
            cottage_number='C-12',
            customer_name='Jordan Lee',
            customer_phone='555-0104',
            customer_address='12 Bay Street',
        )
        self.client.force_login(self.staff)

        response = self.client.get('/violations/')
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, 'C-12')
        self.assertContains(response, 'Jordan Lee')
        self.assertContains(response, '555-0104')
        self.assertContains(response, '12 Bay Street')
        self.assertEqual(response.context['total_count'], 1)

        response = self.client.get('/violations/?q=Jordan')
        self.assertEqual(len(response.context['incidents']), 1)
        response = self.client.get('/violations/?q=Not%20a%20guest')
        self.assertEqual(len(response.context['incidents']), 0)

        response = self.client.post(f'/violations/{incident.id}/customer/?q=Jordan', {
            'cottage_number': 'C-13',
            'customer_name': 'Jordan Lee',
            'customer_phone': '555-0199',
            'customer_address': '13 Bay Street',
        })
        self.assertRedirects(response, '/violations/?q=Jordan')
        incident.refresh_from_db()
        self.assertEqual(incident.cottage_number, 'C-13')
        self.assertEqual(incident.customer_phone, '555-0199')

    @override_settings(VISIONPOOL_API_KEY='test-key')
    def test_violation_api_accepts_optional_customer_details(self):
        response = self.client.post(
            '/api/violations/',
            HTTP_X_API_KEY='test-key',
            data=json.dumps({
                'type': 'jumping',
                'confidence': 0.87,
                'cottage_number': 'A-7',
                'customer_name': 'Alex Morgan',
                'customer_phone': '555-0123',
                'customer_address': '7 Palm Road',
            }),
            content_type='application/json',
        )

        self.assertEqual(response.status_code, 201)
        incident = ViolationIncident.objects.get(id=response.json()['id'])
        self.assertEqual(incident.cottage_number, 'A-7')
        self.assertEqual(incident.customer_name, 'Alex Morgan')
        self.assertEqual(incident.customer_phone, '555-0123')
        self.assertEqual(incident.customer_address, '7 Palm Road')


class ViolationReviewTests(TestCase):
    def setUp(self):
        import tempfile
        from pathlib import Path

        self.staff = User.objects.create_user(username='pool_staff', password='SecureStaff2026!Access')
        self.media = tempfile.TemporaryDirectory()
        self.addCleanup(self.media.cleanup)
        self.shot = Path(self.media.name) / 'demo_detections' / 'CAM-01_diving_1.jpg'
        self.shot.parent.mkdir()
        self.shot.write_bytes(b'\xff\xd8fake-jpeg')
        settings_override = self.settings(MEDIA_ROOT=self.media.name)
        settings_override.enable()
        self.addCleanup(settings_override.disable)

    def test_log_shows_confidence_as_percentage(self):
        ViolationIncident.objects.create(violation_type='diving', confidence=0.907)
        self.client.force_login(self.staff)
        response = self.client.get('/violations/')
        self.assertContains(response, '91%')
        self.assertNotContains(response, '>1%<')

    def test_screenshot_requires_login_and_stays_inside_media_root(self):
        incident = ViolationIncident.objects.create(
            violation_type='diving', confidence=0.9, screenshot_path=str(self.shot))
        outside = ViolationIncident.objects.create(
            violation_type='diving', confidence=0.9, screenshot_path=__file__)
        url = f'/violations/{incident.id}/screenshot/'

        self.assertEqual(self.client.get(url).status_code, 302)
        self.client.force_login(self.staff)
        response = self.client.get(url)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(b''.join(response.streaming_content), b'\xff\xd8fake-jpeg')
        self.assertEqual(self.client.get(f'/violations/{outside.id}/screenshot/').status_code, 404)

    def test_screenshot_found_after_project_folder_moved(self):
        old_path = r'C:\Users\someone\OneDrive\Desktop\old\system\screenshots\demo_detections\CAM-01_diving_1.jpg'
        incident = ViolationIncident.objects.create(
            violation_type='diving', confidence=0.9, screenshot_path=old_path)
        self.client.force_login(self.staff)
        response = self.client.get(f'/violations/{incident.id}/screenshot/')
        self.assertEqual(response.status_code, 200)
        # Closing fires request_finished, whose close_old_connections would close the test's
        # database connection (harmless on SQLite, fatal on PostgreSQL); the test client
        # disconnects it the same way.
        from django.core.signals import request_finished
        from django.db import close_old_connections
        request_finished.disconnect(close_old_connections)
        try:
            response.close()
        finally:
            request_finished.connect(close_old_connections)

    def test_staff_can_approve_reject_and_reset(self):
        incident = ViolationIncident.objects.create(violation_type='jumping', confidence=0.8)
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)
        self.client.force_login(self.staff)

        response = self.client.post(f'/violations/{incident.id}/review/?status=pending',
                                    {'decision': 'approve', 'notes': 'Guest warned', **DETAILS})
        self.assertRedirects(response, '/violations/?status=pending')
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.APPROVED)
        self.assertEqual(incident.reviewed_by, self.staff)
        self.assertIsNotNone(incident.reviewed_at)
        self.assertEqual(incident.notes, 'Guest warned')

        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'reject'})
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.REJECTED)

        # Only administrators can restore a rejected (false alarm) incident.
        self.client.force_login(User.objects.create_superuser('pool_admin', 'a@example.com', 'x'))
        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'reset'})
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)
        self.assertIsNone(incident.reviewed_by)

        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'bogus'})
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)

    def test_review_requires_login_and_post(self):
        incident = ViolationIncident.objects.create(violation_type='jumping', confidence=0.8)
        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'approve'})
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)
        self.client.force_login(self.staff)
        self.assertEqual(self.client.get(f'/violations/{incident.id}/review/').status_code, 405)

    def test_log_filters_by_status_and_paginates(self):
        for i in range(30):
            ViolationIncident.objects.create(
                violation_type='diving', confidence=0.9,
                review_status=ViolationIncident.APPROVED if i < 3 else ViolationIncident.PENDING)
        self.client.force_login(self.staff)

        response = self.client.get('/violations/')
        self.assertEqual(len(response.context['incidents']), 25)
        self.assertEqual(response.context['pending_count'], 27)
        response = self.client.get('/violations/?page=2')
        self.assertEqual(len(response.context['incidents']), 5)
        response = self.client.get('/violations/?status=approved')
        self.assertEqual(response.context['page'].paginator.count, 3)


@override_settings(VISIONPOOL_API_KEY='test-key')
class ViolationApiValidationTests(TestCase):
    def post(self, raw):
        return self.client.post('/api/violations/', data=raw, content_type='application/json',
                                HTTP_X_API_KEY='test-key')

    def test_rejects_bad_payloads_without_saving(self):
        self.assertEqual(self.post('not json').status_code, 400)
        self.assertEqual(self.post('[]').status_code, 400)
        self.assertEqual(self.post('{"type": "not_a_class", "confidence": 0.9}').status_code, 400)
        self.assertEqual(self.post('{"type": "diving", "confidence": 42}').status_code, 400)
        self.assertEqual(self.post('{"type": "diving", "confidence": "high"}').status_code, 400)
        self.assertEqual(ViolationIncident.objects.count(), 0)
        self.assertEqual(self.post('{"type": "diving", "confidence": 0.9}').status_code, 201)

    def test_bad_since_id_is_a_400(self):
        self.client.force_login(User.objects.create_user('pool_staff', password='SecureStaff2026!Access'))
        self.assertEqual(self.client.get('/api/violations/?since_id=abc').status_code, 400)


@override_settings(VISIONPOOL_API_KEY='test-key')
class ViolationApiAuthTests(TestCase):
    BODY = json.dumps({'type': 'diving', 'confidence': 0.9})

    def post(self, client=None, **headers):
        return (client or self.client).post(
            '/api/violations/', data=self.BODY, content_type='application/json', **headers)

    def test_requires_valid_key_or_signed_in_user(self):
        self.assertEqual(self.post().status_code, 401)
        self.assertEqual(self.post(HTTP_X_API_KEY='wrong').status_code, 401)
        self.assertEqual(ViolationIncident.objects.count(), 0)
        self.assertEqual(self.post(HTTP_X_API_KEY='test-key').status_code, 201)

    @override_settings(VISIONPOOL_API_KEY='')
    def test_empty_server_key_never_matches(self):
        self.assertEqual(self.post(HTTP_X_API_KEY='').status_code, 401)

    def test_signed_in_user_needs_csrf_token(self):
        from django.test import Client
        client = Client(enforce_csrf_checks=True)
        client.force_login(User.objects.create_user('pool_staff', password='SecureStaff2026!Access'))
        self.assertEqual(self.post(client).status_code, 403)
        client.get('/')                      # sets the CSRF cookie
        token = client.cookies['csrftoken'].value
        self.assertEqual(self.post(client, HTTP_X_CSRFTOKEN=token).status_code, 201)


class FalseAlarmTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser('pool_admin', 'a@example.com', 'SecureAdmin2026!Access')
        self.staff = User.objects.create_user('pool_staff', password='SecureStaff2026!Access')

    def make(self, status, days_ago=0, **extra):
        from datetime import timedelta
        from django.utils import timezone
        incident = ViolationIncident.objects.create(
            violation_type='diving', confidence=0.9, review_status=status, **extra)
        ViolationIncident.objects.filter(pk=incident.pk).update(
            timestamp=timezone.now() - timedelta(days=days_ago))
        incident.refresh_from_db()
        return incident

    def test_rejected_leave_log_and_reports_and_show_for_admins_only(self):
        self.make(ViolationIncident.PENDING)
        rejected = self.make(ViolationIncident.REJECTED, notes='shadow on water')

        self.client.force_login(self.staff)
        log = self.client.get('/violations/')
        self.assertEqual(log.context['page'].paginator.count, 1)
        self.assertEqual(self.client.get('/false-alarms/').status_code, 403)
        self.assertEqual(self.client.get(f'/violations/{rejected.id}/screenshot/').status_code, 404)

        self.client.force_login(self.admin)
        report = self.client.get('/reports/')
        self.assertEqual(report.context['total_approved'], 0)
        self.assertEqual(report.context['pending_period'], 1)
        self.assertEqual(report.context['false_alarm_count'], 1)
        page = self.client.get('/false-alarms/')
        self.assertEqual(page.status_code, 200)
        self.assertEqual([i.id for i in page.context['incidents']], [rejected.id])
        self.assertContains(page, 'shadow on water')
        self.assertContains(page, 'Deletes')

    def test_staff_rejects_then_admin_restores(self):
        incident = self.make(ViolationIncident.PENDING)
        self.client.force_login(self.staff)
        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'reject'})
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.REJECTED)
        # staff cannot change it any more
        response = self.client.post(f'/violations/{incident.id}/review/', {'decision': 'approve'})
        self.assertEqual(response.status_code, 403)

        self.client.force_login(self.admin)
        response = self.client.post(f'/violations/{incident.id}/review/',
                                    {'decision': 'reset', 'next': 'false_alarms'})
        self.assertRedirects(response, '/false-alarms/')
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)

    def test_purge_deletes_only_expired_false_alarms_and_their_screenshots(self):
        import tempfile
        from pathlib import Path
        from django.core.management import call_command
        from io import StringIO

        with tempfile.TemporaryDirectory() as media, self.settings(MEDIA_ROOT=media):
            old_shot = Path(media) / 'old.jpg'
            old_shot.write_bytes(b'x')
            kept_shot = Path(media) / 'kept.jpg'
            kept_shot.write_bytes(b'x')
            expired = self.make(ViolationIncident.REJECTED, days_ago=46, screenshot_path=str(old_shot))
            recent = self.make(ViolationIncident.REJECTED, days_ago=44, screenshot_path=str(kept_shot))
            old_real = self.make(ViolationIncident.APPROVED, days_ago=100)
            old_pending = self.make(ViolationIncident.PENDING, days_ago=100)

            out = StringIO()
            call_command('purge_false_alarms', stdout=out)
            self.assertIn('Deleted 1 false alarm', out.getvalue())
            remaining = set(ViolationIncident.objects.values_list('id', flat=True))
            self.assertEqual(remaining, {recent.id, old_real.id, old_pending.id})
            self.assertNotIn(expired.id, remaining)
            self.assertFalse(old_shot.exists())
            self.assertTrue(kept_shot.exists())

    def test_purge_runs_automatically_when_pages_are_used(self):
        from dashboard import services
        expired = self.make(ViolationIncident.REJECTED, days_ago=50)
        services._last_purge = 0.0
        self.client.force_login(self.staff)
        self.client.get('/violations/')
        self.assertFalse(ViolationIncident.objects.filter(pk=expired.pk).exists())


class DashboardInfoTests(TestCase):
    def test_dashboard_shows_real_session_info_and_average_confidence(self):
        import django
        ViolationIncident.objects.create(violation_type='diving', confidence=0.8)
        ViolationIncident.objects.create(violation_type='diving', confidence=0.9)
        ViolationIncident.objects.create(violation_type='diving', confidence=0.1,
                                         review_status=ViolationIncident.REJECTED)
        self.client.force_login(User.objects.create_user('pool_staff', password='SecureStaff2026!Access'))
        response = self.client.get('/')
        self.assertEqual(response.context['avg_conf_today'], 85)
        self.assertEqual(response.context['total_today'], 2)
        self.assertContains(response, f'Django {django.get_version()}')
        api = self.client.get('/api/violations/').json()
        self.assertEqual(api['avg_confidence_today'], 85)
        self.assertIn('has_screenshot', api['violations'][0])


class ViolationTrackerTests(TestCase):
    """Per-person de-duplication used by run_detection.py and the demo cameras."""

    def setUp(self):
        from detection.run_detection import ViolationTracker
        self.tracker = ViolationTracker(reflag_sec=300, cooldown_sec=5)

    def flag(self, now, people, violations):
        return [(label, person) for label, _, _, person in self.tracker.update(now, people, violations)]

    def test_same_person_is_recorded_once_per_type(self):
        person = [(7, (100, 100, 200, 400))]
        attire = [('improper_attire', 0.9, (110, 200, 190, 300), None)]
        self.assertEqual(self.flag(0, person, attire), [('improper_attire', 7)])
        self.assertEqual(self.flag(1, person, attire), [])
        self.assertEqual(self.flag(60, person, attire), [])
        # a different violation by the same person is still recorded
        wrist = [('missing_wristband', 0.8, (120, 250, 150, 280), None)]
        self.assertEqual(self.flag(61, person, wrist), [('missing_wristband', 7)])
        # still violating after the re-flag period: recorded again
        self.assertEqual(self.flag(301, person, attire), [('improper_attire', 7)])

    def test_two_people_with_same_violation_are_both_recorded(self):
        people = [(1, (0, 0, 100, 300)), (2, (400, 0, 500, 300))]
        violations = [('improper_attire', 0.9, (10, 100, 90, 200), None),
                      ('improper_attire', 0.9, (410, 100, 490, 200), None)]
        self.assertEqual(sorted(self.flag(0, people, violations)),
                         [('improper_attire', 1), ('improper_attire', 2)])

    def test_tracker_id_switch_at_same_spot_is_not_a_new_person(self):
        attire = [('improper_attire', 0.9, (110, 200, 190, 300), None)]
        self.assertEqual(len(self.flag(0, [(7, (100, 100, 200, 400))], attire)), 1)
        self.assertEqual(self.flag(1, [(8, (102, 100, 202, 400))], attire), [])
        self.assertEqual(self.flag(2, [(8, (102, 100, 202, 400))], attire), [])

    def test_unmatched_violation_falls_back_to_cooldown(self):
        dive = [('diving', 0.9, (10, 10, 60, 60), None)]
        self.assertEqual(self.flag(0, [], dive), [('diving', None)])
        self.assertEqual(self.flag(3, [], dive), [])
        self.assertEqual(self.flag(6, [], dive), [('diving', None)])


# ---------------------------------------------------------------------------
# Roles, review audit trail
# ---------------------------------------------------------------------------

class RoleAccessTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser('pool_admin', 'a@example.com', 'SecureAdmin2026!Access')
        self.staff = User.objects.create_user('pool_staff', password='SecureStaff2026!Access')

    def test_staff_only_reach_live_view_and_review(self):
        incident = ViolationIncident.objects.create(violation_type='diving', confidence=0.9)
        self.client.force_login(self.staff)
        for url in ('/', '/violations/'):
            self.assertEqual(self.client.get(url).status_code, 200, url)
        for url in ('/reports/', '/reports/type/diving/', '/false-alarms/', '/cameras/',
                    '/settings/', '/accounts/'):
            self.assertEqual(self.client.get(url).status_code, 403, url)
        response = self.client.post(f'/violations/{incident.id}/customer/',
                                    {'cottage_number': 'C-3', 'customer_name': 'Ana'})
        self.assertEqual(response.status_code, 302)
        incident.refresh_from_db()
        self.assertEqual(incident.customer_name, 'Ana')
        # the dashboard does not link to admin pages for staff
        self.assertNotContains(self.client.get('/'), 'href="/cameras/"')

        self.client.force_login(self.admin)
        for url in ('/reports/', '/reports/type/diving/', '/false-alarms/', '/cameras/',
                    '/settings/', '/accounts/'):
            self.assertEqual(self.client.get(url).status_code, 200, url)

    def test_review_decisions_record_reviewer_and_role(self):
        from .models import ReviewAction
        incident = ViolationIncident.objects.create(violation_type='jumping', confidence=0.8)
        self.client.force_login(self.staff)
        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'approve', 'notes': 'ok', **DETAILS})
        incident.refresh_from_db()
        self.assertEqual(incident.reviewed_by_role, 'Pool staff')
        action = ReviewAction.objects.get()
        self.assertEqual((action.username, action.role, action.decision, action.violation_type),
                         ('pool_staff', 'Pool staff', 'approve', 'jumping'))
        self.assertContains(self.client.get('/violations/'), 'Pool staff')

        self.client.force_login(self.admin)
        self.client.post(f'/violations/{incident.id}/review/', {'decision': 'reject'})
        self.assertEqual(ReviewAction.objects.count(), 2)
        self.assertEqual(ReviewAction.objects.first().role, 'Pool administrator')
        self.assertContains(self.client.get('/accounts/'), 'Recent review decisions')


# ---------------------------------------------------------------------------
# Reports: periods and per-type pages
# ---------------------------------------------------------------------------

class ReportPeriodTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser('pool_admin', 'a@example.com', 'x')
        self.client.force_login(self.admin)

    def make(self, when, vtype='diving', status=ViolationIncident.APPROVED):
        incident = ViolationIncident.objects.create(violation_type=vtype, confidence=0.9, review_status=status)
        ViolationIncident.objects.filter(pk=incident.pk).update(timestamp=when)

    def test_periods_cover_the_right_dates(self):
        from datetime import datetime
        from django.utils import timezone
        tz = timezone.get_current_timezone()
        self.make(datetime(2026, 11, 3, 14, 30, tzinfo=tz))      # Tue, Q4
        self.make(datetime(2026, 11, 5, 9, 0, tzinfo=tz))        # Thu same week
        self.make(datetime(2026, 8, 20, 9, 0, tzinfo=tz))        # Q3
        self.make(datetime(2026, 11, 3, 15, 0, tzinfo=tz), status=ViolationIncident.PENDING)

        def get(period):
            return self.client.get(f'/reports/?period={period}&date=2026-11-03').context

        self.assertEqual(get('day')['total_approved'], 1)
        self.assertEqual(get('day')['hour_values'][14], 1)
        self.assertEqual(get('day')['busiest_hour'], '2 PM–3 PM')
        self.assertEqual(get('week')['total_approved'], 2)
        self.assertEqual(len(get('week')['trend_values']), 7)
        self.assertEqual(get('month')['total_approved'], 2)
        self.assertEqual(len(get('month')['trend_values']), 30)
        self.assertEqual(get('quarter')['total_approved'], 2)
        self.assertEqual(get('year')['total_approved'], 3)
        self.assertEqual(get('year')['trend_values'][7], 1)     # August
        self.assertEqual(get('week')['pending_period'], 1)

    def test_type_report_lists_only_that_type(self):
        from django.utils import timezone
        now = timezone.now()
        self.make(now, 'diving')
        self.make(now, 'jumping')
        response = self.client.get('/reports/type/diving/?period=day')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['total_period'], 1)
        self.assertEqual([v.violation_type for v in response.context['page'].object_list], ['diving'])
        self.assertEqual(self.client.get('/reports/type/nope/').status_code, 404)

    def test_bad_period_and_future_date_fall_back(self):
        response = self.client.get('/reports/?period=decade&date=2999-01-01')
        self.assertEqual(response.context['period'], 'day')
        from django.utils import timezone
        self.assertEqual(response.context['anchor'], timezone.localdate())
        self.assertEqual(response.context['next_date'], '')


# ---------------------------------------------------------------------------
# Operating hours
# ---------------------------------------------------------------------------

class OperatingHoursTests(TestCase):
    def site(self, open_at, close_at, days='0123456'):
        from datetime import time
        from .models import SiteSettings
        site = SiteSettings.load()
        site.opening_time, site.closing_time, site.open_days = time(*open_at), time(*close_at), days
        site.save()
        return site

    def at(self, y, m, d, hh, mm=0):
        from datetime import datetime
        from django.utils import timezone
        return datetime(y, m, d, hh, mm, tzinfo=timezone.get_current_timezone())

    def test_day_and_overnight_hours(self):
        site = self.site((8, 0), (20, 0))
        self.assertTrue(site.is_open(self.at(2026, 12, 7, 8)))       # Monday 8:00
        self.assertFalse(site.is_open(self.at(2026, 12, 7, 20)))     # closing time
        self.assertFalse(site.is_open(self.at(2026, 12, 7, 3)))
        site = self.site((18, 0), (2, 0), days='4')                   # Fri 6 PM – Sat 2 AM
        self.assertTrue(site.is_open(self.at(2026, 12, 11, 23)))      # Fri 11 PM
        self.assertTrue(site.is_open(self.at(2026, 12, 12, 1)))       # Sat 1 AM, Friday's session
        self.assertFalse(site.is_open(self.at(2026, 12, 12, 23)))     # Sat night: closed day
        site = self.site((0, 0), (0, 0), days='012345')
        self.assertTrue(site.is_open(self.at(2026, 12, 7, 3)))        # 24 hours
        self.assertFalse(site.is_open(self.at(2026, 12, 13, 12)))     # Sunday off
        self.assertEqual(site.hours_label, 'Open 24 hours')

    @override_settings(VISIONPOOL_API_KEY='test-key')
    def test_api_refuses_violations_while_closed(self):
        from unittest import mock
        from .models import SiteSettings
        body = json.dumps({'type': 'diving', 'confidence': 0.9})
        with mock.patch.object(SiteSettings, 'is_open', return_value=False):
            response = self.client.post('/api/violations/', data=body, content_type='application/json',
                                        HTTP_X_API_KEY='test-key')
            self.assertEqual(response.status_code, 409)
            config = self.client.get('/api/detection-config/', HTTP_X_API_KEY='test-key').json()
            self.assertFalse(config['is_open'])
        self.assertEqual(ViolationIncident.objects.count(), 0)
        self.assertEqual(self.client.get('/api/detection-config/').status_code, 401)

    def test_admin_saves_hours(self):
        from .models import SiteSettings
        self.client.force_login(User.objects.create_superuser('pool_admin', 'a@example.com', 'x'))
        response = self.client.post('/settings/', {
            'section': 'hours', 'hours-opening_time': '07:30', 'hours-closing_time': '19:00',
            'hours-days': ['0', '1', '2', '3', '4']})
        self.assertEqual(response.status_code, 302)
        site = SiteSettings.load()
        self.assertEqual(site.opening_time.strftime('%H:%M'), '07:30')
        self.assertEqual(site.open_days, '01234')
        self.assertEqual(site.open_days_label, 'Mon, Tue, Wed, Thu, Fri')


# ---------------------------------------------------------------------------
# Resort showcase (sign-in page)
# ---------------------------------------------------------------------------

class ResortShowcaseTests(TestCase):
    def setUp(self):
        import tempfile
        self.media = tempfile.TemporaryDirectory()
        self.addCleanup(self.media.cleanup)
        override = self.settings(RESORT_MEDIA_ROOT=self.media.name)
        override.enable()
        self.addCleanup(override.disable)
        self.client.force_login(User.objects.create_superuser('pool_admin', 'a@example.com', 'x'))

    def png(self, name='photo.png'):
        from io import BytesIO
        from PIL import Image
        from django.core.files.uploadedfile import SimpleUploadedFile
        buf = BytesIO()
        Image.new('RGB', (40, 30), (2, 132, 199)).save(buf, 'PNG')
        return SimpleUploadedFile(name, buf.getvalue(), content_type='image/png')

    def test_profile_logo_and_photos_show_on_sign_in_page(self):
        from .models import ResortPhoto, SiteSettings
        response = self.client.post('/settings/', {
            'section': 'profile', 'profile-resort_name': 'Laguna Springs', 'profile-tagline': 'Cool water',
            'profile-address': '12 Rizal St, Calamba', 'profile-availability_status': 'limited',
            'profile-availability_note': 'Cottages 1-4 open', 'profile-logo': self.png('logo.png')})
        self.assertEqual(response.status_code, 302)
        self.assertTrue(SiteSettings.load().logo)
        self.client.post('/settings/', {'section': 'photo', 'photo-caption': 'Main pool',
                                        'photo-image': self.png()})
        photo = ResortPhoto.objects.get()

        self.client.logout()
        page = self.client.get('/login/')
        for text in ('Laguna Springs', '12 Rizal St, Calamba', 'Limited slots', 'Cottages 1-4 open',
                     'Main pool', photo.image.url):
            self.assertContains(page, text)
        public = self.client.get(photo.image.url)                            # public file
        self.assertEqual(public.status_code, 200)
        b''.join(public.streaming_content)   # read to the end so the file is closed (Windows locks it)

        self.client.force_login(User.objects.get(username='pool_admin'))
        self.client.post(f'/settings/photos/{photo.id}/delete/')
        self.assertFalse(ResortPhoto.objects.exists())

    def test_non_image_upload_is_refused(self):
        from django.core.files.uploadedfile import SimpleUploadedFile
        from .models import ResortPhoto
        self.client.post('/settings/', {'section': 'photo',
                                        'photo-image': SimpleUploadedFile('x.png', b'not an image')})
        self.assertFalse(ResortPhoto.objects.exists())


# ---------------------------------------------------------------------------
# Cameras
# ---------------------------------------------------------------------------

class CameraManagementTests(TestCase):
    def setUp(self):
        from .models import SiteSettings
        site = SiteSettings.load()
        site.cameras_seeded = True     # don't import the project's demo videos
        site.save()
        self.client.force_login(User.objects.create_superuser('pool_admin', 'a@example.com', 'x'))

    def test_add_edit_disable_and_remove_cameras(self):
        from .models import Camera
        self.client.post('/cameras/', {'name': 'Main pool', 'pool_area': 'North', 'source': '0', 'enabled': 'on'})
        self.client.post('/cameras/', {'name': 'Kiddie pool', 'source': 'rtsp://10.0.0.5/live', 'enabled': 'on'})
        self.assertEqual(list(Camera.objects.values_list('code', flat=True)), ['CAM-01', 'CAM-02'])
        kiddie = Camera.objects.get(code='CAM-02')
        self.assertEqual(kiddie.source_kind, 'Network stream')
        self.assertEqual(Camera.objects.get(code='CAM-01').parsed_source, 0)

        dashboard = self.client.get('/')
        self.assertContains(dashboard, f'/cameras/{kiddie.id}/feed/')
        self.assertContains(dashboard, '2 cameras')

        self.client.post(f'/cameras/{kiddie.id}/edit/', {'name': 'Kiddie pool', 'source': 'rtsp://10.0.0.5/live'})
        kiddie.refresh_from_db()
        self.assertFalse(kiddie.enabled)
        self.assertNotContains(self.client.get('/'), f'/cameras/{kiddie.id}/feed/')
        self.assertEqual(self.client.get(f'/cameras/{kiddie.id}/feed/').status_code, 404)

        self.client.post(f'/cameras/{kiddie.id}/delete/')
        self.assertFalse(Camera.objects.filter(pk=kiddie.pk).exists())
        # a freed code is reused
        self.client.post('/cameras/', {'name': 'Deck', 'source': '1', 'enabled': 'on'})
        self.assertTrue(Camera.objects.filter(code='CAM-02', name='Deck').exists())

    def test_missing_video_file_is_refused(self):
        from .models import Camera
        response = self.client.post('/cameras/', {'name': 'Ghost', 'source': 'nope/missing.mp4', 'enabled': 'on'})
        self.assertEqual(response.status_code, 200)
        self.assertFalse(Camera.objects.exists())
        self.assertContains(response, 'No video file found')


# ---------------------------------------------------------------------------
# Detection helpers: staff filter, two-arm wristband check, drawing
# ---------------------------------------------------------------------------

class StaffFilterTests(TestCase):
    def frame_with_shirt(self, bgr):
        import numpy as np
        frame = np.full((400, 400, 3), (40, 40, 40), dtype=np.uint8)
        frame[120:260, 120:280] = bgr        # torso of the person box below
        return frame

    def test_uniform_colour_marks_tracked_person_as_staff(self):
        from detection.run_detection import StaffFilter
        people = [(5, (100, 80, 300, 380))]
        staff = StaffFilter(enabled=True, color_hex='#1d4ed8')        # royal blue
        blue = self.frame_with_shirt((216, 78, 29))
        self.assertEqual(staff.staff_ids(0, blue, people), set())     # one vote is not enough
        self.assertEqual(staff.staff_ids(1, blue, people), {5})
        red = self.frame_with_shirt((40, 40, 220))
        self.assertEqual(staff.staff_ids(2, red, people), {5})        # held for HOLD_SEC
        self.assertEqual(StaffFilter.drop_staff_violations(
            [('improper_attire', 0.9, (120, 150, 280, 300), None)], people, {5}), [])

        other = StaffFilter(enabled=True, color_hex='#1d4ed8')
        self.assertEqual(other.staff_ids(0, red, people) | other.staff_ids(1, red, people), set())
        off = StaffFilter(enabled=False, color_hex='#1d4ed8')
        self.assertEqual(off.staff_ids(0, blue, people) | off.staff_ids(1, blue, people), set())


class WristbandCheckerTests(TestCase):
    PERSON = [(3, (0, 0, 300, 600))]
    LEFT, RIGHT = (20, 250, 80, 330), (220, 250, 280, 330)

    def setUp(self):
        from detection.run_detection import WristbandChecker
        self.checker = WristbandChecker(pose_model=object())   # pose results are passed in directly

    def step(self, now, bare_boxes, left=True, right=True):
        missing = [('missing_wristband', 0.9, b, None) for b in bare_boxes]
        arms = {3: {'L': self.LEFT if left else None, 'R': self.RIGHT if right else None}}
        return self.checker.update(now, self.PERSON, missing, arms)

    def test_both_arms_bare_flags_once_with_one_arm_box(self):
        confirmed, overlays = self.step(0, [self.LEFT], right=False)
        self.assertEqual(confirmed, [])
        confirmed, overlays = self.step(1, [self.LEFT], right=False)
        self.assertEqual(confirmed, [])
        self.assertEqual([o.kind for o in overlays], ['pending'])      # "check 1/2" on the left arm
        self.step(2, [self.RIGHT], left=False)
        confirmed, overlays = self.step(3, [self.RIGHT], left=False)
        self.assertEqual(len(confirmed), 1)
        label, conf, box, person = confirmed[0]
        self.assertEqual((label, person), ('missing_wristband', 3))
        self.assertIn(box, (self.LEFT, self.RIGHT))                    # one arm, not both / not the person
        self.assertEqual([o.kind for o in overlays], ['violation'])

    def test_band_on_other_arm_clears_the_guest(self):
        self.step(0, [self.LEFT], right=False)
        self.step(1, [self.LEFT], right=False)
        for t in range(2, 6):                                          # right arm visible, nothing missing
            confirmed, _ = self.step(t, [], left=False)
            self.assertEqual(confirmed, [])
        confirmed, _ = self.step(7, [self.LEFT, self.RIGHT])           # cleared for OK_HOLD_SEC
        self.assertEqual(confirmed, [])

    def test_check_restarts_if_second_arm_never_seen(self):
        self.step(0, [self.LEFT], right=False)
        self.step(1, [self.LEFT], right=False)
        _, overlays = self.step(30, [], left=False, right=False)
        self.assertEqual(overlays, [])                                 # timed out, back to step 1

    def test_without_pose_model_boxes_pass_straight_through(self):
        from detection.run_detection import WristbandChecker
        missing = [('missing_wristband', 0.9, self.LEFT, None)]
        confirmed, overlays = WristbandChecker(None).update(0, self.PERSON, missing, {})
        self.assertEqual(confirmed, missing)


class DrawingTests(TestCase):
    def test_each_violation_has_its_own_colour_and_boxes_draw(self):
        import numpy as np
        from detection.run_detection import VIOLATION_COLORS, Overlay, draw_overlays
        self.assertEqual(len(set(VIOLATION_COLORS.values())), 5)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        draw_overlays(frame, [Overlay((50, 5, 200, 300), 'diving', 0.91, 'violation', None),
                              Overlay((300, 100, 400, 200), 'staff', 1.0, 'staff', 'STAFF'),
                              Overlay((-20, -20, 10, 10), 'jumping', 0.8, 'pending', 'edge')])
        b, g, r = VIOLATION_COLORS['diving']
        self.assertTrue(((frame[:, :, 0] == b) & (frame[:, :, 1] == g) & (frame[:, :, 2] == r)).any())


class ApprovalDetailsTests(TestCase):
    """Customer details are collected in the review window, together with the approval."""

    def setUp(self):
        self.staff = User.objects.create_user('pool_staff', password='SecureStaff2026!Access')
        self.admin = User.objects.create_superuser('pool_admin', 'a@example.com', 'x')
        self.client.force_login(self.staff)

    def review(self, incident, decision, query='', **data):
        return self.client.post(f'/violations/{incident.id}/review/{query}', {'decision': decision, **data})

    def test_approval_needs_cottage_name_and_address(self):
        incident = ViolationIncident.objects.create(violation_type='diving', confidence=0.9)
        self.review(incident, 'approve', cottage_number='C-3', customer_name='Ana Reyes')
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)
        messages = [str(m) for m in self.client.get('/violations/').context['messages']]
        self.assertTrue(any('address' in m for m in messages), messages)

        self.review(incident, 'approve', **DETAILS)
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.APPROVED)
        self.assertEqual((incident.cottage_number, incident.customer_name, incident.customer_address),
                         ('C-12', 'Juan Dela Cruz', 'Brgy. Pansol, Calamba, Laguna'))
        self.assertEqual(incident.customer_phone, '')                 # telephone is optional
        self.assertEqual(incident.reviewed_by_role, 'Pool staff')

    def test_details_land_on_the_reviewed_violation_even_with_a_filtered_list(self):
        other = ViolationIncident.objects.create(violation_type='diving', confidence=0.9)
        target = ViolationIncident.objects.create(violation_type='jumping', confidence=0.8)
        response = self.review(target, 'approve', query='?status=pending', **DETAILS)
        self.assertRedirects(response, '/violations/?status=pending')
        target.refresh_from_db(); other.refresh_from_db()
        self.assertEqual(target.customer_name, 'Juan Dela Cruz')
        self.assertEqual(other.customer_name, '')

        # admin sees them in the report and the per-type report
        self.client.force_login(self.admin)
        self.assertContains(self.client.get('/reports/'), 'Brgy. Pansol, Calamba, Laguna')
        self.assertContains(self.client.get('/reports/type/jumping/'), 'Juan Dela Cruz')

    def test_save_details_only_keeps_status_and_reviewer(self):
        from .models import ReviewAction
        incident = ViolationIncident.objects.create(violation_type='diving', confidence=0.9)
        self.review(incident, 'approve', **DETAILS)
        self.client.force_login(self.admin)
        self.review(incident, 'details', **{**DETAILS, 'customer_phone': '0917 555 0101'})
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.APPROVED)
        self.assertEqual(incident.reviewed_by, self.staff)
        self.assertEqual(incident.customer_phone, '0917 555 0101')
        self.assertEqual(ReviewAction.objects.first().decision, 'details')

    def test_reject_does_not_need_details(self):
        incident = ViolationIncident.objects.create(violation_type='diving', confidence=0.9)
        self.review(incident, 'reject', cottage_number='', customer_name='')
        incident.refresh_from_db()
        self.assertEqual(incident.review_status, ViolationIncident.REJECTED)


class ViolationFilterTests(TestCase):
    def setUp(self):
        from datetime import datetime
        from django.utils import timezone
        tz = timezone.get_current_timezone()
        self.client.force_login(User.objects.create_user('pool_staff', password='x'))

        def make(day, vtype, status=ViolationIncident.PENDING, **extra):
            v = ViolationIncident.objects.create(violation_type=vtype, confidence=0.9, review_status=status, **extra)
            ViolationIncident.objects.filter(pk=v.pk).update(timestamp=datetime(2026, 12, day, 10, tzinfo=tz))
            return v
        self.a = make(1, 'diving')
        self.b = make(3, 'jumping', ViolationIncident.APPROVED, **DETAILS)
        self.c = make(5, 'diving', ViolationIncident.APPROVED)          # approved, no details

    def ids(self, query):
        return sorted(v.id for v in self.client.get('/violations/' + query).context['page'].object_list)

    def test_type_status_dates_and_search(self):
        self.assertEqual(self.ids('?type=diving'), sorted([self.a.id, self.c.id]))
        self.assertEqual(self.ids('?status=approved'), sorted([self.b.id, self.c.id]))
        self.assertEqual(self.ids('?status=needs_details'), [self.c.id])
        self.assertEqual(self.ids('?date_from=2026-12-02&date_to=2026-12-04'), [self.b.id])
        self.assertEqual(self.ids('?date_from=2026-12-03'), sorted([self.b.id, self.c.id]))
        self.assertEqual(self.ids('?type=diving&date_to=2026-12-02'), [self.a.id])
        self.assertEqual(self.ids(f'?q=%23{self.c.id}'), [self.c.id])
        self.assertEqual(self.ids('?q=dela+cruz'), [self.b.id])
        self.assertEqual(self.ids('?date_from=not-a-date'), sorted([self.a.id, self.b.id, self.c.id]))
        page = self.client.get('/violations/')
        self.assertEqual(page.context['needs_details_count'], 1)
        self.assertContains(page, 'still missing customer details')


class DetectionThresholdTests(TestCase):
    def setUp(self):
        self.admin = User.objects.create_superuser('pool_admin', 'a@example.com', 'x')
        self.staff = User.objects.create_user('pool_staff', password='x')

    def post(self, percent):
        return self.client.post('/api/threshold/', json.dumps({'percent': percent}), content_type='application/json')

    def test_admin_saves_threshold_staff_cannot(self):
        from .models import SiteSettings
        self.client.force_login(self.staff)
        self.assertEqual(self.post(80).status_code, 403)
        self.assertContains(self.client.get('/'), 'disabled')          # read-only slider
        self.client.force_login(self.admin)
        self.assertEqual(self.post(80).status_code, 200)
        self.assertEqual(SiteSettings.load().confidence_threshold, 0.80)
        self.assertEqual(self.client.get('/').context['threshold_percent'], 80)
        self.assertEqual(self.post(20).status_code, 400)
        self.assertEqual(self.post('high').status_code, 400)
        self.assertEqual(SiteSettings.load().confidence_threshold, 0.80)
        config = self.client.get('/api/detection-config/').json()
        self.assertEqual(config['confidence_threshold'], 0.80)

    def test_pipeline_uses_the_saved_threshold(self):
        from types import SimpleNamespace as NS
        from detection.run_detection import parse_detections

        class Box:
            def __init__(self, cls, conf):
                self.cls, self.conf, self.xyxy = [cls], [conf], [NS(tolist=lambda: [0, 0, 10, 10])]
        model = NS(names={1: 'diving'})
        result = NS(boxes=NS(id=None, __iter__=None))
        boxes = [Box(1, 0.75)]
        result.boxes = type('B', (), {'id': None, '__iter__': lambda self: iter(boxes)})()
        self.assertEqual(len(parse_detections(model, result, 0.70).violations), 1)
        self.assertEqual(len(parse_detections(model, result, 0.80).violations), 0)
