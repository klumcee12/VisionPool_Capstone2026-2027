import json

from django.contrib.auth.models import Group, User
from django.test import TestCase, override_settings

from .forms import POOL_ADMIN_GROUP
from .models import ViolationIncident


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
        self.assertEqual(self.client.get('/login/').status_code, 200)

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

    def test_report_summarizes_incidents_and_protects_api_reads(self):
        ViolationIncident.objects.create(
            violation_type='running',
            confidence=0.8,
            camera_id='CAM-01',
        )
        ViolationIncident.objects.create(
            violation_type='diving',
            confidence=0.6,
            camera_id='CAM-02',
        )

        self.assertEqual(self.client.get('/api/violations/').status_code, 401)
        self.client.force_login(self.staff)
        response = self.client.get('/reports/')

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.context['total_all'], 2)
        self.assertEqual(response.context['camera_count'], 2)
        self.assertEqual(response.context['average_confidence'], 70)
        self.assertEqual(response.context['daily_values'][-1], 2)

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
        response.close()

    def test_staff_can_approve_reject_and_reset(self):
        incident = ViolationIncident.objects.create(violation_type='jumping', confidence=0.8)
        self.assertEqual(incident.review_status, ViolationIncident.PENDING)
        self.client.force_login(self.staff)

        response = self.client.post(f'/violations/{incident.id}/review/?status=pending',
                                    {'decision': 'approve', 'notes': 'Guest warned'})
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
        self.assertEqual(self.client.get('/reports/').context['total_all'], 1)
        self.assertEqual(self.client.get('/false-alarms/').status_code, 403)
        self.assertEqual(self.client.get(f'/violations/{rejected.id}/screenshot/').status_code, 404)

        self.client.force_login(self.admin)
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
