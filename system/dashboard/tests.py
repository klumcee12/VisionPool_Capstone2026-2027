import json

from django.contrib.auth.models import Group, User
from django.test import TestCase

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

    def test_violation_api_accepts_optional_customer_details(self):
        response = self.client.post(
            '/api/violations/',
            data=json.dumps({
                'type': 'running',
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
