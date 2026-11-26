from django.conf import settings
from django.core.management.base import BaseCommand

from dashboard.services import purge_expired_false_alarms


class Command(BaseCommand):
    help = (
        'Delete rejected (false alarm) violations detected more than '
        'FALSE_ALARM_RETENTION_DAYS ago, with their screenshots. The dashboard also '
        'does this automatically while it is in use; schedule this command (e.g. daily '
        'in Windows Task Scheduler) if the dashboard may go unused for long periods.'
    )

    def handle(self, *args, **options):
        incidents, files = purge_expired_false_alarms()
        self.stdout.write(self.style.SUCCESS(
            f'Deleted {incidents} false alarm(s) older than '
            f'{settings.FALSE_ALARM_RETENTION_DAYS} days and {files} screenshot file(s).'
        ))
