"""Copy everything from the old SQLite database into the PostgreSQL database.

Run once, after setting DB_ENGINE=postgres in .env and running `python manage.py migrate`:

    python manage.py move_to_postgres

The SQLite file is only read, never changed, so it stays as a backup.
"""

import json
import tempfile
from io import StringIO
from pathlib import Path

from django.apps import apps
from django.core.management import call_command
from django.core.management.base import BaseCommand, CommandError
from django.db import connections
from django.db.migrations.executor import MigrationExecutor

# Rebuilt automatically by `migrate`, or not worth keeping (sessions = who is logged in).
EXCLUDED = ['contenttypes', 'auth.permission', 'sessions']


class Command(BaseCommand):
    help = 'Copy all data from the old SQLite database (db.sqlite3) into PostgreSQL.'

    def add_arguments(self, parser):
        parser.add_argument('--force', action='store_true',
                            help='Copy even if PostgreSQL already has violation records '
                                 '(records with the same id are overwritten).')
        parser.add_argument('--keep-export', metavar='FILE',
                            help='Also save the exported data as a JSON file (a portable backup).')

    def handle(self, *args, **options):
        target = connections['default']
        if target.vendor != 'postgresql':
            raise CommandError('The default database is not PostgreSQL. Set DB_ENGINE=postgres '
                               'and the DB_* values in .env first (see POSTGRES_SETUP.md).')
        source = self._source()
        try:
            target.ensure_connection()
        except Exception as exc:
            raise CommandError(f'Cannot connect to PostgreSQL: {exc}') from exc

        executor = MigrationExecutor(target)
        if executor.migration_plan(executor.loader.graph.leaf_nodes()):
            raise CommandError('PostgreSQL is missing tables. Run `python manage.py migrate` first.')
        source_executor = MigrationExecutor(source)
        if source_executor.migration_plan(source_executor.loader.graph.leaf_nodes()):
            raise CommandError('The SQLite database is behind on migrations. With DB_ENGINE=sqlite, '
                               'run `python manage.py migrate` once, then switch back and retry.')

        from dashboard.models import ViolationIncident
        existing = ViolationIncident.objects.using('default').count()
        if existing and not options['force']:
            raise CommandError(f'PostgreSQL already has {existing} violation records. '
                               'Use --force to copy anyway.')

        self.stdout.write(f"Reading {source.settings_dict['NAME']} ...")
        buffer = StringIO()
        call_command('dumpdata', database='sqlite', natural_foreign=True, natural_primary=True,
                     exclude=EXCLUDED, stdout=buffer)
        data = buffer.getvalue()
        objects = json.loads(data)
        self.stdout.write(f'Exported {len(objects)} records.')

        if options['keep_export']:
            Path(options['keep_export']).write_text(data, encoding='utf-8')
            self.stdout.write(f"Saved a copy to {options['keep_export']}.")

        with tempfile.TemporaryDirectory() as tmp:
            fixture = Path(tmp) / 'sqlite_export.json'
            fixture.write_text(data, encoding='utf-8')
            # loaddata runs in one transaction (all or nothing) and resets PostgreSQL's
            # id sequences, so new records continue after the highest copied id.
            call_command('loaddata', str(fixture), database='default', verbosity=0)

        self._verify()
        self.stdout.write(self.style.SUCCESS(
            'Done. The SQLite file was not changed and can be kept as a backup.'))

    def _source(self):
        if 'sqlite' not in connections.databases:
            raise CommandError('No SQLite source database found (expected db.sqlite3, or set '
                               'SQLITE_PATH in .env).')
        return connections['sqlite']

    def _verify(self):
        mismatches = []
        for model in apps.get_models():
            label = model._meta.label_lower
            if label.split('.')[0] in EXCLUDED or label in EXCLUDED or not model._meta.managed:
                continue
            before = model.objects.using('sqlite').count()
            after = model.objects.using('default').count()
            if before:
                self.stdout.write(f'  {model._meta.label:<32} SQLite {before:>6}   PostgreSQL {after:>6}')
            if after < before:
                mismatches.append(model._meta.label)
        if mismatches:
            raise CommandError(f"Some records did not copy: {', '.join(mismatches)}.")
