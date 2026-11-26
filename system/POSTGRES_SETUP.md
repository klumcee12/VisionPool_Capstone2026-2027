# Switching VisionPool to PostgreSQL

VisionPool runs on SQLite (`db.sqlite3`) until you set `DB_ENGINE=postgres` in `.env`. The code is already prepared; these steps install PostgreSQL, create the database, and copy your existing data across. Your SQLite file is only read, never changed, so you can always switch back.

All commands run in PowerShell from the `system` folder with the virtual environment active:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1
```

## 1. Install PostgreSQL

1. Download the Windows installer for **PostgreSQL 18** from https://www.postgresql.org/download/windows/ (the "EDB" installer).
2. Run it with the defaults. You can untick *Stack Builder*.
3. When asked, set a password for the `postgres` superuser and **write it down**. Keep port **5432**.

## 2. Create the VisionPool database and user

Open **SQL Shell (psql)** from the Start menu, press Enter to accept each default, and type the `postgres` password. Then run, with your own password in place of `choose-a-strong-password`:

```sql
CREATE ROLE visionpool LOGIN PASSWORD 'choose-a-strong-password' CREATEDB;
CREATE DATABASE visionpool OWNER visionpool ENCODING 'UTF8';
\q
```

`CREATEDB` lets `python manage.py test` create its temporary test database. (pgAdmin works too: create a *Login/Group Role* named `visionpool`, then a database owned by it.)

## 3. Install the Python driver

```powershell
pip install -r requirements.txt
```

This installs `psycopg`, the PostgreSQL driver.

## 4. Point VisionPool at PostgreSQL

Edit `system/.env` (see `.env.example`) and add:

```ini
DB_ENGINE=postgres
DB_NAME=visionpool
DB_USER=visionpool
DB_PASSWORD=choose-a-strong-password
DB_HOST=localhost
DB_PORT=5432
```

## 5. Create the tables

```powershell
python manage.py migrate
```

## 6. Copy your existing data (optional)

To bring over all violations, review decisions, notes and user accounts:

```powershell
python manage.py move_to_postgres --keep-export sqlite_backup.json
```

It refuses to run until step 5 is done, copies everything in one all-or-nothing transaction, and prints a row-count comparison at the end. Everyone keeps their username and password. Screenshots are files in `screenshots/`, so they don't move and keep working.

**Starting fresh instead?** Skip this step and create an admin account:

```powershell
python manage.py createsuperuser
```

## 7. Check it works

```powershell
python manage.py test dashboard
python manage.py runserver
```

Sign in, open the violation log, and confirm the records are there. Run the detection script as usual; it talks to Django, so it needs no changes.

## Switching back

Set `DB_ENGINE=sqlite` in `.env` (or delete the line) and restart the server. Anything recorded while on PostgreSQL stays in PostgreSQL.

## Backups

```powershell
& "C:\Program Files\PostgreSQL\18\bin\pg_dump.exe" -U visionpool -h localhost -F c -f visionpool_backup.dump visionpool
```

Restore into an empty database with `pg_restore -U visionpool -h localhost -d visionpool visionpool_backup.dump`.


## After the switch

`db.sqlite3` is committed to git. Once you're on PostgreSQL, stop tracking it so student and customer data stops going into the repository:

```powershell
git rm --cached db.sqlite3
Add-Content .gitignore "db.sqlite3"
```

Keep the file itself as a backup.

## Troubleshooting

| Message | Fix |
|---|---|
| `DB_ENGINE=postgres needs DB_PASSWORD` | Add `DB_PASSWORD=` to `.env`. |
| `password authentication failed for user "visionpool"` | The password in `.env` doesn't match step 2. Reset it in psql: `ALTER ROLE visionpool PASSWORD '...';` |
| `connection ... failed` / timeout | PostgreSQL isn't running (Windows *Services* → `postgresql-x64-18` → Start), or the host or port is wrong. |
| `database "visionpool" does not exist` | Run the `CREATE DATABASE` line from step 2. |
| `permission denied to create database` (when running tests) | `ALTER ROLE visionpool CREATEDB;` |
| `PostgreSQL already has N violation records` | The data was already copied. Use `--force` only if you mean to copy again. |
