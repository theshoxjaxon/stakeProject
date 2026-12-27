"""scripts/daily_job.py (the cron service) and scripts/backup_db.py (its last step)."""

from __future__ import annotations

import importlib.util
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


daily_job = _load("daily_job")
backup_db = _load("backup_db")

ENV = {
    "DATABASE_URL": "postgresql://app:s3cret-pw@db.internal:5432/stake?sslmode=require",
    "BACKUP_S3_BUCKET": "bkt",
    "BACKUP_S3_ACCESS_KEY_ID": "AKIA-test",
    "BACKUP_S3_SECRET_ACCESS_KEY": "shh",
    "PATH": "/usr/bin",
}
NOW = datetime(2026, 12, 15, 6, 17, 3, tzinfo=timezone.utc)


# --- daily_job -------------------------------------------------------------------------


def test_the_daily_job_runs_history_pipeline_settle_backup_in_order():
    names = [name for name, _ in daily_job.STEPS]
    commands = [cmd[1:] for _, cmd in daily_job.STEPS]
    assert names == ["history", "pipeline", "settle", "channel", "backup"]
    assert commands == [
        ["-m", "src.football_data", "load", "--refresh"],
        ["main.py"],
        ["-m", "src.settle_cycle"],
        ["-m", "src.channel"],
        ["scripts/backup_db.py"],
    ]


def _py(code: str) -> list[str]:
    return [sys.executable, "-c", code]


def test_a_failed_step_does_not_stop_the_next_one_and_is_reported():
    steps = [
        ("a", _py("import sys; sys.exit(3)")),
        ("b", _py("pass")),
        ("c", _py("import sys; sys.exit(1)")),
    ]
    assert daily_job.run_steps(steps) == ["a", "c"]


def test_all_steps_ok_reports_nothing():
    assert daily_job.run_steps([("a", _py("pass")), ("b", _py("pass"))]) == []


def test_every_step_runs_even_after_a_failure(tmp_path):
    marker = tmp_path / "ran"
    steps = [
        ("bad", _py("import sys; sys.exit(1)")),
        ("backup", _py(f"open({str(marker)!r}, 'w').close()")),
    ]
    daily_job.run_steps(steps)
    assert marker.exists()


def test_the_exit_code_is_1_if_any_step_failed(monkeypatch):
    monkeypatch.setattr(daily_job, "STEPS", [("x", _py("import sys; sys.exit(2)"))])
    assert daily_job.main() == 1
    monkeypatch.setattr(daily_job, "STEPS", [("x", _py("pass"))])
    assert daily_job.main() == 0


# --- backup: settings ------------------------------------------------------------------


def test_without_storage_settings_the_backup_is_skipped_with_a_warning(
    monkeypatch, caplog
):
    def boom(*a, **k):
        raise AssertionError("pg_dump must not run")

    monkeypatch.setattr(backup_db.subprocess, "run", boom)
    with caplog.at_level(logging.WARNING, logger="backup_db"):
        code = backup_db.run_backup(env={"DATABASE_URL": ENV["DATABASE_URL"]})

    assert code == 0
    skipped = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(skipped) == 1 and "SKIPPED" in skipped[0].getMessage()
    assert "BACKUP_S3_BUCKET" in skipped[0].getMessage()


@pytest.mark.parametrize("name", backup_db.REQUIRED)
def test_any_single_missing_setting_skips(monkeypatch, name):
    monkeypatch.setattr(backup_db.subprocess, "run", lambda *a, **k: 1 / 0)
    env = {**ENV, name: "  "}
    assert backup_db.run_backup(env=env) == 0


def test_a_configured_backup_without_a_database_url_fails():
    env = {k: v for k, v in ENV.items() if k != "DATABASE_URL"}
    assert backup_db.run_backup(env=env) == 1


# --- backup: the dump and the upload ---------------------------------------------------


class FakeS3:
    def __init__(self, fail: bool = False):
        self.fail, self.uploads = fail, []

    def upload_file(self, path, bucket, key):
        if self.fail:
            raise RuntimeError("endpoint unreachable")
        self.uploads.append((Path(path).read_bytes(), bucket, key))


def _fake_pg_dump(monkeypatch, returncode=0, stderr=""):
    calls = []

    def run(cmd, env=None, capture_output=None, text=None):
        calls.append({"cmd": cmd, "env": env})
        if returncode == 0:
            Path(cmd[cmd.index("--file") + 1]).write_bytes(b"PGDMP-data")
        return type("R", (), {"returncode": returncode, "stderr": stderr})()

    monkeypatch.setattr(backup_db.subprocess, "run", run)
    return calls


def test_a_backup_dumps_and_uploads_under_a_dated_key(monkeypatch):
    calls = _fake_pg_dump(monkeypatch)
    s3 = FakeS3()

    assert backup_db.run_backup(env=ENV, now=NOW, client=s3) == 0

    assert s3.uploads == [
        (b"PGDMP-data", "bkt", "backups/stakeproject-20261215T061703Z.dump")
    ]
    assert calls[0]["cmd"][:3] == ["pg_dump", "--format=custom", "--no-owner"]


def test_the_database_password_goes_through_the_environment_not_the_command_line(
    monkeypatch,
):
    calls = _fake_pg_dump(monkeypatch)
    backup_db.run_backup(env=ENV, now=NOW, client=FakeS3())

    (call,) = calls
    assert "s3cret-pw" not in " ".join(call["cmd"])
    assert call["env"]["PGPASSWORD"] == "s3cret-pw"
    assert (call["env"]["PGHOST"], call["env"]["PGPORT"]) == ("db.internal", "5432")
    assert (call["env"]["PGUSER"], call["env"]["PGDATABASE"]) == ("app", "stake")
    assert call["env"]["PGSSLMODE"] == "require"


def test_a_custom_prefix_is_normalised():
    assert backup_db.object_key("/db//", NOW).startswith("db//") is False
    assert backup_db.object_key("db/", NOW) == "db/stakeproject-20261215T061703Z.dump"
    assert backup_db.object_key("", NOW) == "stakeproject-20261215T061703Z.dump"


def test_a_failed_pg_dump_is_a_failure_and_uploads_nothing(monkeypatch, caplog):
    _fake_pg_dump(monkeypatch, returncode=1, stderr="server version mismatch")
    s3 = FakeS3()
    with caplog.at_level(logging.ERROR, logger="backup_db"):
        assert backup_db.run_backup(env=ENV, now=NOW, client=s3) == 1
    assert s3.uploads == [] and "server version mismatch" in caplog.text
    assert "s3cret-pw" not in caplog.text


def test_a_failed_upload_is_a_failure(monkeypatch, caplog):
    _fake_pg_dump(monkeypatch)
    with caplog.at_level(logging.ERROR, logger="backup_db"):
        assert backup_db.run_backup(env=ENV, now=NOW, client=FakeS3(fail=True)) == 1
    assert "upload" in caplog.text and "shh" not in caplog.text


def test_the_dump_is_not_left_on_disk(monkeypatch):
    calls = _fake_pg_dump(monkeypatch)
    backup_db.run_backup(env=ENV, now=NOW, client=FakeS3())
    dump_path = Path(calls[0]["cmd"][calls[0]["cmd"].index("--file") + 1])
    assert not dump_path.exists()
