import json
import os
import sqlite3
import sys
import tempfile
import time
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter import download_worker, launch_download_progress


class DownloadWorkerProgressTests(unittest.TestCase):
    def test_byte_activity_tracks_individual_bars_even_when_names_collide(self):
        class Bar:
            desc = "weights..."
            unit = "B"
            n = 0

        slow, fast = Bar(), Bar()
        fast.n = 900
        bars = [fast, slow]
        source = SimpleNamespace(_progress_snapshots=lambda: ([], bars))
        counter = launch_download_progress._DownloadActivity()
        self.assertEqual(counter.sample(source), 1)
        bars.reverse()
        self.assertEqual(counter.sample(source), 1)
        slow.n = 10
        self.assertEqual(counter.sample(source), 2)
        slow.n = 5
        self.assertEqual(counter.sample(source), 2)
        slow.n = 10
        self.assertEqual(counter.sample(source), 2)
        bars[0] = Bar()
        self.assertEqual(counter.sample(source), 2)
        bars[0].n = 1
        self.assertEqual(counter.sample(source), 3)

    def test_worker_failure_sidecar_uses_a_fixed_code_and_upstream_status(self):
        access_denied = type("GatedRepoError", (Exception,), {})("secret URL")
        wrapped = RuntimeError("Failed to download model 'private model' after multiple retries")
        wrapped.__cause__ = access_denied
        for failure, status, code in (
            (wrapped, 503, "hub_access_denied"),
            (ValueError("secret request parameter"), 400, "download_invalid_parameters"),
            (Exception("secret remote traceback"), 500, "download_failed"),
        ):
            with self.subTest(code=code), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                task = root / "task.json"
                database = root / "download_tasks.db"
                task.write_text(json.dumps({"cache_uid": "cache"}), encoding="utf-8")
                with closing(sqlite3.connect(database)) as conn, conn:
                    conn.execute("CREATE TABLE download_tasks (cache_uid TEXT, status TEXT, updated_at REAL, error TEXT)")
                    conn.execute("INSERT INTO download_tasks VALUES ('cache', 'pending', 0, NULL)")
                with (
                    patch.dict(os.environ, {
                        "XF_DOWNLOAD_TASK_JSON": str(task),
                        "XF_DOWNLOAD_CACHE_ROOT": str(root),
                        "XF_DOWNLOAD_DB_PATH": str(database),
                    }, clear=True),
                    patch.object(download_worker, "initialize_venv_and_abi"),
                    patch.object(download_worker, "_run_v420_real_download", side_effect=failure),
                    patch.object(download_worker, "report"),
                ):
                    self.assertEqual(download_worker._download(), 1)
                self.assertEqual(
                    json.loads(task.with_suffix(".result.json").read_text(encoding="utf-8")),
                    {"status": status, "code": code},
                )
                with closing(sqlite3.connect(database)) as conn:
                    self.assertIsNone(conn.execute("SELECT error FROM download_tasks").fetchone()[0])

    def test_persists_file_progress_before_cache_returns(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            db_path = root / "download_tasks.db"
            with closing(sqlite3.connect(db_path)) as conn, conn:
                conn.execute("""CREATE TABLE download_tasks (
                    cache_uid TEXT PRIMARY KEY, status TEXT, progress REAL,
                    download_files TEXT, updated_at REAL, model_version TEXT
                )""")
                conn.execute("INSERT INTO download_tasks VALUES ('test', 'downloading', 0, '[]', 0, NULL)")

            def snapshot():
                with closing(sqlite3.connect(db_path)) as conn:
                    return conn.execute("SELECT status, progress, download_files FROM download_tasks").fetchone()

            files = [{"name": "model.gguf", "downloaded_bytes": 12, "total_bytes": 48}]
            retained = {"name": "config.json", "downloaded_bytes": 1, "total_bytes": 1, "status": "completed"}

            class Downloader:
                def __init__(self, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return None

                def get_download_progress_details(self):
                    return [retained, *files]

                def get_progress(self):
                    return 0.25

            def cache():
                deadline = time.monotonic() + 2
                while time.monotonic() < deadline:
                    status, progress, stored_files = snapshot()
                    if progress == 0.25:
                        self.assertEqual(status, "downloading")
                        self.assertEqual(json.loads(stored_files), files)
                        return str(root / "test-model")
                    time.sleep(0.01)
                self.fail("download progress did not reach SQLite while the worker was active")

            manager = SimpleNamespace(get_cache_dir=lambda: root / "test-model", cache=cache)
            family = SimpleNamespace(to_version_info=lambda: {})
            with (
                patch.dict(os.environ),
                patch.dict(sys.modules, {"xinference.model.utils": SimpleNamespace(CancellableDownloader=Downloader)}),
                patch.object(launch_download_progress, "_INTERVAL_SECONDS", 0.01),
                patch.object(launch_download_progress, "_MAX_REPORTED_FILES", 1),
                patch.object(download_worker, "resolve_v420_cache_manager", return_value=(manager, family)),
            ):
                result = download_worker._run_v420_real_download({"cache_uid": "test"}, root, str(db_path))

            self.assertEqual(snapshot()[:2], ("downloading", 0.25))
            self.assertTrue(result["cache_status"])


if __name__ == "__main__":
    unittest.main()
