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

            class Downloader:
                def __init__(self, **kwargs):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *args):
                    return None

                def get_download_progress_details(self):
                    return files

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
                patch.object(download_worker, "resolve_v420_cache_manager", return_value=(manager, family)),
            ):
                result = download_worker._run_v420_real_download({"cache_uid": "test"}, root, str(db_path))

            self.assertEqual(snapshot()[:2], ("downloading", 0.25))
            self.assertTrue(result["cache_status"])


if __name__ == "__main__":
    unittest.main()
