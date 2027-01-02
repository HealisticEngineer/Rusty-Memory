"""Opt-in integration tests using real GGUF embedding models."""

import json
import os
import platform
import queue
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXECUTABLE = Path(
    os.environ.get(
        "RUSTY_MEMORY_BIN",
        ROOT / "target" / "debug" / ("rusty-memory.exe" if os.name == "nt" else "rusty-memory"),
    )
).resolve()
DEFAULT_MODEL = Path(
    os.environ.get("REAL_GGUF_MODEL", ROOT / "models" / "nomic-embed-text-v1.5.Q8_0.gguf")
).resolve()
TIMEOUT = 180


class McpServer:
    def __init__(self, database, model, retention_days="0"):
        self.database = database
        self.model = model
        self.retention_days = retention_days
        self.messages = queue.Queue()
        self.request_id = 0
        self.stderr = tempfile.TemporaryFile(mode="w+", encoding="utf-8")
        self.process = None

    def __enter__(self):
        env = os.environ.copy()
        env.update(
            EMBED_MODEL_PATH=str(self.model),
            MEMORY_DB_PATH=str(self.database),
            MEMORY_AUTO_BACKUP="false",
        )
        if self.retention_days is None:
            env.pop("MEMORY_RETENTION_DAYS", None)
        else:
            env["MEMORY_RETENTION_DAYS"] = self.retention_days
        self.process = subprocess.Popen(
            [str(EXECUTABLE)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            encoding="utf-8",
            env=env,
        )
        threading.Thread(target=self._read_messages, daemon=True).start()
        try:
            self.request(
                "initialize",
                {
                    "protocolVersion": "2025-11-25",
                    "capabilities": {},
                    "clientInfo": {"name": "real-model-tests", "version": "1"},
                },
            )
            self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        except BaseException:
            self.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    def _read_messages(self):
        try:
            for line in self.process.stdout:
                self.messages.put(line)
        finally:
            self.messages.put(None)

    def _diagnostics(self):
        self.stderr.flush()
        self.stderr.seek(0)
        return self.stderr.read()

    def _send(self, message):
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()

    def request(self, method, params):
        self.request_id += 1
        self._send({"jsonrpc": "2.0", "id": self.request_id, "method": method, "params": params})
        try:
            line = self.messages.get(timeout=TIMEOUT)
        except queue.Empty as error:
            raise AssertionError(f"Timed out waiting for {method}: {self._diagnostics()}") from error
        if line is None:
            raise AssertionError(f"Server closed during {method}: {self._diagnostics()}")
        response = json.loads(line)
        if response.get("id") != self.request_id or "error" in response:
            raise AssertionError(f"Unexpected {method} response: {response}")
        result = response["result"]
        if result.get("isError"):
            raise AssertionError(f"{method} failed: {result}")
        return result

    def tool(self, name, arguments):
        result = self.request("tools/call", {"name": name, "arguments": arguments})
        return "\n".join(item["text"] for item in result["content"] if item.get("type") == "text")

    def close(self):
        if self.process is None:
            return
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        if self.process.stdout:
            self.process.stdout.close()
        self.stderr.close()
        self.process = None


def offline(*arguments):
    return subprocess.run(
        [str(EXECUTABLE), *map(str, arguments)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=TIMEOUT,
        check=False,
    )


def database_rows(path):
    with closing(sqlite3.connect(path)) as database:
        return database.execute(
            "SELECT id, content, tag, created_at FROM memories ORDER BY id"
        ).fetchall()


def model_dimension(path):
    with closing(sqlite3.connect(path)) as database:
        return database.execute("SELECT dimension FROM embedding_metadata").fetchone()[0]


def make_legacy(path):
    with closing(sqlite3.connect(path)) as database:
        database.executescript(
            """
            DROP TRIGGER memories_fts_ai;
            DROP TRIGGER memories_fts_ad;
            DROP TRIGGER memories_fts_au;
            DROP TABLE memories_fts;
            DROP TABLE embedding_metadata;
            DROP INDEX memories_superseded_by_idx;
            DROP INDEX memories_lineage_idx;
            ALTER TABLE memories DROP COLUMN lineage_id;
            ALTER TABLE memories DROP COLUMN history_gap_before;
            ALTER TABLE memories DROP COLUMN superseded_at;
            ALTER TABLE memories DROP COLUMN superseded_by_id;
            PRAGMA user_version = 0;
            """
        )


class RealModelIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not EXECUTABLE.is_file():
            raise unittest.SkipTest(f"Build the server first: {EXECUTABLE}")
        if not DEFAULT_MODEL.is_file():
            raise unittest.SkipTest(f"Default GGUF model is unavailable: {DEFAULT_MODEL}")
        print(f"\nPlatform: {platform.platform()}", flush=True)
        print(f"Executable: {EXECUTABLE}", flush=True)
        print(f"Default model: {DEFAULT_MODEL}", flush=True)
        for variable in ("REAL_GGUF_ALT_MODEL", "REAL_GGUF_SAME_DIM_MODEL"):
            print(f"{variable}: {os.environ.get(variable, '<not set>')}", flush=True)
        print(f"Command: {subprocess.list2cmdline([sys.executable, *sys.argv])}", flush=True)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="rusty-memory-real-model-")
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.database = self.directory / "source.db"

    def model(self, variable):
        value = os.environ.get(variable)
        if not value:
            self.skipTest(f"{variable} is not set; the required model is unavailable")
        path = Path(value).resolve()
        if not path.is_file():
            self.skipTest(f"{variable} model is unavailable: {path}")
        return path

    def migrate(self, source, destination, model):
        return offline("migrate", "--source", source, "--destination", destination, "--model", model)

    def assert_success(self, result):
        self.assertEqual(result.returncode, 0, result.stderr)

    def reject_startup(self, database, model):
        env = os.environ.copy()
        env.update(
            EMBED_MODEL_PATH=str(model),
            MEMORY_DB_PATH=str(database),
            MEMORY_AUTO_BACKUP="false",
        )
        result = subprocess.run(
            [str(EXECUTABLE)],
            input="",
            capture_output=True,
            text=True,
            encoding="utf-8",
            env=env,
            timeout=TIMEOUT,
            check=False,
        )
        self.assertNotEqual(result.returncode, 0, result.stderr)
        return result.stderr

    def test_01_remember_recall_restart_forget(self):
        with McpServer(self.database, DEFAULT_MODEL) as server:
            self.assertIn("id 1", server.tool("remember", {"content": "The blue kite", "tag": "test"}))
            self.assertIn("The blue kite", server.tool("recall", {"query": "blue kite"}))
        with McpServer(self.database, DEFAULT_MODEL) as server:
            self.assertIn("The blue kite", server.tool("recall", {"query": "blue kite"}))
            self.assertIn("Forgot memory 1", server.tool("forget", {"id": 1}))
            self.assertIn("No matching memories", server.tool("recall", {"query": "blue kite"}))

    def test_02_migrate_between_dimensions_preserves_data_and_sequence(self):
        alternate = self.model("REAL_GGUF_ALT_MODEL")
        with McpServer(self.database, DEFAULT_MODEL) as server:
            server.tool("remember", {"content": "A blue kite", "tag": "sky"})
            server.tool("remember", {"content": "A red bicycle", "tag": "road"})
            server.tool("remember", {"content": "A deleted record"})
            server.tool("forget", {"id": 3})
        source_rows = database_rows(self.database)
        source_bytes = self.database.read_bytes()
        source_dimension = model_dimension(self.database)
        destination = self.directory / "migrated.db"
        result = self.migrate(self.database, destination, alternate)
        self.assert_success(result)
        self.assertEqual(self.database.read_bytes(), source_bytes, "migration changed the source")
        self.assertEqual(database_rows(destination), source_rows)
        destination_dimension = model_dimension(destination)
        self.assertNotEqual(source_dimension, destination_dimension)
        print(
            f"\nMigration models: {DEFAULT_MODEL.name} ({source_dimension}) -> "
            f"{alternate.name} ({destination_dimension})",
            flush=True,
        )
        with McpServer(destination, alternate) as server:
            self.assertIn("A blue kite", server.tool("recall", {"query": "blue kite"}))
            self.assertIn("id 4", server.tool("remember", {"content": "A new record"}))

    def test_03_reject_incompatible_models_and_accept_matching_model(self):
        alternate = self.model("REAL_GGUF_ALT_MODEL")
        same_dimension = self.model("REAL_GGUF_SAME_DIM_MODEL")
        with McpServer(self.database, DEFAULT_MODEL) as server:
            server.tool("remember", {"content": "Compatibility test"})
        self.assertIn("does not match", self.reject_startup(self.database, alternate))
        same_error = self.reject_startup(self.database, same_dimension)
        self.assertIn("does not match", same_error)
        dimension = model_dimension(self.database)
        self.assertGreaterEqual(same_error.count(f"dimension {dimension}"), 2, same_error)
        print(f"\nSame-dimension model: {same_dimension.name} ({dimension})", flush=True)
        with McpServer(self.database, DEFAULT_MODEL) as server:
            self.assertIn("Compatibility test", server.tool("recall", {"query": "compatibility"}))

    def test_04_legacy_requires_adoption_or_migration(self):
        alternate = self.model("REAL_GGUF_ALT_MODEL")
        with McpServer(self.database, DEFAULT_MODEL) as server:
            server.tool("remember", {"content": "Legacy record", "tag": "legacy"})
        make_legacy(self.database)
        rows = database_rows(self.database)
        self.assertIn("unknown embedding provenance", self.reject_startup(self.database, DEFAULT_MODEL))
        destination = self.directory / "legacy-migrated.db"
        self.assert_success(self.migrate(self.database, destination, alternate))
        self.assertEqual(database_rows(destination), rows)
        with McpServer(destination, alternate) as server:
            self.assertIn("Legacy record", server.tool("recall", {"query": "legacy record"}))
        result = offline("adopt", "--database", self.database, "--model", DEFAULT_MODEL, "--confirm-model")
        self.assert_success(result)
        with McpServer(self.database, DEFAULT_MODEL) as server:
            self.assertIn("Legacy record", server.tool("recall", {"query": "legacy record"}))

    def test_05_failed_migration_and_live_server_locking(self):
        alternate = self.model("REAL_GGUF_ALT_MODEL")
        destination = self.directory / "failed.db"
        with McpServer(self.database, DEFAULT_MODEL) as server:
            server.tool("remember", {"content": "First valid record"})
            server.tool("remember", {"content": "Second valid record"})
            locked = self.migrate(self.database, destination, alternate)
            self.assertNotEqual(locked.returncode, 0, locked.stderr)
            self.assertIn("database is in use", locked.stderr)
            self.assertFalse(destination.exists())
        # Force the second re-embedding to fail after the first row is copied.
        with closing(sqlite3.connect(self.database)) as database:
            with database:
                database.execute("UPDATE memories SET content = ? WHERE id = 2", ("oversized " * 6000,))
        source_bytes = self.database.read_bytes()
        failed = self.migrate(self.database, destination, alternate)
        self.assertNotEqual(failed.returncode, 0, failed.stderr)
        self.assertIn("failed to embed memory 2", failed.stderr)
        self.assertFalse(destination.exists(), "failed migration published a destination")
        self.assertEqual(self.database.read_bytes(), source_bytes, "failed migration changed the source")
        self.assertEqual(list(self.directory.glob("failed.db.rusty-memory-migrate-*.tmp*")), [])

    def test_06_version_history_survives_migration_and_pruning(self):
        alternate = self.model("REAL_GGUF_ALT_MODEL")
        with McpServer(self.database, DEFAULT_MODEL) as server:
            server.tool("remember", {"content": "Project guide old", "tag": "docs"})
            server.tool("supersede", {"id": 1, "content": "Project guide new"})
            result = server.tool("recall", {"query": "Project guide", "search_mode": "keyword"})
            self.assertIn("Project guide new", result)
            self.assertNotIn("Project guide old", result)
            history = server.tool("recall", {"history_id": 2})
            self.assertIn("Project guide old", history)
            self.assertIn("Project guide new", history)
        destination = self.directory / "versioned-migrated.db"
        self.assert_success(self.migrate(self.database, destination, alternate))
        with McpServer(destination, alternate) as server:
            history = server.tool("recall", {"history_id": 2})
            self.assertIn("Project guide old", history)
            self.assertIn("superseded_by_id: 2", history)
        with closing(sqlite3.connect(destination)) as database:
            with database:
                database.execute(
                    "UPDATE memories SET created_at = '2000-01-01 00:00:00' WHERE id = 1"
                )
        with McpServer(destination, alternate, retention_days="0") as server:
            history = server.tool("recall", {"history_id": 2})
            self.assertIn("Project guide old", history)
        with McpServer(destination, alternate, retention_days=None) as server:
            history = server.tool("recall", {"history_id": 2})
            self.assertNotIn("Project guide old", history)
            self.assertIn("Project guide new", history)
            self.assertIn("gap_before: true", history)
            server.tool("remember", {"content": "Temporary retention sample"})
        with closing(sqlite3.connect(destination)) as database:
            with database:
                database.execute(
                    "UPDATE memories SET created_at = datetime('now', '-2 days') WHERE id = 3"
                )
        with McpServer(destination, alternate, retention_days="1") as server:
            result = server.tool(
                "recall", {"query": "retention sample", "search_mode": "keyword"}
            )
            self.assertIn("No matching memories", result)


if __name__ == "__main__":
    unittest.main(verbosity=2)
