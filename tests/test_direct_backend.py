"""Tests for ExecutionBackend protocol and DirectBackend (SQLite, DuckDB, SQLAlchemy)."""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from sqlkeeper.backends import (
    BackendAuthError,
    BackendError,
    DirectBackend,
    create_backend,
)
from sqlkeeper.config import Config
from sqlkeeper.schema import discover_tables, get_schema


@pytest.fixture
def sqlite_db(tmp_path):
    db_path = tmp_path / "demo.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            amount REAL,
            order_date TEXT
        );
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            email TEXT NOT NULL,
            region TEXT
        );
        CREATE VIEW recent_orders AS
            SELECT order_id, amount FROM orders WHERE order_date >= '2026-01-01';
        INSERT INTO customers VALUES (1, 'a@example.com', 'us-west'), (2, 'b@example.com', 'eu-west');
        INSERT INTO orders VALUES
            (101, 1, 50.0, '2026-03-01'),
            (102, 1, 75.5, '2026-03-02'),
            (103, 2, 120.0, '2026-03-03'),
            (104, 2, 30.0, '2026-03-04'),
            (105, 1, 99.0, '2026-03-05');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


class TestDirectBackendSQLite:
    @pytest.mark.asyncio
    async def test_execute_and_bounded_truncation(self, sqlite_db):
        async with DirectBackend(sqlite_db) as backend:
            res = await backend.execute("SELECT order_id, amount FROM orders ORDER BY order_id", max_rows=3)
            assert res.columns == ["order_id", "amount"]
            assert res.row_count == 3
            assert res.truncated is True
            assert res.rows == [[101, 50.0], [102, 75.5], [103, 120.0]]
            assert res.is_structured is True

            full = await backend.execute("SELECT order_id FROM orders ORDER BY order_id", max_rows=10)
            assert full.row_count == 5
            assert full.truncated is False

    @pytest.mark.asyncio
    async def test_list_discover_and_get_schema(self, sqlite_db):
        async with DirectBackend(sqlite_db) as backend:
            tables = await backend.list_tables()
            names = {t.name for t in tables}
            assert {"orders", "customers", "recent_orders"} <= names

            found = await backend.discover_tables(["order"])
            assert any(t.name == "orders" for t in found)

            merged = await discover_tables(backend, "show me customer emails")
            assert any(t.name == "customers" for t in merged)

            schema = await get_schema(backend, "orders")
            assert schema is not None
            assert schema.name == "orders"
            col_names = [c.name for c in schema.columns]
            assert col_names == ["order_id", "customer_id", "amount", "order_date"]

            # Case-insensitive lookup
            ci_schema = await backend.get_table_schema("CUSTOMERS")
            assert ci_schema is not None
            assert ci_schema.name.lower() == "customers"
            assert [c.name for c in ci_schema.columns] == ["customer_id", "email", "region"]

            assert await backend.get_table_schema("does_not_exist") is None

    @pytest.mark.asyncio
    async def test_in_memory_sqlite(self):
        from sqlalchemy import text

        async with DirectBackend("sqlite:///:memory:") as backend:
            with backend._get_engine().begin() as conn:
                conn.execute(text("CREATE TABLE items (id INTEGER, label TEXT)"))
                conn.execute(text("INSERT INTO items VALUES (1, 'alpha'), (2, 'beta')"))
            res = await backend.execute("SELECT * FROM items ORDER BY id", max_rows=10)
            assert res.rows == [[1, "alpha"], [2, "beta"]]
            schema = await backend.get_table_schema("items")
            assert schema is not None
            assert [c.name for c in schema.columns] == ["id", "label"]


class TestDirectBackendDuckDB:
    @pytest.mark.asyncio
    async def test_native_duckdb_driver_path_mocked(self, monkeypatch):
        """Exercises the native DuckDB code path (execute, list_tables, schema, bounded fetch)."""
        import sys
        import types

        class FakeCursor:
            def __init__(self):
                self.description = None
                self._rows = []
                self._last_sql = ""

            def execute(self, sql, params=None):
                self._last_sql = sql
                if "information_schema.tables" in sql:
                    self.description = [("table_catalog",), ("table_schema",), ("table_name",)]
                    self._rows = [("memory", "analytics", "events")]
                elif "information_schema.columns" in sql:
                    self.description = [
                        ("table_catalog",),
                        ("table_schema",),
                        ("table_name",),
                        ("column_name",),
                        ("data_type",),
                        ("is_nullable",),
                    ]
                    self._rows = [
                        ("memory", "analytics", "events", "event_id", "INTEGER", "NO"),
                        ("memory", "analytics", "events", "payload", "VARCHAR", "YES"),
                    ]
                elif "duckdb_tables()" in sql:
                    self.description = [("comment",)]
                    self._rows = [("User events",)]
                else:
                    self.description = [("event_id",), ("payload",)]
                    self._rows = [(1, "click"), (2, "view"), (3, "buy")]

            def fetchmany(self, size):
                return self._rows[:size]

            def fetchall(self):
                return list(self._rows)

            def fetchone(self):
                return self._rows[0] if self._rows else None

            def close(self):
                pass

        class FakeConn:
            def __init__(self):
                self.closed = False

            def cursor(self):
                return FakeCursor()

            def close(self):
                self.closed = True

        fake_conn = FakeConn()
        fake_duckdb = types.ModuleType("duckdb")
        connect_calls = []

        def fake_connect(path, read_only=False):
            connect_calls.append((path, read_only))
            return fake_conn

        fake_duckdb.connect = fake_connect  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "duckdb", fake_duckdb)

        async with DirectBackend("duckdb:///warehouse.duckdb?read_only=true") as backend:
            res = await backend.execute("SELECT event_id, payload FROM analytics.events", max_rows=2)
            assert res.columns == ["event_id", "payload"]
            assert res.row_count == 2
            assert res.truncated is True
            assert res.rows == [[1, "click"], [2, "view"]]
            assert connect_calls == [("warehouse.duckdb", True)]

            tables = await backend.list_tables()
            assert len(tables) == 1
            assert tables[0].qualified_name == "memory.analytics.events"

            schema = await backend.get_table_schema("analytics.events")
            assert schema is not None
            assert schema.comment == "User events"
            assert [c.name for c in schema.columns] == ["event_id", "payload"]

        assert fake_conn.closed is True

    @pytest.mark.asyncio
    async def test_native_duckdb_multi_schema_and_bounded_fetch(self):
        duckdb = pytest.importorskip("duckdb")
        assert duckdb is not None

        async with DirectBackend("duckdb:///:memory:") as backend:
            await backend.execute("CREATE SCHEMA analytics", max_rows=10)
            await backend.execute(
                """
                CREATE TABLE analytics.events (
                    event_id INTEGER,
                    event_date DATE,
                    payload VARCHAR
                )
                """,
                max_rows=10,
            )
            await backend.execute(
                """
                INSERT INTO analytics.events VALUES
                    (1, DATE '2026-03-01', 'click'),
                    (2, DATE '2026-03-02', 'view'),
                    (3, DATE '2026-03-03', 'buy'),
                    (4, DATE '2026-03-04', 'buy')
                """,
                max_rows=10,
            )

            res = await backend.execute(
                "SELECT event_id, payload FROM analytics.events ORDER BY event_id",
                max_rows=2,
            )
            assert res.columns == ["event_id", "payload"]
            assert res.row_count == 2
            assert res.truncated is True
            assert res.rows == [[1, "click"], [2, "view"]]

            tables = await backend.list_tables()
            assert any(t.schema == "analytics" and t.name == "events" for t in tables)

            found = await backend.discover_tables(["events"])
            assert any(t.full_name == "analytics.events" for t in found)

            schema = await backend.get_table_schema("analytics.events")
            assert schema is not None
            assert schema.schema == "analytics"
            assert schema.name == "events"
            assert [c.name for c in schema.columns] == ["event_id", "event_date", "payload"]


class TestDirectBackendSQLAlchemyMocked:
    @pytest.mark.asyncio
    async def test_bounded_fetchmany_never_calls_fetchall(self):
        mock_result = MagicMock()
        mock_result.returns_rows = True
        mock_result.keys.return_value = ["id", "val"]
        mock_result.fetchmany.return_value = [(1, "a"), (2, "b"), (3, "c")]

        mock_conn = MagicMock()
        mock_conn.execute.return_value = mock_result
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = None

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        backend = DirectBackend(
            dsn="postgresql://u:p@localhost/db",
            engine=mock_engine,
        )
        res = await backend.execute("SELECT id, val FROM sales.orders", max_rows=2)
        mock_result.fetchmany.assert_called_once_with(3)
        mock_result.fetchall.assert_not_called()
        assert res.row_count == 2
        assert res.truncated is True
        assert res.rows == [[1, "a"], [2, "b"]]

    @pytest.mark.asyncio
    async def test_multi_schema_catalog_and_ttl_cache(self):
        mock_engine = MagicMock()
        mock_insp = MagicMock()
        mock_insp.get_schema_names.return_value = ["information_schema", "sales", "finance"]
        mock_insp.get_table_names.side_effect = lambda schema=None: {
            "sales": ["orders", "customers"],
            "finance": ["invoices"],
        }.get(schema, [])
        mock_insp.get_view_names.return_value = []
        mock_insp.get_columns.return_value = [
            {"name": "order_id", "type": "BIGINT", "comment": "PK", "nullable": False},
            {"name": "total", "type": "DOUBLE", "comment": "Amount", "nullable": True},
        ]
        mock_insp.get_table_comment.return_value = {"text": "Core orders table"}

        with patch("sqlkeeper.backends.direct.inspect", return_value=mock_insp) as insp_mock:
            backend = DirectBackend(
                dsn="trino://user@trino.example.com:8080/iceberg",
                engine=mock_engine,
                cache_ttl_seconds=60.0,
            )
            # First discovery triggers inspect once
            r1 = await backend.discover_tables(["orders"])
            assert len(r1) == 1
            assert r1[0].qualified_name == "iceberg.sales.orders"

            # Second discovery with different keyword hits TTL cache (no extra inspect)
            r2 = await backend.discover_tables(["invoices"])
            assert len(r2) == 1
            assert r2[0].qualified_name == "iceberg.finance.invoices"
            assert insp_mock.call_count == 1

            # 3-part catalog.schema.table schema lookup
            schema = await backend.get_table_schema("iceberg.sales.orders")
            assert schema is not None
            assert schema.qualified_name == "iceberg.sales.orders"
            assert schema.comment == "Core orders table"
            assert [c.name for c in schema.columns] == ["order_id", "total"]

            # Second schema lookup hits cache
            schema2 = await backend.get_table_schema("ICEBERG.SALES.ORDERS")
            assert schema2 is schema
            assert mock_insp.get_columns.call_count == 1

            # Invalidating cache forces fresh inspection
            backend.invalidate_cache()
            await backend.list_tables()
            assert insp_mock.call_count == 3

    @pytest.mark.asyncio
    async def test_list_tables_parallelizes_schema_listing(self):
        # Large projects (e.g. BigQuery with 100+ datasets) must not be
        # enumerated serially: per-dataset metadata calls dominate cold-call
        # latency and can exceed MCP client timeouts.
        import threading
        import time

        schemas = [f"ds_{i:03d}" for i in range(12)]
        lock = threading.Lock()
        state = {"concurrent": 0, "max_concurrent": 0}

        def slow_table_names(schema=None):
            with lock:
                state["concurrent"] += 1
                state["max_concurrent"] = max(state["max_concurrent"], state["concurrent"])
            try:
                time.sleep(0.05)
                return [f"{schema}.t1"]
            finally:
                with lock:
                    state["concurrent"] -= 1

        mock_engine = MagicMock()
        mock_insp = MagicMock()
        mock_insp.get_schema_names.return_value = schemas
        mock_insp.get_table_names.side_effect = slow_table_names
        mock_insp.get_view_names.return_value = []

        with patch("sqlkeeper.backends.direct.inspect", return_value=mock_insp):
            backend = DirectBackend(
                dsn="bigquery://dp-ps-prod",
                engine=mock_engine,
            )
            tables = await backend.list_tables()

        # Serial execution would keep max_concurrent at 1.
        assert state["max_concurrent"] >= 2
        assert len(tables) == len(schemas)
        # Schema order and per-schema name ordering are preserved.
        assert tables[0].schema == "ds_000"

    @pytest.mark.asyncio
    async def test_bigquery_listing_strips_duplicated_dataset_prefix(self):
        # BigQuery's SQLAlchemy inspector returns names already prefixed with
        # the dataset ("Pricing_dashboard.keystring"). Keeping that prefix
        # duplicates the dataset in qualified names and breaks matching against
        # knowledge entries that reference project.dataset.table.
        from sqlkeeper.validator import table_matches

        mock_engine = MagicMock()
        mock_insp = MagicMock()
        mock_insp.get_schema_names.return_value = ["Pricing_dashboard"]
        mock_insp.get_table_names.return_value = [
            "Pricing_dashboard.keystring",
            "Pricing_dashboard.ReservationMeasurement",
        ]
        mock_insp.get_view_names.return_value = ["Pricing_dashboard.FunnelView"]

        with patch("sqlkeeper.backends.direct.inspect", return_value=mock_insp):
            backend = DirectBackend(
                dsn="bigquery://dp-ps-prod",
                engine=mock_engine,
            )
            tables = await backend.list_tables()

        assert {(t.schema, t.name) for t in tables} == {
            ("Pricing_dashboard", "keystring"),
            ("Pricing_dashboard", "ReservationMeasurement"),
            ("Pricing_dashboard", "FunnelView"),
        }
        keystring = next(t for t in tables if t.name == "keystring")
        # Trailing-segment matching must accept project.dataset.table references.
        assert table_matches(
            "dp-ps-prod.Pricing_dashboard.keystring", keystring.qualified_name
        )

    @pytest.mark.asyncio
    async def test_auth_error_detection(self):
        mock_conn = MagicMock()
        mock_conn.execute.side_effect = RuntimeError("401 Unauthorized")
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = None

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        backend = DirectBackend(dsn="trino://user@host/iceberg", engine=mock_engine)
        with pytest.raises(BackendAuthError, match="401"):
            await backend.execute("SELECT 1", max_rows=10)

    def test_missing_dsn_raises_backend_error(self):
        with pytest.raises(BackendError, match="No database DSN"):
            DirectBackend("")

    def test_create_backend_factory(self):
        assert create_backend(Config()) is None
        b = create_backend(Config(dsn="sqlite:///:memory:"))
        assert isinstance(b, DirectBackend)

    @pytest.mark.asyncio
    async def test_filters_timescaledb_and_pg_temp_system_schemas(self):
        mock_engine = MagicMock()
        mock_insp = MagicMock()
        mock_insp.get_schema_names.return_value = [
            "information_schema",
            "pg_catalog",
            "pg_toast",
            "pg_temp_3",
            "pg_toast_temp_3",
            "_timescaledb_cache",
            "_timescaledb_catalog",
            "_timescaledb_config",
            "_timescaledb_internal",
            "timescaledb_information",
            "timescaledb_experimental",
            "raw_beszel",
            "staging",
        ]
        mock_insp.get_table_names.side_effect = lambda schema=None: {
            "_timescaledb_internal": ["_hyper_2_1_chunk"],
            "_timescaledb_catalog": ["chunk_column_stats"],
            "timescaledb_information": ["hypertables"],
            "raw_beszel": ["system_stats"],
        }.get(schema, [])
        mock_insp.get_view_names.side_effect = lambda schema=None: {
            "staging": ["stg_beszel_systems"],
        }.get(schema, [])
        mock_insp.get_columns.return_value = [
            {"name": "hypertable_name", "type": "TEXT", "comment": "", "nullable": False}
        ]
        mock_insp.get_table_comment.return_value = {"text": ""}

        with patch("sqlkeeper.backends.direct.inspect", return_value=mock_insp):
            backend = DirectBackend(
                dsn="postgresql+psycopg://u:p@localhost/data",
                engine=mock_engine,
            )
            tables = await backend.list_tables()
            assert [t.full_name for t in tables] == [
                "raw_beszel.system_stats",
                "staging.stg_beszel_systems",
            ]

            discovered = await backend.discover_tables(["stats"])
            assert [t.full_name for t in discovered] == ["raw_beszel.system_stats"]

            # Explicit schema inspection of an extension metadata view still works
            explicit = await backend.get_table_schema("timescaledb_information.hypertables")
            assert explicit is not None
            assert explicit.full_name == "timescaledb_information.hypertables"


class TestDirectBackendReadOnlySessions:
    @pytest.mark.asyncio
    async def test_file_backed_sqlite_rejects_writes_on_fresh_and_reused_connections(
        self, sqlite_db
    ):
        from sqlalchemy import text
        from sqlalchemy.exc import OperationalError

        async with DirectBackend(sqlite_db) as backend:
            # Reads and schema inspection work normally
            res = await backend.execute("SELECT count(*) FROM orders", max_rows=10)
            assert res.rows == [[5]]
            tables = await backend.list_tables()
            assert any(t.name == "orders" for t in tables)
            schema = await backend.get_table_schema("orders")
            assert schema is not None

            engine = backend._get_engine()

            # Direct write on a fresh protected connection must fail
            with pytest.raises((OperationalError, BackendError)), engine.begin() as conn:
                conn.execute(text("INSERT INTO customers VALUES (99, 'x@example.com', 'us')"))

            # Even if a caller resets PRAGMA query_only on a connection before returning it
            # to the pool, the next checkout re-enforces read-only protection.
            with engine.connect() as conn:
                conn.execute(text("PRAGMA query_only = OFF"))
            with pytest.raises((OperationalError, BackendError)), engine.begin() as conn:
                conn.execute(text("DELETE FROM customers WHERE customer_id = 1"))

            # Verify no rows were mutated
            after = await backend.execute("SELECT count(*) FROM customers", max_rows=10)
            assert after.rows == [[2]]

    @pytest.mark.asyncio
    async def test_file_backed_sqlite_readonly_opt_out_and_fail_closed(self, sqlite_db):
        from sqlkeeper.backends.direct import _apply_sqlite_readonly

        # Explicit opt-out allows writes
        async with DirectBackend(sqlite_db, read_only=False) as backend:
            await backend.execute(
                "INSERT INTO customers VALUES (50, 'optout@example.com', 'us')", max_rows=10
            )

        # If verification fails, _apply_sqlite_readonly fails closed with BackendError
        bad_cursor = MagicMock()
        bad_cursor.fetchone.return_value = (0,)
        bad_conn = MagicMock()
        bad_conn.cursor.return_value = bad_cursor
        with pytest.raises(BackendError, match="Failed to verify SQLite read-only session"):
            _apply_sqlite_readonly(bad_conn)

    def test_duckdb_dsn_defaults_file_backed_to_readonly_and_memory_to_writable(self):
        from sqlkeeper.backends.direct import (
            _is_in_memory_sqlite_dsn,
            _parse_duckdb_dsn,
        )

        assert _parse_duckdb_dsn("duckdb:///warehouse.duckdb") == ("warehouse.duckdb", True)
        assert _parse_duckdb_dsn("duckdb:///warehouse.duckdb?read_only=on") == (
            "warehouse.duckdb",
            True,
        )
        assert _parse_duckdb_dsn("duckdb:///warehouse.duckdb?read_only=false") == (
            "warehouse.duckdb",
            False,
        )
        assert _parse_duckdb_dsn("duckdb:///warehouse.duckdb", default_read_only=False) == (
            "warehouse.duckdb",
            False,
        )
        assert _parse_duckdb_dsn("duckdb:///:memory:") == (":memory:", False)
        for bad_ro in ("invalid", "%20", ""):
            with pytest.raises(BackendError, match="Invalid DuckDB read_only"):
                _parse_duckdb_dsn(f"duckdb:///warehouse.duckdb?read_only={bad_ro}")

        # SQLite URI & memory detection: require `uri=true` + `file:` scheme (and exact `:memory:`)
        assert _is_in_memory_sqlite_dsn("sqlite:///orders.db?mode=memory") is False
        assert _is_in_memory_sqlite_dsn("sqlite:///orders.db?uri=true&mode=memory") is False
        assert _is_in_memory_sqlite_dsn("sqlite:///file::memory:backup?uri=true") is False
        assert _is_in_memory_sqlite_dsn("sqlite:///file:memdb?mode=memory&uri=true") is True
        assert _is_in_memory_sqlite_dsn("sqlite:///file::memory:?cache=shared&uri=true") is True
        assert _is_in_memory_sqlite_dsn("sqlite:///:memory:") is True
        assert _is_in_memory_sqlite_dsn("sqlite://") is True

    @pytest.mark.asyncio
    async def test_sqlite_file_with_mode_memory_without_uri_and_injected_engine_are_readonly(
        self, tmp_path
    ):
        from sqlalchemy import create_engine, text
        from sqlalchemy.exc import OperationalError

        db_path = tmp_path / "orders.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE orders (id INTEGER)")
        conn.commit()
        conn.close()

        # 1. File DSN with `?mode=memory` without uri=true must still enforce read-only
        async with DirectBackend(f"sqlite:///{db_path}?mode=memory") as backend:
            engine = backend._get_engine()
            with pytest.raises((OperationalError, BackendError)), engine.begin() as c:
                c.execute(text("INSERT INTO orders VALUES (1)"))

        # 2. Injected real SQLAlchemy file Engine gets read-only protection even if caller
        #    passes a conflicting in-memory DSN (`sqlite://`)
        injected = create_engine(f"sqlite:///{db_path}")
        try:
            backend_inj = DirectBackend("sqlite://", engine=injected, read_only=True)
            assert backend_inj._get_engine() is injected
            with pytest.raises((OperationalError, BackendError)), injected.begin() as c:
                c.execute(text("INSERT INTO orders VALUES (2)"))
        finally:
            injected.dispose()

        # 3. Injected engine created without `uri=true` in its own URL must NOT be misclassified
        #    as in-memory just because DirectBackend received `connect_args={"uri": True}`.
        file_like_engine = create_engine("sqlite:///file:memdb?mode=memory")
        try:
            DirectBackend(
                engine=file_like_engine,
                connect_args={"uri": True},
                read_only=True,
            )
            assert len(list(file_like_engine.pool.dispatch.checkout.listeners)) >= 1
        finally:
            file_like_engine.dispose()

        # 4. Conflicting backend scheme between DSN and injected engine is rejected
        sqlite_mem = create_engine("sqlite:///:memory:")
        try:
            with pytest.raises(ValueError, match="Conflicting DSN scheme"):
                DirectBackend("postgresql://u:p@localhost/db", engine=sqlite_mem)
        finally:
            sqlite_mem.dispose()

    @pytest.mark.asyncio
    async def test_file_backed_duckdb_real_readonly_protection(self, tmp_path):
        duckdb = pytest.importorskip("duckdb")
        db_file = tmp_path / "ro_test.duckdb"
        setup = duckdb.connect(str(db_file))
        setup.execute("CREATE TABLE items (id INTEGER, name VARCHAR)")
        setup.execute("INSERT INTO items VALUES (1, 'alpha'), (2, 'beta')")
        setup.close()

        async with DirectBackend(f"duckdb:///{db_file}") as backend:
            res = await backend.execute("SELECT * FROM items ORDER BY id", max_rows=10)
            assert res.rows == [[1, "alpha"], [2, "beta"]]
            schema = await backend.get_table_schema("items")
            assert schema is not None
            assert [c.name for c in schema.columns] == ["id", "name"]

            # Direct write through the protected DuckDB session must fail
            with pytest.raises(BackendError):
                await backend.execute("INSERT INTO items VALUES (3, 'gamma')", max_rows=10)

    def test_postgres_readonly_listeners_apply_on_connect_and_checkout_and_fail_closed(self):
        from sqlalchemy.dialects.postgresql.base import PGDialect
        from sqlalchemy.engine import Engine
        from sqlalchemy.engine.url import make_url
        from sqlalchemy.pool import QueuePool

        from sqlkeeper.backends.direct import _apply_postgres_readonly

        executed: list[str] = []

        class FakePgCursor:
            def execute(self, sql):
                executed.append(sql)

            def close(self):
                pass

        class FakePgConn:
            autocommit = False

            def __init__(self):
                self.commits = 0
                self.rollbacks = 0

            def cursor(self):
                return FakePgCursor()

            def commit(self):
                self.commits += 1

            def rollback(self):
                self.rollbacks += 1

        pg_conn = FakePgConn()
        _apply_postgres_readonly(pg_conn)
        assert executed == ["SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY"]
        assert pg_conn.commits == 1

        # Verify public constructor attaches connect and checkout listeners on a real PG Engine
        pg_engine = Engine(
            QueuePool(lambda: pg_conn),
            PGDialect(),
            make_url("postgresql+psycopg://u:p@localhost/db"),
        )
        DirectBackend(
            dsn="postgresql+psycopg://u:p@localhost/db",
            engine=pg_engine,
            read_only=True,
        )
        connect_listeners = list(pg_engine.pool.dispatch.connect.listeners)
        checkout_listeners = list(pg_engine.pool.dispatch.checkout.listeners)
        assert len(connect_listeners) >= 1
        assert len(checkout_listeners) >= 1
        # Invoke both listeners to confirm fresh & reused connections apply read-only mode
        connect_listeners[-1](pg_conn, None)
        checkout_listeners[-1](pg_conn, None, None)
        assert executed == [
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
            "SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY",
        ]
        assert pg_conn.commits == 3
        pg_engine.dispose()

        # Verify fail-closed behavior when server/driver rejects SET SESSION CHARACTERISTICS
        failing_cursor = MagicMock()
        failing_cursor.execute.side_effect = RuntimeError("permission denied")
        failing_conn = MagicMock()
        failing_conn.autocommit = False
        failing_conn.cursor.return_value = failing_cursor
        with pytest.raises(BackendError, match="Failed to enable PostgreSQL read-only session"):
            _apply_postgres_readonly(failing_conn)
        failing_conn.rollback.assert_called_once()


class TestDirectBackendQueryTimeouts:
    @pytest.mark.asyncio
    async def test_sqlite_slow_query_cancelled_without_affecting_unrelated_or_subsequent_queries(
        self, sqlite_db
    ):
        import asyncio
        import time

        from sqlkeeper.backends import BackendTimeoutError

        slow_sql = (
            "WITH RECURSIVE cnt(x) AS ("
            "SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 50000000"
            ") SELECT count(*) FROM cnt"
        )

        async with DirectBackend(sqlite_db, query_timeout_seconds=0.15) as backend:
            t0 = time.monotonic()
            # Run a slow query and an unrelated fast query concurrently
            slow_task = asyncio.create_task(backend.execute(slow_sql, max_rows=10))
            fast_task = asyncio.create_task(
                backend.execute("SELECT count(*) FROM orders", max_rows=10)
            )

            fast_res = await fast_task
            assert fast_res.rows == [[5]]

            with pytest.raises(BackendTimeoutError, match="timed out.*SQLite"):
                await slow_task

            elapsed = time.monotonic() - t0
            assert elapsed < 3.0, f"Slow SQLite query was not cancelled promptly ({elapsed:.2f}s)"

            # Subsequent query on the same backend succeeds cleanly
            after = await backend.execute("SELECT order_id FROM orders ORDER BY order_id", max_rows=2)
            assert after.rows == [[101], [102]]

    @pytest.mark.asyncio
    async def test_duckdb_slow_query_cancelled_and_subsequent_query_succeeds(self):
        import asyncio
        import time

        pytest.importorskip("duckdb")
        from sqlkeeper.backends import BackendTimeoutError

        slow_sql = "SELECT count(*) FROM range(50000000) t1, range(50000000) t2"

        async with DirectBackend("duckdb:///:memory:", query_timeout_seconds=0.15) as backend:
            t0 = time.monotonic()
            slow_task = asyncio.create_task(backend.execute(slow_sql, max_rows=10))
            fast_task = asyncio.create_task(backend.execute("SELECT 42 AS answer", max_rows=10))

            fast_res = await fast_task
            assert fast_res.rows == [[42]]

            with pytest.raises(BackendTimeoutError, match="timed out.*DuckDB"):
                await slow_task

            assert time.monotonic() - t0 < 3.0

            after = await backend.execute("SELECT 99 AS ok", max_rows=10)
            assert after.rows == [[99]]

    @pytest.mark.asyncio
    async def test_postgres_sets_local_statement_timeout_and_maps_cancel_error(self):
        from sqlkeeper.backends import BackendTimeoutError

        executed_sql: list[str] = []

        mock_conn = MagicMock()

        def _fake_execute(stmt):
            sql_text = str(stmt)
            executed_sql.append(sql_text)
            if "pg_sleep" in sql_text:
                raise RuntimeError("canceling statement due to statement timeout (SQLSTATE 57014)")
            res = MagicMock()
            res.returns_rows = True
            res.keys.return_value = ["ok"]
            res.fetchmany.return_value = [(1,)]
            return res

        mock_conn.execute.side_effect = _fake_execute
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = None

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        backend = DirectBackend(
            dsn="postgresql+psycopg://u:p@localhost/db",
            engine=mock_engine,
            query_timeout_seconds=0.25,
        )
        with pytest.raises(BackendTimeoutError, match="timed out.*PostgreSQL"):
            await backend.execute("SELECT pg_sleep(10)", max_rows=10)

        assert any("SET LOCAL statement_timeout = 250" in s for s in executed_sql)

        # Subsequent query succeeds
        ok = await backend.execute("SELECT 1 AS ok", max_rows=10)
        assert ok.rows == [[1]]

    def test_trino_dbapi_cursor_cancelled_on_timeout_and_next_query_succeeds(self):
        import threading
        import time

        from sqlkeeper.backends import BackendTimeoutError

        cancelled_event = threading.Event()
        cancel_calls = 0

        class FakeTrinoCursor:
            description = (("val",),)

            def execute(self, sql):
                if "SLOW" in sql:
                    # Wait until cancel() fires
                    cancelled_event.wait(timeout=5.0)
                    raise RuntimeError("Query was cancelled")
                self._rows = [(7,)]

            def fetchmany(self, n):
                return self._rows[:n]

            def cancel(self):
                nonlocal cancel_calls
                cancel_calls += 1
                cancelled_event.set()

            def close(self):
                pass

        class FakeTrinoConn:
            def cursor(self):
                return FakeTrinoCursor()

        backend = DirectBackend(
            dsn="trino://user@localhost:8080/iceberg",
            engine=MagicMock(),
            query_timeout_seconds=0.1,
        )
        t0 = time.monotonic()
        with pytest.raises(BackendTimeoutError, match="timed out.*Trino"):
            backend._execute_trino_dbapi_with_timeout(
                FakeTrinoConn(), "SELECT SLOW", max_rows=10, timeout=0.1
            )
        assert cancel_calls == 1
        assert time.monotonic() - t0 < 2.0

        cols, rows, trunc = backend._execute_trino_dbapi_with_timeout(
            FakeTrinoConn(), "SELECT 7", max_rows=10, timeout=2.0
        )
        assert cols == ["val"]
        assert rows == [[7]]
        assert trunc is False

    def test_bigquery_job_cancelled_on_timeout_and_next_query_succeeds(self):
        import threading
        import time

        from sqlkeeper.backends import BackendTimeoutError

        cancelled = threading.Event()
        cancel_calls = 0

        class FakeRow:
            _fields = ("val",)

            def values(self):
                return (7,)

        class FakeResult:
            schema = None

            def __iter__(self):
                return iter([FakeRow()])

        class FakeJob:
            def __init__(self, slow):
                self.slow = slow

            def result(self):
                if self.slow:
                    cancelled.wait(timeout=5.0)
                    raise RuntimeError("499 Query cancelled by user")
                return FakeResult()

            def cancel(self):
                nonlocal cancel_calls
                cancel_calls += 1
                cancelled.set()

            def done(self):
                return False

        class FakeClient:
            def __init__(self):
                self.jobs = iter([FakeJob(True), FakeJob(False)])

            def query(self, sql):
                return next(self.jobs)

        backend = DirectBackend(
            dsn="bigquery://dp-ps-prod",
            engine=MagicMock(),
            query_timeout_seconds=0.1,
        )
        client = FakeClient()
        t0 = time.monotonic()
        with pytest.raises(BackendTimeoutError, match="timed out.*BigQuery"):
            backend._execute_bigquery_with_timeout(client, "SELECT SLOW", 10, 0.1)
        assert cancel_calls == 1
        assert time.monotonic() - t0 < 2.0

        cols, rows, trunc = backend._execute_bigquery_with_timeout(
            client, "SELECT 7", 10, 2.0
        )
        assert cols == ["val"]
        assert rows == [[7]]
        assert trunc is False

    @pytest.mark.asyncio
    async def test_execute_routes_bigquery_through_timeout_path(self):
        # _execute_sqlalchemy must route BigQuery through the timeout path
        # whenever a timeout is configured, instead of an unbounded execute.
        class FakeRow:
            _fields = ("ok",)

            def values(self):
                return (1,)

        class FakeResult:
            schema = None

            def __iter__(self):
                return iter([FakeRow()])

        class FakeJob:
            def result(self):
                return FakeResult()

            def cancel(self):
                pass

            def done(self):
                return True

        class FakeClient:
            def __init__(self):
                self.queried: list[str] = []

            def query(self, sql):
                self.queried.append(sql)
                return FakeJob()

        fake_client = FakeClient()

        mock_conn = MagicMock()
        mock_conn.connection.dbapi_connection._client = fake_client
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = None
        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        backend = DirectBackend(
            dsn="bigquery://dp-ps-prod",
            engine=mock_engine,
            query_timeout_seconds=5.0,
        )
        result = await backend.execute("SELECT 1 AS ok", max_rows=10)

        assert fake_client.queried == ["SELECT 1 AS ok"]
        assert result.rows == [[1]]
        # The unbounded SQLAlchemy execute path must not have been used.
        mock_conn.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_shared_in_memory_sqlite_concurrent_timeouts_do_not_clobber_handlers(self):
        import asyncio

        from sqlalchemy import create_engine
        from sqlalchemy.pool import StaticPool

        from sqlkeeper.backends import BackendTimeoutError

        slow_sql = (
            "WITH RECURSIVE cnt(x) AS ("
            "SELECT 1 UNION ALL SELECT x + 1 FROM cnt WHERE x < 50000000"
            ") SELECT count(*) FROM cnt"
        )
        # Verify serialization across TWO separate DirectBackend instances sharing one StaticPool
        shared_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        try:
            b1 = DirectBackend(engine=shared_engine, query_timeout_seconds=0.12)
            b2 = DirectBackend(engine=shared_engine, query_timeout_seconds=5.0)

            slow_task = asyncio.create_task(b1.execute(slow_sql, max_rows=5))
            fast_task = asyncio.create_task(b2.execute("SELECT 42 AS ok", max_rows=5))

            with pytest.raises(BackendTimeoutError, match="SQLite"):
                await slow_task

            fast_res = await fast_task
            assert fast_res.rows == [[42]]
        finally:
            shared_engine.dispose()

    def test_rejects_non_finite_timeout_values(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                DirectBackend("sqlite:///:memory:", query_timeout_seconds=bad)
