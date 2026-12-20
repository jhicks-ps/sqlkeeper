"""Direct database execution backend (SQLite, native DuckDB, SQLAlchemy 2.0)."""

from __future__ import annotations

import json
import math
import re
import threading
import time
import weakref
from contextlib import nullcontext
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import anyio
from concurrent.futures import ThreadPoolExecutor
from loguru import logger
from sqlalchemy import create_engine, event, inspect, text
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.engine.url import make_url
from sqlalchemy.pool import StaticPool

from sqlkeeper.backends.base import (
    BackendAuthError,
    BackendError,
    BackendExecutionResult,
    BackendTimeoutError,
    ColumnInfo,
    ExecutionBackend,
    PreflightEstimate,
    TableInfo,
)
from sqlkeeper.config import _BYTE_UNIT_MULTIPLIERS, _parse_bool, format_byte_size
from sqlkeeper.validator import normalize_table_name, validate

_PREFLIGHT_ELIGIBLE_STATEMENT_TYPES: frozenset[str] = frozenset(
    {"SELECT", "UNION", "INTERSECT", "EXCEPT"}
)

_SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {
        "information_schema",
        "pg_catalog",
        "pg_toast",
        "sys",
        "mysql",
        "performance_schema",
        "sqlite_temp_master",
        "temp",
        "timescaledb_information",
        "timescaledb_experimental",
    }
)

_SYSTEM_SCHEMA_PREFIXES: tuple[str, ...] = (
    "pg_temp_",
    "pg_toast_temp_",
    "_timescaledb_",
)


def _is_system_schema(schema: str) -> bool:
    """Return True for built-in database or TimescaleDB internal/extension schemas."""
    lowered = schema.lower()
    return lowered in _SYSTEM_SCHEMAS or lowered.startswith(_SYSTEM_SCHEMA_PREFIXES)

_SAFE_IDENT_RE = re.compile(r"^[A-Za-z0-9_]+$")
_READONLY_ENGINES_LOCK = threading.Lock()
_READONLY_PROTECTED_ENGINES: weakref.WeakSet[Engine] = weakref.WeakSet()

# Cap on concurrent per-schema metadata listings in _list_tables_sqlalchemy.
_LIST_TABLES_MAX_WORKERS = 16
_SQLITE_POOL_LOCKS_GUARD = threading.Lock()
_SQLITE_POOL_LOCKS: weakref.WeakKeyDictionary[Any, threading.Lock] = (
    weakref.WeakKeyDictionary()
)


def _get_sqlite_shared_lock(engine: Engine) -> threading.Lock:
    """Return a shared lock keyed by the engine's pool so all backends sharing a StaticPool serialize."""
    key = getattr(engine, "pool", None) or engine
    with _SQLITE_POOL_LOCKS_GUARD:
        lock = _SQLITE_POOL_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _SQLITE_POOL_LOCKS[key] = lock
        return lock


def _parse_table_parts(table_name: str) -> tuple[str, str, str]:
    """Split a 1-, 2-, or 3-part table identifier into (catalog, schema, name)."""
    cleaned = [p.strip().strip('"`[]') for p in table_name.strip().split(".") if p.strip()]
    if len(cleaned) == 1:
        return "", "", cleaned[0]
    if len(cleaned) == 2:
        return "", cleaned[0], cleaned[1]
    if len(cleaned) >= 3:
        return cleaned[0], cleaned[1], cleaned[2]
    return "", "", ""


def _is_in_memory_sqlite_dsn(
    dsn: str, connect_args: dict[str, Any] | None = None
) -> bool:
    """Return True only if SQLAlchemy/SQLite will actually open an in-memory database.

    Matches ``sqlite://``, ``sqlite:///``, ``sqlite:///:memory:``, and true SQLite URI
    in-memory targets where ``uri=true`` is enabled AND the filename uses the ``file:``
    URI prefix with either exact path ``:memory:`` (e.g. ``file::memory:`` /
    ``file::memory:?cache=shared``) or ``mode=memory`` (e.g. ``file:memdb?mode=memory``).

    Disk targets like ``sqlite:///orders.db?mode=memory``,
    ``sqlite:///orders.db?uri=true&mode=memory`` (missing ``file:`` prefix), and
    ``sqlite:///file::memory:backup?uri=true`` return ``False``.
    """
    if not dsn:
        return False
    try:
        url = make_url(dsn)
    except Exception:
        return False
    if url.get_backend_name().lower() != "sqlite":
        return False

    db = url.database
    if db is None or db == "" or db == ":memory:":
        return True

    raw_uri_q = url.query.get("uri")
    uri_q = raw_uri_q[0] if isinstance(raw_uri_q, (list, tuple)) else raw_uri_q
    uri_enabled = bool((connect_args or {}).get("uri"))
    if uri_q is not None and str(uri_q).strip():
        try:
            uri_enabled = uri_enabled or _parse_bool(uri_q)
        except ValueError:
            pass

    # SQLite only interprets URI syntax (including mode=memory / :memory:) when BOTH
    # uri=True is enabled AND the database target begins with the `file:` URI scheme.
    if uri_enabled and db.lower().startswith("file:"):
        after_file = db[5:]
        uri_path, _, embedded_query = after_file.partition("?")
        if uri_path == ":memory:":
            return True

        raw_mode = url.query.get("mode")
        mode_val = raw_mode[0] if isinstance(raw_mode, (list, tuple)) else raw_mode
        if mode_val is not None and str(mode_val).strip().lower() == "memory":
            return True
        if embedded_query:
            embedded_qs = parse_qs(embedded_query, keep_blank_values=True)
            if any(v.strip().lower() == "memory" for v in embedded_qs.get("mode", [])):
                return True

    return False


def _parse_duckdb_dsn(dsn: str, *, default_read_only: bool = True) -> tuple[str, bool]:
    """Parse duckdb:// DSN into (database_path, read_only).

    File-backed DuckDB databases default to ``default_read_only`` (``True``) unless
    explicitly overridden via ``?read_only=false``. Blank, whitespace-only, or
    unrecognized Boolean values for ``read_only`` raise ``BackendError`` rather than
    silently disabling protection. In-memory DuckDB databases always return ``False``.
    """
    parsed = urlparse(dsn)
    qs = parse_qs(parsed.query, keep_blank_values=True)
    if "read_only" in qs:
        raw_ro = qs["read_only"][0]
        if not str(raw_ro).strip():
            raise BackendError(
                f"Invalid DuckDB read_only query parameter: {raw_ro!r}. "
                "Use true/false, 1/0, yes/no, or on/off."
            )
        try:
            read_only = _parse_bool(raw_ro)
        except ValueError as exc:
            raise BackendError(
                f"Invalid DuckDB read_only query parameter: {raw_ro!r}. "
                "Use true/false, 1/0, yes/no, or on/off."
            ) from exc
    else:
        read_only = default_read_only

    # Handle duckdb:///:memory:, duckdb://:memory:, duckdb:///abs/path, duckdb://rel/path
    raw_after_scheme = dsn.split("://", 1)[1].split("?", 1)[0]
    if raw_after_scheme in ("", ":memory:", "/:memory:"):
        return ":memory:", False

    if raw_after_scheme.startswith("/"):
        # duckdb:///relative.duckdb -> relative.duckdb; duckdb:////abs/path -> /abs/path
        path = raw_after_scheme[1:]
        if path == ":memory:":
            return ":memory:", False
        return unquote(path), read_only

    return unquote(raw_after_scheme), read_only


def _apply_sqlite_readonly(dbapi_conn: Any) -> None:
    """Enable and verify SQLite PRAGMA query_only = ON on a DBAPI connection."""
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA query_only = ON")
        cursor.execute("PRAGMA query_only")
        row = cursor.fetchone()
        if not row or int(row[0]) != 1:
            raise BackendError(
                "Failed to verify SQLite read-only session: PRAGMA query_only did not report ON."
            )
    except BackendError:
        raise
    except Exception as exc:
        raise BackendError(
            f"Failed to enable SQLite read-only session (PRAGMA query_only = ON): {exc}"
        ) from exc
    finally:
        try:
            cursor.close()
        except Exception:
            pass


def _apply_postgres_readonly(dbapi_conn: Any) -> None:
    """Enable PostgreSQL session-level read-only transactions on a DBAPI connection."""
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
        if not getattr(dbapi_conn, "autocommit", False):
            dbapi_conn.commit()
    except Exception as exc:
        try:
            if not getattr(dbapi_conn, "autocommit", False):
                dbapi_conn.rollback()
        except Exception:
            pass
        raise BackendError(
            f"Failed to enable PostgreSQL read-only session: {exc}"
        ) from exc
    finally:
        try:
            cursor.close()
        except Exception:
            pass


def _infer_catalog_from_dsn(dsn: str) -> str:
    """Extract default catalog name from DSN path for multi-catalog engines (e.g. Trino)."""
    if not dsn or "://" not in dsn:
        return ""
    scheme = dsn.split("://", 1)[0].split("+", 1)[0].lower()
    if scheme not in ("trino", "presto", "snowflake", "bigquery", "databricks"):
        return ""
    parsed = urlparse(dsn)
    segments = [seg for seg in parsed.path.split("/") if seg]
    return unquote(segments[0]) if segments else ""


def _extract_error_without_sql(exc: Exception) -> tuple[BaseException, str]:
    """Return the underlying DBAPI exception (when present) and message text without SQL."""
    orig = getattr(exc, "orig", None)
    if isinstance(orig, BaseException):
        return orig, str(orig)
    raw_msg = str(exc.args[0]) if hasattr(exc, "statement") and exc.args else str(exc)
    if "\n[SQL:" in raw_msg:
        raw_msg = raw_msg.split("\n[SQL:", 1)[0]
    return exc, raw_msg


_NON_AUTH_ERROR_CLASS_TOKENS: tuple[str, ...] = (
    "conversionexception",
    "conversionerror",
    "dataerror",
    "invalidtextrepresentation",
    "invalidinputexception",
    "invalidparametervalue",
    "numericvalueoutofrange",
    "invaliddatetimeformat",
    "divisionbyzero",
    "outofrangeexception",
    "parserexception",
    "binderexception",
    "catalogexception",
    "syntaxerror",
    "typeerror",
    "valueerror",
)

_NON_AUTH_MESSAGE_MARKERS: tuple[str, ...] = (
    "conversion error:",
    "could not convert string",
    "invalid input syntax for type",
    "cannot cast",
    "failed to cast",
    "data exception",
    "division by zero",
)


def _is_non_auth_data_error(exc: Exception, target: BaseException, low_msg: str) -> bool:
    """Return True if ``exc`` is clearly a data/conversion/syntax error rather than auth."""
    for err in (exc, target):
        pgcode = getattr(err, "pgcode", None) or getattr(err, "sqlstate", None)
        if isinstance(pgcode, str):
            code_u = pgcode.upper()
            if code_u.startswith(("22", "23")) or code_u == "42601":
                return True
        for cls in type(err).__mro__:
            cls_low = cls.__name__.lower()
            if any(tok in cls_low for tok in _NON_AUTH_ERROR_CLASS_TOKENS):
                return True
    return any(marker in low_msg for marker in _NON_AUTH_MESSAGE_MARKERS)


def _is_auth_failure(exc: Exception) -> bool:
    if isinstance(exc, BackendAuthError):
        return True
    target, msg = _extract_error_without_sql(exc)

    # 1. Structured driver / HTTP / SQLSTATE auth error codes
    pgcode = getattr(target, "pgcode", None) or getattr(target, "sqlstate", None)
    if isinstance(pgcode, str) and pgcode.upper() in ("28000", "28P01"):
        return True
    for attr in ("status_code", "code", "http_status", "error_code"):
        val = getattr(target, attr, None)
        if val in (401, 403, "401", "403"):
            return True
    resp = getattr(target, "response", None)
    if resp is not None and getattr(resp, "status_code", None) in (401, 403):
        return True

    # 2. Auth-specific driver exception class names
    cls_name = type(target).__name__.lower()
    if any(
        tok in cls_name
        for tok in (
            "authenticationerror",
            "unauthorized",
            "forbidden",
            "invalidcredentials",
        )
    ):
        return True

    # Never misclassify data/conversion/syntax errors (whose values may contain
    # words like "unauthorized") as authentication failures.
    low = msg.lower()
    if _is_non_auth_data_error(exc, target, low):
        return False

    # 3. Specific auth phrases on the underlying error (never matching SQL text or bare "401")
    if "httperror" in cls_name and re.search(r"\b(?:401|403)\b", low):
        return True
    if re.search(r"\b(?:http|status(?:\s+code)?|error)\s*[:=]?\s*(?:401|403)\b", low):
        return True
    if re.search(r"\b401\s+unauthorized\b|\b403\s+forbidden\b", low):
        return True
    return (
        "unauthorized" in low
        or "authentication failed" in low
        or "invalid credentials" in low
        or "password authentication failed" in low
        or "access denied" in low
    )


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    """Return exc and its underlying orig/__cause__/__context__ chain without cycles."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        chain.append(cur)
        nxt = getattr(cur, "orig", None)
        if isinstance(nxt, BaseException) and id(nxt) not in seen:
            cur = nxt
            continue
        nxt = cur.__cause__ if cur.__cause__ is not None else cur.__context__
        cur = nxt if isinstance(nxt, BaseException) else None
    return chain


def _is_timeout_failure(exc: Exception) -> bool:
    for err in _iter_exception_chain(exc):
        if isinstance(err, (TimeoutError, BackendTimeoutError)):
            return True
        cls_name = type(err).__name__.lower()
        if (
            "timeout" in cls_name
            or "querycanceled" in cls_name
            or "interruptexception" in cls_name
        ):
            return True
        _, msg_raw = (
            _extract_error_without_sql(err)
            if isinstance(err, Exception)
            else (err, str(err))
        )
        msg = msg_raw.lower()
        if (
            "statement timeout" in msg
            or "canceling statement due to statement timeout" in msg
            or "57014" in msg
            or "exceeded maximum time" in msg
            or "query was canceled" in msg
            or "query was cancelled" in msg
            or "read timed out" in msg
            or "connect timed out" in msg
            or "timed out" in msg
            or ("interrupted" in msg and "sqlite" in cls_name + msg)
        ):
            return True
    return False


_METRIC_SUFFIX_MULTIPLIERS: dict[str, float] = {
    "": 1.0,
    "k": 1e3,
    "m": 1e6,
    "g": 1e9,
    "t": 1e12,
    "p": 1e15,
}
_METRIC_NUM_RE = re.compile(
    r"^\s*([0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*([kKmMgGtTpP]?)\s*$"
)
_TRINO_DATA_SIZE_RE = re.compile(
    r"^\s*([0-9][0-9,]*(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z]*)\s*$"
)
_TRINO_ESTIMATES_RE = re.compile(r"Estimates\s*:\s*(.*)$", re.IGNORECASE)
_TRINO_BRACE_BLOCK_RE = re.compile(r"\{([^}]+)\}")
_TRINO_OP_LINE_RE = re.compile(
    r"^(?:[\s|│├└]*[-─]\s+([A-Za-z][A-Za-z0-9_]*)\b|\s*([A-Za-z][A-Za-z0-9_]*)\s*(?:\[|=>))"
)
_TRINO_ROWS_RE = re.compile(
    r"rows\s*:\s*([^\s,(}]+)(?:\s*\(([^)]+)\))?", re.IGNORECASE
)
_TRINO_CPU_RE = re.compile(r"cpu\s*:\s*([^\s,}]+)", re.IGNORECASE)


def _is_trino_scan_operator(name: str) -> bool:
    """Return True for Trino/Presto table-scanning operators (not RemoteSource/Exchange/Limit)."""
    low = name.strip().lower()
    if not low:
        return False
    if low in ("tablescan", "indexsource"):
        return True
    return low.startswith("scan")


def _strip_trailing_semicolons(sql: str) -> str:
    return sql.strip().rstrip(";").strip()


def _parse_finite_nonneg_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(parsed) or parsed < 0:
        return None
    return parsed


def _parse_metric_number(raw: str) -> float | None:
    cleaned = raw.strip()
    if not cleaned or cleaned in ("?", "NaN", "nan", "Infinity", "-Infinity"):
        return None
    match = _METRIC_NUM_RE.match(cleaned)
    if not match:
        return None
    num_str = match.group(1).replace(",", "")
    suffix = match.group(2).lower()
    mult = _METRIC_SUFFIX_MULTIPLIERS.get(suffix)
    if mult is None:
        return None
    try:
        val = float(num_str) * mult
    except ValueError:
        return None
    return val if math.isfinite(val) and val >= 0 else None


def _parse_trino_data_size(raw: str) -> int | None:
    cleaned = raw.strip()
    if not cleaned or cleaned in ("?", "NaN", "nan", "Infinity", "-Infinity"):
        return None
    match = _TRINO_DATA_SIZE_RE.match(cleaned)
    if not match:
        return None
    num_str = match.group(1).replace(",", "")
    unit = match.group(2).lower()
    mult = _BYTE_UNIT_MULTIPLIERS.get(unit)
    if mult is None:
        return None
    try:
        val = float(num_str) * mult
    except ValueError:
        return None
    if not math.isfinite(val) or val < 0:
        return None
    return round(val)


def _format_estimate_summary(
    label: str,
    *,
    estimated_bytes: int | None = None,
    estimated_rows: int | None = None,
    estimated_cost: float | None = None,
    cost_label: str = "cost",
) -> str:
    parts: list[str] = []
    if estimated_bytes is not None:
        parts.append(f"{format_byte_size(estimated_bytes)} ({estimated_bytes:,} bytes)")
    if estimated_rows is not None:
        parts.append(f"~{estimated_rows:,} rows")
    if estimated_cost is not None:
        parts.append(f"{cost_label} {estimated_cost:,.2f}")
    return f"{label}: {', '.join(parts)}" if parts else label


def parse_postgres_explain_json(raw_plan: Any) -> PreflightEstimate:
    """Parse PostgreSQL ``EXPLAIN (FORMAT JSON)`` output into a ``PreflightEstimate``."""
    data: Any = raw_plan
    if isinstance(raw_plan, str):
        try:
            data = json.loads(raw_plan)
        except json.JSONDecodeError as exc:
            return PreflightEstimate(
                supported=False,
                engine="postgres",
                diagnostic=f"Failed to parse PostgreSQL EXPLAIN JSON: {exc}",
            )

    plan: dict[str, Any] | None = None
    if isinstance(data, list) and data and isinstance(data[0], dict):
        candidate = data[0].get("Plan")
        if isinstance(candidate, dict):
            plan = candidate
    elif isinstance(data, dict):
        if isinstance(data.get("Plan"), dict):
            plan = data["Plan"]
        elif "Node Type" in data or "Plan Rows" in data or "Total Cost" in data:
            plan = data

    if plan is None:
        return PreflightEstimate(
            supported=False,
            engine="postgres",
            diagnostic="PostgreSQL EXPLAIN (FORMAT JSON) output did not contain a Plan object.",
        )

    root_cost = _parse_finite_nonneg_float(plan.get("Total Cost"))
    max_cost: float | None = None
    max_rows = 0.0
    leaf_rows_sum = 0.0
    any_rows = False
    any_leaf_rows = False

    def _walk(node: dict[str, Any]) -> None:
        nonlocal max_cost, max_rows, leaf_rows_sum, any_rows, any_leaf_rows
        cost = _parse_finite_nonneg_float(node.get("Total Cost"))
        if cost is not None:
            max_cost = cost if max_cost is None else max(max_cost, cost)

        rows = _parse_finite_nonneg_float(node.get("Plan Rows"))
        children = [c for c in (node.get("Plans") or []) if isinstance(c, dict)]
        if rows is not None:
            any_rows = True
            max_rows = max(max_rows, rows)
            if not children:
                any_leaf_rows = True
                leaf_rows_sum += rows

        for child in children:
            _walk(child)

    _walk(plan)

    estimated_cost = root_cost if root_cost is not None else max_cost
    estimated_rows = (
        round(max(leaf_rows_sum if any_leaf_rows else 0.0, max_rows))
        if any_rows
        else None
    )

    if estimated_rows is None and estimated_cost is None:
        return PreflightEstimate(
            supported=False,
            engine="postgres",
            diagnostic="PostgreSQL EXPLAIN returned no Plan Rows or Total Cost estimates.",
        )

    return PreflightEstimate(
        supported=True,
        engine="postgres",
        estimated_rows=estimated_rows,
        estimated_cost=estimated_cost,
        summary=_format_estimate_summary(
            "PostgreSQL EXPLAIN",
            estimated_rows=estimated_rows,
            estimated_cost=estimated_cost,
        ),
    )


def parse_trino_explain_json(raw_plan: Any, *, engine: str = "trino") -> PreflightEstimate:
    """Parse Trino/Presto ``EXPLAIN (FORMAT JSON)`` output into a ``PreflightEstimate``."""
    data: Any = raw_plan
    if isinstance(raw_plan, str):
        try:
            data = json.loads(raw_plan)
        except json.JSONDecodeError as exc:
            return PreflightEstimate(
                supported=False,
                engine=engine,
                diagnostic=f"Failed to parse {engine.title()} EXPLAIN JSON: {exc}",
            )

    roots: list[dict[str, Any]] = []
    if isinstance(data, dict):
        if any(k in data for k in ("estimates", "children", "name")):
            roots = [data]
        else:
            roots = [v for v in data.values() if isinstance(v, dict)]
    elif isinstance(data, list):
        roots = [v for v in data if isinstance(v, dict)]

    if not roots:
        return PreflightEstimate(
            supported=False,
            engine=engine,
            diagnostic=f"{engine.title()} EXPLAIN JSON did not contain any plan fragments.",
        )

    scan_node_count = 0
    scan_rows_sum = 0.0
    scan_bytes_sum = 0.0
    scan_rows_known = 0
    scan_bytes_known = 0
    scan_cpu_known = 0
    scan_rows_unknown = 0
    scan_bytes_unknown = 0
    non_scan_max_rows = 0.0
    non_scan_max_bytes = 0.0
    any_non_scan_rows = False
    any_non_scan_bytes = False
    total_cpu_cost = 0.0
    any_cpu = False

    def _walk(node: dict[str, Any]) -> None:
        nonlocal scan_node_count, scan_rows_sum, scan_bytes_sum
        nonlocal scan_rows_known, scan_bytes_known, scan_cpu_known
        nonlocal scan_rows_unknown, scan_bytes_unknown
        nonlocal non_scan_max_rows, non_scan_max_bytes, any_non_scan_rows, any_non_scan_bytes
        nonlocal total_cpu_cost, any_cpu

        children = [c for c in (node.get("children") or []) if isinstance(c, dict)]
        op_name = str(node.get("name") or "")
        is_scan = _is_trino_scan_operator(op_name)
        raw_estimates = node.get("estimates")
        if isinstance(raw_estimates, dict):
            estimates_list = [raw_estimates]
        elif isinstance(raw_estimates, list):
            estimates_list = [e for e in raw_estimates if isinstance(e, dict)]
        else:
            estimates_list = []

        if is_scan:
            scan_node_count += 1
            # Per Trino EXPLAIN docs, combined scan operators (e.g. ScanFilterProject)
            # list estimates in logical order [scan, filter, project]; index 0 is the scan.
            scan_est = estimates_list[0] if estimates_list else {}
            rows = _parse_finite_nonneg_float(scan_est.get("outputRowCount"))
            if rows is not None:
                scan_rows_known += 1
                scan_rows_sum += rows
            else:
                scan_rows_unknown += 1

            size_bytes = _parse_finite_nonneg_float(scan_est.get("outputSizeInBytes"))
            if size_bytes is not None:
                scan_bytes_known += 1
                scan_bytes_sum += size_bytes
            else:
                scan_bytes_unknown += 1

            if _parse_finite_nonneg_float(scan_est.get("cpuCost")) is not None:
                scan_cpu_known += 1
        else:
            for est in estimates_list:
                rows = _parse_finite_nonneg_float(est.get("outputRowCount"))
                if rows is not None:
                    any_non_scan_rows = True
                    non_scan_max_rows = max(non_scan_max_rows, rows)
                size_bytes = _parse_finite_nonneg_float(est.get("outputSizeInBytes"))
                if size_bytes is not None:
                    any_non_scan_bytes = True
                    non_scan_max_bytes = max(non_scan_max_bytes, size_bytes)

        for est in estimates_list:
            cpu = _parse_finite_nonneg_float(est.get("cpuCost"))
            if cpu is not None:
                any_cpu = True
                total_cpu_cost += cpu

        for child in children:
            _walk(child)

    for root in roots:
        _walk(root)

    diagnostics: list[str] = []
    if scan_node_count > 0:
        estimated_rows = round(scan_rows_sum) if scan_rows_known > 0 else None
        estimated_bytes = round(scan_bytes_sum) if scan_bytes_known > 0 else None
        estimated_cost = total_cpu_cost if (any_cpu and scan_cpu_known > 0) else None
        if scan_bytes_unknown > 0 or scan_rows_unknown > 0:
            missing_parts = []
            if scan_bytes_unknown > 0:
                missing_parts.append(f"bytes ({scan_bytes_unknown}/{scan_node_count} scan(s))")
            if scan_rows_unknown > 0:
                missing_parts.append(f"rows ({scan_rows_unknown}/{scan_node_count} scan(s))")
            diagnostics.append(
                f"{engine.title()} EXPLAIN lacked scan statistics for "
                + " and ".join(missing_parts)
                + " (table statistics may be unavailable)."
            )
    else:
        estimated_rows = round(non_scan_max_rows) if any_non_scan_rows else None
        estimated_bytes = round(non_scan_max_bytes) if any_non_scan_bytes else None
        estimated_cost = total_cpu_cost if any_cpu else None

    if estimated_rows is None and estimated_bytes is None and estimated_cost is None:
        return PreflightEstimate(
            supported=False,
            engine=engine,
            diagnostic=(
                f"{engine.title()} EXPLAIN returned no numeric cost, byte, or row estimates "
                "(table statistics may be unavailable)."
            ),
        )

    return PreflightEstimate(
        supported=True,
        engine=engine,
        estimated_bytes=estimated_bytes,
        estimated_rows=estimated_rows,
        estimated_cost=estimated_cost,
        summary=_format_estimate_summary(
            f"{engine.title()} EXPLAIN",
            estimated_bytes=estimated_bytes,
            estimated_rows=estimated_rows,
            estimated_cost=estimated_cost,
            cost_label="cpu cost",
        ),
        diagnostic=" ".join(diagnostics),
    )


def parse_trino_explain_text(plan_text: str, *, engine: str = "trino") -> PreflightEstimate:
    """Parse Trino/Presto text ``EXPLAIN`` ``Estimates: {...}`` lines into a ``PreflightEstimate``."""
    scan_node_count = 0
    scan_rows_sum = 0.0
    scan_bytes_sum = 0
    scan_rows_known = 0
    scan_bytes_known = 0
    scan_cpu_known = 0
    scan_rows_unknown = 0
    scan_bytes_unknown = 0
    non_scan_max_rows = 0.0
    non_scan_max_bytes = 0
    any_non_scan_rows = False
    any_non_scan_bytes = False
    total_cpu_cost = 0.0
    any_cpu = False

    current_op_is_scan = False
    current_op_saw_estimates = False

    def _flush_current_op() -> None:
        nonlocal scan_rows_unknown, scan_bytes_unknown
        if current_op_is_scan and not current_op_saw_estimates:
            scan_rows_unknown += 1
            scan_bytes_unknown += 1

    def _accumulate_cpu(blocks: list[str]) -> None:
        nonlocal total_cpu_cost, any_cpu
        for block in blocks:
            cpu_match = _TRINO_CPU_RE.search(block)
            if cpu_match:
                cpu_val = _parse_metric_number(cpu_match.group(1))
                if cpu_val is not None:
                    any_cpu = True
                    total_cpu_cost += cpu_val

    for line in plan_text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue

        est_match = _TRINO_ESTIMATES_RE.search(stripped)
        if est_match:
            blocks = _TRINO_BRACE_BLOCK_RE.findall(est_match.group(1))
            if not blocks:
                continue
            current_op_saw_estimates = True
            # First {...} block is the scan component for combined scan operators
            # (ScanFilterProject prints Scan / Filter / Project in order).
            first_block = blocks[0]
            rows_match = _TRINO_ROWS_RE.search(first_block)
            rows_val = _parse_metric_number(rows_match.group(1)) if rows_match else None
            bytes_val = (
                _parse_trino_data_size(rows_match.group(2))
                if rows_match and rows_match.group(2)
                else None
            )

            if current_op_is_scan:
                if rows_val is not None:
                    scan_rows_known += 1
                    scan_rows_sum += rows_val
                else:
                    scan_rows_unknown += 1
                if bytes_val is not None:
                    scan_bytes_known += 1
                    scan_bytes_sum += bytes_val
                else:
                    scan_bytes_unknown += 1
                first_cpu_match = _TRINO_CPU_RE.search(first_block)
                if (
                    first_cpu_match
                    and _parse_metric_number(first_cpu_match.group(1)) is not None
                ):
                    scan_cpu_known += 1
            else:
                if rows_val is not None:
                    any_non_scan_rows = True
                    non_scan_max_rows = max(non_scan_max_rows, rows_val)
                if bytes_val is not None:
                    any_non_scan_bytes = True
                    non_scan_max_bytes = max(non_scan_max_bytes, bytes_val)

            _accumulate_cpu(blocks)
            continue

        # Multi-line continuation of combined operator Estimates: `/{rows: ..., cpu: ...}`
        if stripped.startswith(("/{", "/ {")):
            blocks = _TRINO_BRACE_BLOCK_RE.findall(stripped)
            if blocks:
                _accumulate_cpu(blocks)
            continue

        op_match = _TRINO_OP_LINE_RE.match(line)
        if op_match:
            _flush_current_op()
            op_name = op_match.group(1) or op_match.group(2) or ""
            current_op_is_scan = _is_trino_scan_operator(op_name)
            current_op_saw_estimates = False
            if current_op_is_scan:
                scan_node_count += 1

    _flush_current_op()

    diagnostics: list[str] = []
    if scan_node_count > 0:
        estimated_rows = round(scan_rows_sum) if scan_rows_known > 0 else None
        estimated_bytes = scan_bytes_sum if scan_bytes_known > 0 else None
        estimated_cost = total_cpu_cost if (any_cpu and scan_cpu_known > 0) else None
        if scan_bytes_unknown > 0 or scan_rows_unknown > 0:
            missing_parts = []
            if scan_bytes_unknown > 0:
                missing_parts.append(f"bytes ({scan_bytes_unknown}/{scan_node_count} scan(s))")
            if scan_rows_unknown > 0:
                missing_parts.append(f"rows ({scan_rows_unknown}/{scan_node_count} scan(s))")
            diagnostics.append(
                f"{engine.title()} EXPLAIN lacked scan statistics for "
                + " and ".join(missing_parts)
                + " (table statistics may be unavailable)."
            )
    else:
        estimated_rows = round(non_scan_max_rows) if any_non_scan_rows else None
        estimated_bytes = non_scan_max_bytes if any_non_scan_bytes else None
        estimated_cost = total_cpu_cost if any_cpu else None

    if estimated_rows is None and estimated_bytes is None and estimated_cost is None:
        return PreflightEstimate(
            supported=False,
            engine=engine,
            diagnostic=(
                f"{engine.title()} EXPLAIN returned no numeric cost, byte, or row estimates "
                "(table statistics may be unavailable)."
            ),
        )

    return PreflightEstimate(
        supported=True,
        engine=engine,
        estimated_bytes=estimated_bytes,
        estimated_rows=estimated_rows,
        estimated_cost=estimated_cost,
        summary=_format_estimate_summary(
            f"{engine.title()} EXPLAIN",
            estimated_bytes=estimated_bytes,
            estimated_rows=estimated_rows,
            estimated_cost=estimated_cost,
            cost_label="cpu cost",
        ),
        diagnostic=" ".join(diagnostics),
    )


class DirectBackend(ExecutionBackend):
    """Direct SQL execution backend supporting SQLite, native DuckDB, and SQLAlchemy 2.0.

    - ``sqlite://`` works out of the box with zero optional dependencies.
    - ``duckdb://`` uses the native ``duckdb`` Python package directly.
    - All other DSNs (``postgresql://``, ``trino://``, ``snowflake://``,
      ``bigquery://``, ``mysql://``, etc.) use SQLAlchemy 2.0 with ``pool_pre_ping=True``.
    """

    def __init__(
        self,
        dsn: str = "",
        *,
        catalog: str = "",
        connect_args: dict[str, Any] | None = None,
        cache_ttl_seconds: float = 300.0,
        engine: Engine | None = None,
        read_only: bool = True,
        query_timeout_seconds: float | None = 30.0,
    ):
        if not dsn and engine is None:
            raise BackendError(
                "No database DSN configured. Provide a DSN (e.g. sqlite:///app.db, "
                "duckdb:///analytics.duckdb, postgresql://...) or configure an MCP proxy backend."
            )
        if query_timeout_seconds is not None:
            query_timeout_seconds = float(query_timeout_seconds)
            if not math.isfinite(query_timeout_seconds) or query_timeout_seconds < 0:
                raise ValueError(
                    f"query_timeout_seconds must be a finite non-negative number, got {query_timeout_seconds}"
                )
            if query_timeout_seconds == 0:
                query_timeout_seconds = None
        self.dsn = dsn
        self.catalog = catalog or _infer_catalog_from_dsn(dsn)
        self.connect_args = dict(connect_args or {})
        self.cache_ttl_seconds = cache_ttl_seconds
        self.read_only = bool(read_only)
        self.query_timeout_seconds = query_timeout_seconds

        self._lock = threading.Lock()
        self._sqlite_shared_lock = threading.Lock()
        self._engine: Engine | None = engine
        self._owns_engine: bool = engine is None
        self._duckdb_conn: Any = None
        self._is_duckdb: bool = (
            engine is None
            and bool(dsn)
            and dsn.split("://", 1)[0].split("+", 1)[0].lower() == "duckdb"
        )

        # In-memory TTL metadata caches
        self._tables_cache: tuple[float, list[TableInfo]] | None = None
        self._schema_cache: dict[str, tuple[float, TableInfo | None]] = {}

        # Enforce read-only protection on injected real SQLAlchemy Engine instances too.
        # Always trust the injected engine's actual dialect & URL rather than a potentially
        # conflicting `dsn` argument (and reject explicit scheme conflicts).
        if engine is not None and isinstance(engine, Engine):
            engine_scheme = engine.url.get_backend_name().lower()
            if self.dsn and "://" in self.dsn:
                dsn_scheme = self.dsn.split("://", 1)[0].split("+", 1)[0].lower()
                norm_engine = "postgresql" if engine_scheme == "postgres" else engine_scheme
                norm_dsn = "postgresql" if dsn_scheme == "postgres" else dsn_scheme
                if norm_dsn != norm_engine:
                    raise ValueError(
                        f"Conflicting DSN scheme '{dsn_scheme}' and injected engine backend "
                        f"'{engine_scheme}'."
                    )
            if self.read_only:
                engine_url_str = engine.url.render_as_string(hide_password=False)
                # For a pre-built injected Engine, self.connect_args were NOT passed to
                # create_engine(); inspect only the engine's own URL to classify memory vs file.
                is_memory_sqlite = engine_scheme == "sqlite" and _is_in_memory_sqlite_dsn(
                    engine_url_str, None
                )
                self._attach_readonly_listeners(
                    engine, engine_scheme, is_memory_sqlite=is_memory_sqlite
                )

    def invalidate_cache(self) -> None:
        """Clear cached table lists and table schemas."""
        with self._lock:
            self._tables_cache = None
            self._schema_cache.clear()

    def _get_duckdb_conn(self) -> Any:
        with self._lock:
            if self._duckdb_conn is not None:
                return self._duckdb_conn
            try:
                import duckdb
            except ImportError as exc:
                raise BackendError(
                    "DuckDB driver is not installed. Install it with: "
                    "pip install duckdb (or uv sync --extra duckdb)"
                ) from exc

            db_path, read_only = _parse_duckdb_dsn(
                self.dsn, default_read_only=self.read_only
            )
            try:
                self._duckdb_conn = duckdb.connect(db_path, read_only=read_only)
            except Exception as exc:
                raise BackendError(f"Cannot connect to DuckDB ({db_path}): {exc}") from exc
            return self._duckdb_conn

    def _get_engine(self) -> Engine:
        with self._lock:
            if self._engine is not None:
                return self._engine

            scheme = self.dsn.split("://", 1)[0].split("+", 1)[0].lower()
            kwargs: dict[str, Any] = {}
            c_args = dict(self.connect_args)

            is_memory_sqlite = scheme == "sqlite" and _is_in_memory_sqlite_dsn(
                self.dsn, c_args
            )
            if scheme == "sqlite":
                c_args.setdefault("check_same_thread", False)
                if is_memory_sqlite:
                    kwargs["poolclass"] = StaticPool
                else:
                    kwargs["pool_pre_ping"] = True
            else:
                kwargs["pool_pre_ping"] = True

            if scheme in ("trino", "presto") and self.query_timeout_seconds is not None:
                sess_props = dict(c_args.get("session_properties") or {})
                sess_props.setdefault(
                    "query_max_execution_time",
                    f"{max(1, math.ceil(self.query_timeout_seconds))}s",
                )
                c_args["session_properties"] = sess_props

            if c_args:
                kwargs["connect_args"] = c_args

            try:
                engine = create_engine(self.dsn, **kwargs)
            except ModuleNotFoundError as exc:
                raise BackendError(
                    f"Database driver missing for DSN scheme '{scheme}': {exc}. "
                    f"Install the appropriate driver package or optional extra."
                ) from exc
            except Exception as exc:
                raise BackendError(f"Cannot initialize database engine: {exc}") from exc

            if self.read_only:
                self._attach_readonly_listeners(engine, scheme, is_memory_sqlite=is_memory_sqlite)

            self._engine = engine
            return self._engine

    def _attach_readonly_listeners(
        self, engine: Engine, scheme: str, *, is_memory_sqlite: bool
    ) -> None:
        """Install DBAPI connect/checkout read-only listeners where supported (idempotently)."""
        with _READONLY_ENGINES_LOCK:
            if engine in _READONLY_PROTECTED_ENGINES:
                return

            if scheme == "sqlite" and not is_memory_sqlite:

                @event.listens_for(engine, "connect")
                def _on_sqlite_connect(dbapi_conn: Any, _conn_record: Any) -> None:
                    _apply_sqlite_readonly(dbapi_conn)

                @event.listens_for(engine, "checkout")
                def _on_sqlite_checkout(
                    dbapi_conn: Any, _conn_record: Any, _conn_proxy: Any
                ) -> None:
                    _apply_sqlite_readonly(dbapi_conn)

                _READONLY_PROTECTED_ENGINES.add(engine)

            elif scheme in ("postgres", "postgresql"):

                @event.listens_for(engine, "connect")
                def _on_pg_connect(dbapi_conn: Any, _conn_record: Any) -> None:
                    _apply_postgres_readonly(dbapi_conn)

                @event.listens_for(engine, "checkout")
                def _on_pg_checkout(
                    dbapi_conn: Any, _conn_record: Any, _conn_proxy: Any
                ) -> None:
                    _apply_postgres_readonly(dbapi_conn)

                _READONLY_PROTECTED_ENGINES.add(engine)

    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        return await anyio.to_thread.run_sync(self._execute_sync, sql, max_rows)

    def _execute_sync(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")

        start = time.monotonic()
        if self._is_duckdb:
            return self._execute_duckdb(sql, max_rows, start)
        return self._execute_sqlalchemy(sql, max_rows, start)

    def _effective_scheme(self) -> str:
        if self._is_duckdb:
            return "duckdb"
        if self._engine is not None and isinstance(self._engine, Engine):
            return self._engine.url.get_backend_name().lower()
        if self.dsn and "://" in self.dsn:
            return self.dsn.split("://", 1)[0].split("+", 1)[0].lower()
        if self._engine is not None and getattr(self._engine, "dialect", None) is not None:
            return str(getattr(self._engine.dialect, "name", "")).lower()
        return ""

    @property
    def supports_preflight(self) -> bool:
        return self._effective_scheme() in (
            "postgres",
            "postgresql",
            "trino",
            "presto",
            "bigquery",
        )

    async def estimate_query_cost(self, sql: str) -> PreflightEstimate:
        return await anyio.to_thread.run_sync(self._estimate_query_cost_sync, sql)

    def _estimate_query_cost_sync(self, sql: str) -> PreflightEstimate:
        scheme = self._effective_scheme()
        engine_label = (
            "postgres" if scheme in ("postgres", "postgresql") else (scheme or "unknown")
        )
        dialect_map = {
            "postgres": "postgres",
            "postgresql": "postgres",
            "trino": "trino",
            "presto": "presto",
            "bigquery": "bigquery",
            "sqlite": "sqlite",
            "duckdb": "duckdb",
        }
        validation = validate(sql, dialect=dialect_map.get(scheme))
        if not validation.is_valid:
            return PreflightEstimate(
                supported=False,
                engine=engine_label,
                diagnostic=(
                    "Pre-flight estimation refused unvalidated SQL: "
                    + "; ".join(validation.errors)
                ),
            )
        if validation.statement_type not in _PREFLIGHT_ELIGIBLE_STATEMENT_TYPES:
            return PreflightEstimate(
                supported=False,
                engine=engine_label,
                diagnostic=(
                    "Pre-flight estimation only supports SELECT and set-operation queries "
                    f"(got {validation.statement_type or 'UNKNOWN'})."
                ),
            )
        if scheme == "sqlite":
            return PreflightEstimate(
                supported=False,
                engine="sqlite",
                diagnostic=(
                    "SQLite EXPLAIN does not expose scanned bytes or row-count cost estimates."
                ),
            )
        if scheme == "duckdb":
            return PreflightEstimate(
                supported=False,
                engine="duckdb",
                diagnostic=(
                    "DuckDB EXPLAIN does not expose pre-flight scanned bytes or planner cost "
                    "estimates without executing the query."
                ),
            )
        if scheme in ("postgres", "postgresql"):
            return self._estimate_postgres(sql)
        if scheme in ("trino", "presto"):
            return self._estimate_trino(sql, engine=scheme)
        if scheme == "bigquery":
            return self._estimate_bigquery(sql)
        return PreflightEstimate(
            supported=False,
            engine=scheme or "unknown",
            diagnostic=(
                f"Pre-flight cost estimation is not supported for '{scheme or 'unknown'}' backends."
            ),
        )

    def _estimate_postgres(self, sql: str) -> PreflightEstimate:
        clean_sql = _strip_trailing_semicolons(sql)
        if not clean_sql:
            return PreflightEstimate(
                supported=False,
                engine="postgres",
                diagnostic="Cannot estimate empty SQL query.",
            )
        try:
            engine = self._get_engine()
            with engine.connect() as conn:
                if self.query_timeout_seconds is not None:
                    timeout_ms = max(1, round(self.query_timeout_seconds * 1000))
                    conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))
                result = conn.execute(text(f"EXPLAIN (FORMAT JSON) {clean_sql}"))
                rows = result.fetchall()
        except BackendAuthError:
            raise
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            return PreflightEstimate(
                supported=False,
                engine="postgres",
                diagnostic=f"PostgreSQL pre-flight EXPLAIN failed and was skipped: {exc}",
            )

        if not rows:
            return PreflightEstimate(
                supported=False,
                engine="postgres",
                diagnostic="PostgreSQL EXPLAIN (FORMAT JSON) returned no rows.",
            )

        first_cell = rows[0][0]
        if len(rows) == 1 and isinstance(first_cell, (list, dict)):
            return parse_postgres_explain_json(first_cell)
        raw_text = "\n".join(str(r[0]) for r in rows if r and r[0] is not None)
        return parse_postgres_explain_json(raw_text)

    def _run_trino_explain_query(
        self,
        sa_engine: Any,
        explain_sql: str,
        *,
        deadline: float | None,
    ) -> list[Any]:
        timeout = self.query_timeout_seconds
        remaining: float | None = None
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise BackendTimeoutError(
                    f"Pre-flight EXPLAIN timed out after {timeout:g}s on Trino."
                    if timeout is not None
                    else "Pre-flight EXPLAIN timed out on Trino."
                )

        if remaining is None:
            with sa_engine.connect() as conn:
                res = conn.execute(text(explain_sql))
                return list(res.fetchall())

        assert deadline is not None
        timed_out = threading.Event()
        done = threading.Event()
        holder: dict[str, Any] = {}
        active: dict[str, Any] = {}

        def _deadline_expired() -> bool:
            if timed_out.is_set() or time.monotonic() >= deadline:
                timed_out.set()
                return True
            return False

        def _worker() -> None:
            cur: Any = None
            try:
                if _deadline_expired():
                    return
                with sa_engine.connect() as conn:
                    active["conn"] = conn
                    if _deadline_expired():
                        return
                    raw_conn = (
                        getattr(getattr(conn, "connection", None), "dbapi_connection", None)
                        if isinstance(conn, Connection)
                        else None
                    )
                    if raw_conn is not None and callable(getattr(raw_conn, "cursor", None)):
                        candidate = raw_conn.cursor()
                        if callable(getattr(candidate, "cancel", None)):
                            cur = candidate
                            active["cur"] = cur
                        else:
                            try:
                                candidate.close()
                            except Exception:
                                pass

                    if _deadline_expired():
                        return

                    if cur is not None:
                        cur.execute(explain_sql)
                        holder["rows"] = list(cur.fetchall())
                    else:
                        res = conn.execute(text(explain_sql))
                        holder["rows"] = list(res.fetchall())
            except BaseException as exc:
                holder["exc"] = exc
            finally:
                done.set()
                if cur is not None:
                    try:
                        cur.close()
                    except Exception:
                        pass

        worker = threading.Thread(target=_worker, daemon=True)
        worker.start()
        wait_remaining = max(0.0, deadline - time.monotonic())
        if not done.wait(wait_remaining):
            timed_out.set()

            def _cancel_async() -> None:
                cur_ref = active.get("cur")
                if cur_ref is not None:
                    try:
                        cur_ref.cancel()
                    except Exception:
                        pass
                    try:
                        cur_ref.close()
                    except Exception:
                        pass
                conn_ref = active.get("conn")
                invalidate = getattr(conn_ref, "invalidate", None)
                if callable(invalidate):
                    try:
                        invalidate()
                    except Exception:
                        pass

            threading.Thread(target=_cancel_async, daemon=True).start()
            raise BackendTimeoutError(
                f"Pre-flight EXPLAIN timed out after {timeout:g}s on Trino."
                if timeout is not None
                else "Pre-flight EXPLAIN timed out on Trino."
            )

        if "exc" in holder:
            exc = holder["exc"]
            if isinstance(exc, BackendAuthError):
                raise exc
            if isinstance(exc, Exception) and _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            if isinstance(exc, BackendTimeoutError):
                raise exc
            if isinstance(exc, Exception) and (timed_out.is_set() or _is_timeout_failure(exc)):
                raise BackendTimeoutError(
                    f"Pre-flight EXPLAIN timed out after {timeout:g}s on Trino."
                    if timeout is not None
                    else f"Pre-flight EXPLAIN timed out on Trino: {exc}"
                ) from exc
            raise exc
        if timed_out.is_set() and "rows" not in holder:
            raise BackendTimeoutError(
                f"Pre-flight EXPLAIN timed out after {timeout:g}s on Trino."
                if timeout is not None
                else "Pre-flight EXPLAIN timed out on Trino."
            )
        return holder.get("rows", [])

    def _estimate_trino(self, sql: str, *, engine: str = "trino") -> PreflightEstimate:
        clean_sql = _strip_trailing_semicolons(sql)
        if not clean_sql:
            return PreflightEstimate(
                supported=False,
                engine=engine,
                diagnostic="Cannot estimate empty SQL query.",
            )
        try:
            sa_engine = self._get_engine()
        except BackendAuthError:
            raise
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            return PreflightEstimate(
                supported=False,
                engine=engine,
                diagnostic=f"{engine.title()} pre-flight EXPLAIN failed and was skipped: {exc}",
            )

        deadline = (
            time.monotonic() + self.query_timeout_seconds
            if self.query_timeout_seconds is not None
            else None
        )

        # 1. Prefer EXPLAIN (FORMAT JSON) for structured operator estimates.
        json_text: str | None = None
        json_error: Exception | None = None
        try:
            rows = self._run_trino_explain_query(
                sa_engine,
                f"EXPLAIN (FORMAT JSON) {clean_sql}",
                deadline=deadline,
            )
            if rows:
                first_cell = rows[0][0]
                if len(rows) == 1 and isinstance(first_cell, (dict, list)):
                    return parse_trino_explain_json(first_cell, engine=engine)
                json_text = "\n".join(str(r[0]) for r in rows if r and r[0] is not None)
        except BackendAuthError:
            raise
        except BackendTimeoutError as exc:
            return PreflightEstimate(
                supported=False,
                engine=engine,
                diagnostic=f"{engine.title()} pre-flight EXPLAIN timed out and was skipped: {exc}",
            )
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            if _is_timeout_failure(exc):
                return PreflightEstimate(
                    supported=False,
                    engine=engine,
                    diagnostic=f"{engine.title()} pre-flight EXPLAIN timed out and was skipped: {exc}",
                )
            json_error = exc

        if json_text is not None:
            stripped = json_text.strip()
            if stripped.startswith(("{", "[")):
                parsed = parse_trino_explain_json(stripped, engine=engine)
                if parsed.supported:
                    return parsed
                try:
                    json.loads(stripped)
                    return parsed
                except json.JSONDecodeError:
                    pass
            elif "Estimates:" in stripped or "estimates:" in stripped.lower():
                return parse_trino_explain_text(stripped, engine=engine)

        # 2. Fall back to plain EXPLAIN text parsing (for Presto / clusters without FORMAT JSON).
        try:
            rows = self._run_trino_explain_query(
                sa_engine,
                f"EXPLAIN {clean_sql}",
                deadline=deadline,
            )
            if rows:
                plan_text = "\n".join(str(r[0]) for r in rows if r and r[0] is not None)
                return parse_trino_explain_text(plan_text, engine=engine)
        except BackendAuthError:
            raise
        except BackendTimeoutError as exc:
            return PreflightEstimate(
                supported=False,
                engine=engine,
                diagnostic=f"{engine.title()} pre-flight EXPLAIN timed out and was skipped: {exc}",
            )
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            if _is_timeout_failure(exc):
                return PreflightEstimate(
                    supported=False,
                    engine=engine,
                    diagnostic=f"{engine.title()} pre-flight EXPLAIN timed out and was skipped: {exc}",
                )
            err = exc if json_error is None else json_error
            return PreflightEstimate(
                supported=False,
                engine=engine,
                diagnostic=f"{engine.title()} pre-flight EXPLAIN failed and was skipped: {err}",
            )

        return PreflightEstimate(
            supported=False,
            engine=engine,
            diagnostic=f"{engine.title()} EXPLAIN returned no output.",
        )

    def _estimate_bigquery(self, sql: str) -> PreflightEstimate:
        clean_sql = _strip_trailing_semicolons(sql)
        if not clean_sql:
            return PreflightEstimate(
                supported=False,
                engine="bigquery",
                diagnostic="Cannot estimate empty SQL query.",
            )

        try:
            from google.cloud import bigquery as bq_module  # type: ignore[import-not-found]
        except ImportError:
            return PreflightEstimate(
                supported=False,
                engine="bigquery",
                diagnostic=(
                    "BigQuery dry-run estimation unavailable "
                    "(google-cloud-bigquery package is not installed)."
                ),
            )

        try:
            job_config = bq_module.QueryJobConfig(dry_run=True, use_query_cache=False)
        except Exception as exc:
            return PreflightEstimate(
                supported=False,
                engine="bigquery",
                diagnostic=f"BigQuery dry-run QueryJobConfig initialization failed: {exc}",
            )

        try:
            engine = self._get_engine()
            with engine.connect() as conn:
                raw_conn = getattr(
                    getattr(conn, "connection", None), "dbapi_connection", None
                )
                if raw_conn is None:
                    raw_conn = getattr(conn, "connection", None)
                client = (
                    getattr(raw_conn, "_client", None)
                    or getattr(raw_conn, "client", None)
                )
                if client is None or not callable(getattr(client, "query", None)):
                    return PreflightEstimate(
                        supported=False,
                        engine="bigquery",
                        diagnostic=(
                            "BigQuery dry-run estimation unavailable "
                            "(configured connection does not expose a verified BigQuery client)."
                        ),
                    )
                job = client.query(clean_sql, job_config=job_config)
        except BackendAuthError:
            raise
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            return PreflightEstimate(
                supported=False,
                engine="bigquery",
                diagnostic=f"BigQuery dry-run estimation failed: {exc}",
            )

        if job is None:
            return PreflightEstimate(
                supported=False,
                engine="bigquery",
                diagnostic="BigQuery dry-run did not return a query job.",
            )

        raw_bytes = getattr(job, "total_bytes_processed", None)
        if raw_bytes is None:
            raw_bytes = getattr(job, "estimated_bytes_processed", None)
        parsed_bytes = _parse_finite_nonneg_float(raw_bytes)
        if parsed_bytes is None:
            return PreflightEstimate(
                supported=False,
                engine="bigquery",
                diagnostic="BigQuery dry-run job did not report total_bytes_processed.",
            )

        est_bytes = round(parsed_bytes)
        return PreflightEstimate(
            supported=True,
            engine="bigquery",
            estimated_bytes=est_bytes,
            summary=_format_estimate_summary(
                "BigQuery dry-run",
                estimated_bytes=est_bytes,
            ),
        )

    def _execute_duckdb(
        self, sql: str, max_rows: int, start: float
    ) -> BackendExecutionResult:
        conn = self._get_duckdb_conn()
        cur = conn.cursor()
        timeout = self.query_timeout_seconds
        timed_out = threading.Event()
        timer: threading.Timer | None = None
        if timeout is not None and hasattr(cur, "interrupt"):

            def _cancel_duckdb() -> None:
                timed_out.set()
                try:
                    cur.interrupt()
                except Exception:
                    pass

            timer = threading.Timer(timeout, _cancel_duckdb)
            timer.daemon = True
            timer.start()

        try:
            cur.execute(sql)
            if cur.description:
                columns = [desc[0] for desc in cur.description]
                fetched = cur.fetchmany(max_rows + 1)
                truncated = len(fetched) > max_rows
                rows = [list(r) for r in fetched[:max_rows]]
            else:
                columns = []
                rows = []
                truncated = False
        except Exception as exc:
            if timed_out.is_set() or _is_timeout_failure(exc):
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled by DuckDB."
                    if timeout is not None
                    else f"DuckDB query timed out: {exc}"
                ) from exc
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            raise BackendError(f"DuckDB query failed: {exc}") from exc
        finally:
            if timer is not None:
                timer.cancel()
            try:
                cur.close()
            except Exception:
                pass

        elapsed_ms = int((time.monotonic() - start) * 1000)
        return BackendExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_time_ms=elapsed_ms,
        )

    def _execute_trino_dbapi_with_timeout(
        self,
        raw_conn: Any,
        sql: str,
        max_rows: int,
        timeout: float,
    ) -> tuple[list[str], list[list[Any]], bool]:
        cur = raw_conn.cursor()
        timed_out = threading.Event()

        def _cancel_trino() -> None:
            timed_out.set()
            try:
                cur.cancel()
            except Exception:
                pass

        timer = threading.Timer(timeout, _cancel_trino)
        timer.daemon = True
        timer.start()
        try:
            cur.execute(sql)
            if cur.description:
                columns = [desc[0] for desc in cur.description]
                fetched = cur.fetchmany(max_rows + 1)
                truncated = len(fetched) > max_rows
                rows = [list(r) for r in fetched[:max_rows]]
            else:
                columns = []
                rows = []
                truncated = False
            if timed_out.is_set():
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled on Trino."
                )
            return columns, rows, truncated
        except BackendTimeoutError:
            raise
        except Exception as exc:
            if timed_out.is_set() or _is_timeout_failure(exc):
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled on Trino."
                ) from exc
            raise
        finally:
            timer.cancel()
            try:
                cur.close()
            except Exception:
                pass

    def _execute_bigquery_with_timeout(
        self,
        client: Any,
        sql: str,
        max_rows: int,
        timeout: float,
    ) -> tuple[list[str], list[list[Any]], bool]:
        timed_out = threading.Event()
        job_ref: dict[str, Any] = {}

        def _cancel() -> None:
            job = job_ref.get("job")
            if job is not None:
                try:
                    if job.done():
                        return
                    job.cancel()
                except Exception:
                    pass
            timed_out.set()

        timer = threading.Timer(timeout, _cancel)
        timer.daemon = True
        timer.start()
        try:
            job = client.query(sql)
            job_ref["job"] = job
            if timed_out.is_set():
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled on BigQuery."
                )
            rows_iter = job.result()
            columns: list[str] = []
            schema = getattr(rows_iter, "schema", None)
            if schema:
                columns = [
                    str(getattr(f, "name", "") or getattr(f, "field_name", ""))
                    for f in schema
                ]
            rows: list[list[Any]] = []
            truncated = False
            for row in rows_iter:
                if len(rows) >= max_rows:
                    truncated = True
                    break
                if not columns:
                    fields = getattr(row, "_fields", None)
                    if fields:
                        columns = list(fields)
                rows.append(list(row.values()))
            if timed_out.is_set():
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled on BigQuery."
                )
            return columns, rows, truncated
        except BackendTimeoutError:
            raise
        except Exception as exc:
            if timed_out.is_set() or _is_timeout_failure(exc):
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled on BigQuery."
                ) from exc
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            raise BackendError(f"BigQuery query failed: {exc}") from exc
        finally:
            timer.cancel()

    def _execute_sqlalchemy(
        self, sql: str, max_rows: int, start: float
    ) -> BackendExecutionResult:
        engine = self._get_engine()
        scheme = self._effective_scheme()
        timeout = self.query_timeout_seconds
        sqlite_timed_out = False
        raw_sqlite_conn: Any = None
        # StaticPool shares a single underlying DBAPI connection across threads (e.g.
        # sqlite:///:memory:). Serialize executions across ALL backends sharing the same
        # pool/engine so concurrent progress handlers cannot overwrite or clear each other.
        is_injected_engine = not self._owns_engine and isinstance(engine, Engine)
        engine_url_str = (
            engine.url.render_as_string(hide_password=False)
            if isinstance(engine, Engine)
            else self.dsn
        )
        use_shared_lock = scheme == "sqlite" and (
            isinstance(getattr(engine, "pool", None), StaticPool)
            or _is_in_memory_sqlite_dsn(
                engine_url_str, None if is_injected_engine else self.connect_args
            )
        )
        exec_guard = _get_sqlite_shared_lock(engine) if use_shared_lock else nullcontext()

        try:
            with exec_guard, engine.connect() as conn:
                if timeout is not None and scheme == "sqlite":
                    raw_conn = getattr(
                        getattr(conn, "connection", None), "dbapi_connection", None
                    )
                    if raw_conn is not None and hasattr(raw_conn, "set_progress_handler"):
                        raw_sqlite_conn = raw_conn
                        deadline = time.monotonic() + timeout

                        def _sqlite_progress() -> int:
                            nonlocal sqlite_timed_out
                            if time.monotonic() >= deadline:
                                sqlite_timed_out = True
                                return 1
                            return 0

                        raw_sqlite_conn.set_progress_handler(_sqlite_progress, 1000)

                elif timeout is not None and scheme in ("postgres", "postgresql"):
                    timeout_ms = max(1, round(timeout * 1000))
                    conn.execute(text(f"SET LOCAL statement_timeout = {timeout_ms}"))

                elif (
                    timeout is not None
                    and scheme in ("trino", "presto")
                    and isinstance(conn, Connection)
                ):
                    raw_conn = getattr(
                        getattr(conn, "connection", None), "dbapi_connection", None
                    )
                    if raw_conn is not None and callable(getattr(raw_conn, "cursor", None)):
                        probe_cur = raw_conn.cursor()
                        has_cancel = callable(getattr(probe_cur, "cancel", None))
                        try:
                            probe_cur.close()
                        except Exception:
                            pass
                        if has_cancel:
                            columns, rows, truncated = self._execute_trino_dbapi_with_timeout(
                                raw_conn, sql, max_rows, timeout
                            )
                            elapsed_ms = int((time.monotonic() - start) * 1000)
                            return BackendExecutionResult(
                                columns=columns,
                                rows=rows,
                                row_count=len(rows),
                                truncated=truncated,
                                execution_time_ms=elapsed_ms,
                            )

                elif timeout is not None and scheme == "bigquery":
                    # BigQuery has no server-side statement timeout; enforce the
                    # configured client-side timeout by cancelling the query job.
                    raw_conn = getattr(
                        getattr(conn, "connection", None), "dbapi_connection", None
                    )
                    client = None
                    if raw_conn is not None:
                        client = getattr(raw_conn, "_client", None) or getattr(
                            raw_conn, "client", None
                        )
                    if client is not None and callable(getattr(client, "query", None)):
                        columns, rows, truncated = self._execute_bigquery_with_timeout(
                            client, sql, max_rows, timeout
                        )
                        elapsed_ms = int((time.monotonic() - start) * 1000)
                        return BackendExecutionResult(
                            columns=columns,
                            rows=rows,
                            row_count=len(rows),
                            truncated=truncated,
                            execution_time_ms=elapsed_ms,
                        )
                    logger.debug(
                        "BigQuery connection does not expose a client; "
                        "running without timeout enforcement."
                    )

                try:
                    result = conn.execute(text(sql))
                    if result.returns_rows:
                        columns = list(result.keys())
                        fetched = result.fetchmany(max_rows + 1)
                        truncated = len(fetched) > max_rows
                        rows = [list(r) for r in fetched[:max_rows]]
                    else:
                        columns = []
                        rows = []
                        truncated = False
                finally:
                    if raw_sqlite_conn is not None:
                        try:
                            raw_sqlite_conn.set_progress_handler(None, 0)
                        except Exception:
                            pass
        except BackendTimeoutError:
            raise
        except Exception as exc:
            if sqlite_timed_out or (timeout is not None and _is_timeout_failure(exc)):
                engine_label = {
                    "sqlite": "SQLite",
                    "postgres": "PostgreSQL",
                    "postgresql": "PostgreSQL",
                    "trino": "Trino",
                    "presto": "Presto",
                }.get(scheme, "the database")
                raise BackendTimeoutError(
                    f"Query timed out after {timeout:g}s and was cancelled by {engine_label}."
                    if timeout is not None
                    else f"Query timed out: {exc}"
                ) from exc
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            raise BackendError(f"Query execution failed: {exc}") from exc

        elapsed_ms = int((time.monotonic() - start) * 1000)
        return BackendExecutionResult(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
            execution_time_ms=elapsed_ms,
        )

    async def list_tables(self) -> list[TableInfo]:
        return await anyio.to_thread.run_sync(self._list_tables_sync)

    def _list_tables_sync(self) -> list[TableInfo]:
        now = time.monotonic()
        with self._lock:
            if self._tables_cache is not None:
                cached_at, cached_tables = self._tables_cache
                if now - cached_at < self.cache_ttl_seconds:
                    return list(cached_tables)

        tables = (
            self._list_tables_duckdb()
            if self._is_duckdb
            else self._list_tables_sqlalchemy()
        )

        with self._lock:
            self._tables_cache = (time.monotonic(), list(tables))
        return tables

    def _list_tables_duckdb(self) -> list[TableInfo]:
        conn = self._get_duckdb_conn()
        cur = conn.cursor()
        try:
            cur.execute(
                """
                SELECT table_catalog, table_schema, table_name
                FROM information_schema.tables
                WHERE lower(table_schema) NOT IN ('information_schema', 'pg_catalog')
                ORDER BY table_catalog, table_schema, table_name
                """
            )
            rows = cur.fetchall()
            return [
                TableInfo(catalog=r[0] or "", schema=r[1] or "", name=r[2])
                for r in rows
            ]
        except Exception as exc:
            raise BackendError(f"Failed to list DuckDB tables: {exc}") from exc
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def _list_tables_sqlalchemy(self) -> list[TableInfo]:
        engine = self._get_engine()
        try:
            insp = inspect(engine)
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            raise BackendError(f"Failed to inspect database metadata: {exc}") from exc

        tables: list[TableInfo] = []
        seen: set[tuple[str, str]] = set()
        scheme = self._effective_scheme()

        try:
            schemas = list(insp.get_schema_names())
        except Exception:
            schemas = [""]

        if not schemas:
            schemas = [""]

        def _collect_schema_names(schema: str) -> list[str]:
            schema_arg = schema or None
            names: list[str] = []
            try:
                names.extend(insp.get_table_names(schema=schema_arg))
            except Exception as exc:
                logger.debug("Skipping table listing for schema '{}': {}", schema, exc)
            try:
                names.extend(insp.get_view_names(schema=schema_arg))
            except Exception as exc:
                logger.debug("Skipping view listing for schema '{}': {}", schema, exc)
            return names

        # Enumerate non-system schemas in parallel: on large projects (e.g.
        # BigQuery with 100+ datasets) the serial per-dataset metadata calls
        # can take minutes and exceed MCP client timeouts.
        active_schemas = [s for s in schemas if not (s and _is_system_schema(s))]
        max_workers = min(_LIST_TABLES_MAX_WORKERS, len(active_schemas)) or 1
        if max_workers > 1:
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                names_by_schema = list(pool.map(_collect_schema_names, active_schemas))
        else:
            names_by_schema = [_collect_schema_names(s) for s in active_schemas]

        for schema, names in zip(active_schemas, names_by_schema):
            for name in sorted(set(names)):
                # BigQuery's SQLAlchemy inspector returns table/view names already
                # prefixed with the dataset (e.g. "Pricing_dashboard.keystring").
                # Strip that prefix so the name stays a bare table name; otherwise
                # the dataset is duplicated in qualified names and knowledge
                # entries referencing project.dataset.table never match.
                if (
                    scheme == "bigquery"
                    and schema
                    and name.lower().startswith(f"{schema.lower()}.")
                ):
                    name = name[len(schema) + 1 :]
                key = (schema.lower(), name.lower())
                if key in seen:
                    continue
                seen.add(key)
                # For SQLite default "main" schema, omit schema if single-schema unless explicit
                display_schema = "" if (schema == "main" and len(schemas) == 1) else schema
                tables.append(
                    TableInfo(
                        catalog=self.catalog,
                        schema=display_schema,
                        name=name,
                    )
                )

        return tables

    async def discover_tables(
        self, keywords: list[str], limit: int = 20
    ) -> list[TableInfo]:
        return await anyio.to_thread.run_sync(self._discover_tables_sync, keywords, limit)

    def _discover_tables_sync(
        self, keywords: list[str], limit: int = 20
    ) -> list[TableInfo]:
        all_tables = self._list_tables_sync()
        if not keywords:
            return all_tables[:limit]

        kw_lower = [kw.strip().lower() for kw in keywords if kw.strip()]
        if not kw_lower:
            return all_tables[:limit]

        scored: list[tuple[int, str, TableInfo]] = []
        for tbl in all_tables:
            name_l = tbl.name.lower()
            schema_l = tbl.schema.lower()
            qual_l = tbl.qualified_name.lower()
            comment_l = tbl.comment.lower()
            score = 0
            for kw in kw_lower:
                if kw == name_l:
                    score += 10
                elif kw in name_l:
                    score += 5
                if kw in schema_l:
                    score += 3
                if kw in comment_l:
                    score += 2
                if kw in qual_l and score == 0:
                    score += 1
            if score > 0:
                scored.append((score, qual_l, tbl))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:limit]]

    async def get_table_schema(self, table_name: str) -> TableInfo | None:
        return await anyio.to_thread.run_sync(self._get_table_schema_sync, table_name)

    def _get_table_schema_sync(self, table_name: str) -> TableInfo | None:
        cache_key = normalize_table_name(table_name)
        if not cache_key:
            return None

        now = time.monotonic()
        with self._lock:
            cached = self._schema_cache.get(cache_key)
            if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
                return cached[1]

        info = (
            self._get_table_schema_duckdb(table_name)
            if self._is_duckdb
            else self._get_table_schema_sqlalchemy(table_name)
        )

        with self._lock:
            self._schema_cache[cache_key] = (time.monotonic(), info)
        return info

    def _get_table_schema_duckdb(self, table_name: str) -> TableInfo | None:
        catalog, schema, name = _parse_table_parts(table_name)
        if not name:
            return None

        conn = self._get_duckdb_conn()
        cur = conn.cursor()
        try:
            conditions = ["lower(table_name) = lower(?)"]
            params: list[str] = [name]
            if schema:
                conditions.append("lower(table_schema) = lower(?)")
                params.append(schema)
            else:
                conditions.append("lower(table_schema) NOT IN ('information_schema', 'pg_catalog')")
            if catalog:
                conditions.append("lower(table_catalog) = lower(?)")
                params.append(catalog)

            where_sql = " AND ".join(conditions)
            cur.execute(
                f"""
                SELECT table_catalog, table_schema, table_name, column_name, data_type, is_nullable
                FROM information_schema.columns
                WHERE {where_sql}
                ORDER BY ordinal_position
                """,
                params,
            )
            rows = cur.fetchall()
            if not rows:
                return None

            resolved_catalog = rows[0][0] or catalog
            resolved_schema = rows[0][1] or schema
            resolved_name = rows[0][2] or name

            columns = [
                ColumnInfo(
                    name=r[3],
                    data_type=str(r[4]),
                    nullable=str(r[5]).upper() != "NO",
                )
                for r in rows
            ]

            comment = ""
            try:
                cur.execute(
                    """
                    SELECT comment FROM duckdb_tables()
                    WHERE lower(schema_name) = lower(?) AND lower(table_name) = lower(?)
                    LIMIT 1
                    """,
                    [resolved_schema, resolved_name],
                )
                c_row = cur.fetchone()
                if c_row and c_row[0]:
                    comment = str(c_row[0])
            except Exception:
                pass

            return TableInfo(
                catalog=resolved_catalog,
                schema=resolved_schema,
                name=resolved_name,
                comment=comment,
                columns=columns,
            )
        except Exception as exc:
            raise BackendError(f"Failed to inspect DuckDB table '{table_name}': {exc}") from exc
        finally:
            try:
                cur.close()
            except Exception:
                pass

    def _get_table_schema_sqlalchemy(self, table_name: str) -> TableInfo | None:
        catalog, schema, name = _parse_table_parts(table_name)
        if not name:
            return None

        engine = self._get_engine()
        try:
            insp = inspect(engine)
        except Exception as exc:
            if _is_auth_failure(exc):
                raise BackendAuthError(str(exc)) from exc
            raise BackendError(f"Failed to inspect database metadata: {exc}") from exc

        # If a different 3-part catalog is requested, try cross-catalog information_schema first
        if catalog and self.catalog and catalog.lower() != self.catalog.lower():
            cross = self._get_schema_from_catalog_info_schema(engine, catalog, schema, name)
            if cross is not None:
                return cross

        schema_arg = schema or None
        raw_cols: list[dict[str, Any]] = []
        resolved_schema = schema
        resolved_name = name

        try:
            raw_cols = list(insp.get_columns(name, schema=schema_arg))
        except Exception:
            raw_cols = []

        # If 3-part catalog.schema.table failed with schema=schema, try schema="catalog.schema"
        if not raw_cols and catalog and schema:
            try:
                raw_cols = list(insp.get_columns(name, schema=f"{catalog}.{schema}"))
            except Exception:
                raw_cols = []

        # Case-insensitive / unqualified lookup via cached table list
        if not raw_cols:
            for candidate in self._list_tables_sync():
                if candidate.name.lower() != name.lower():
                    continue
                if schema and candidate.schema.lower() != schema.lower():
                    continue
                try:
                    raw_cols = list(
                        insp.get_columns(
                            candidate.name,
                            schema=candidate.schema or None,
                        )
                    )
                    if raw_cols:
                        resolved_schema = candidate.schema
                        resolved_name = candidate.name
                        break
                except Exception:
                    continue

        if not raw_cols:
            return None

        columns = [
            ColumnInfo(
                name=str(col["name"]),
                data_type=str(col.get("type", "")),
                comment=str(col.get("comment") or ""),
                nullable=bool(col.get("nullable", True)),
            )
            for col in raw_cols
        ]

        table_comment = ""
        try:
            comment_info = insp.get_table_comment(
                resolved_name, schema=resolved_schema or None
            )
            if isinstance(comment_info, dict) and comment_info.get("text"):
                table_comment = str(comment_info["text"])
        except Exception:
            pass

        return TableInfo(
            catalog=catalog or self.catalog,
            schema=resolved_schema,
            name=resolved_name,
            comment=table_comment,
            columns=columns,
        )

    def _get_schema_from_catalog_info_schema(
        self, engine: Engine, catalog: str, schema: str, name: str
    ) -> TableInfo | None:
        """Query <catalog>.information_schema.columns for 3-part cross-catalog lookups."""
        if not (_SAFE_IDENT_RE.match(catalog) and schema):
            return None
        try:
            with engine.connect() as conn:
                res = conn.execute(
                    text(
                        f"SELECT column_name, data_type, is_nullable "
                        f"FROM {catalog}.information_schema.columns "
                        f"WHERE lower(table_schema) = lower(:schema) "
                        f"AND lower(table_name) = lower(:table) "
                        f"ORDER BY ordinal_position"
                    ),
                    {"schema": schema, "table": name},
                )
                rows = res.fetchall()
            if not rows:
                return None
            return TableInfo(
                catalog=catalog,
                schema=schema,
                name=name,
                columns=[
                    ColumnInfo(
                        name=str(r[0]),
                        data_type=str(r[1]),
                        nullable=str(r[2]).upper() != "NO",
                    )
                    for r in rows
                ],
            )
        except Exception as exc:
            logger.debug("Cross-catalog lookup for {}.{}.{} failed: {}", catalog, schema, name, exc)
            return None

    async def close(self) -> None:
        await anyio.to_thread.run_sync(self._close_sync)

    def _close_sync(self) -> None:
        with self._lock:
            if self._duckdb_conn is not None:
                try:
                    self._duckdb_conn.close()
                except Exception as exc:
                    logger.debug("Failed to close DuckDB connection: {}", exc)
                self._duckdb_conn = None
            if self._engine is not None and self._owns_engine:
                try:
                    self._engine.dispose()
                except Exception as exc:
                    logger.debug("Failed to dispose SQLAlchemy engine: {}", exc)
                self._engine = None
            self._tables_cache = None
            self._schema_cache.clear()
