"""
Server-side report ledger — records that a report was generated, by which
module, and what it cost, regardless of which client triggered it (the app's
own frontend, or a direct API call/curl/automation/another client).

Stores the FULL result data alongside metadata, so any report — including
ones a browser never streamed itself — can be opened for full detail from
`GET /api/reports/{run_id}`, not just listed with a cost figure.
`list_reports()` deliberately excludes the data blob to keep the summary
listing cheap; `get_report()` is the only call that pays for it.

Two stores. SQLite (shared with usage_logger.py) always gets a copy, but
Render's local disk is wiped by every deploy AND every restart. When
KV_REST_API_URL / KV_REST_API_TOKEN (or the UPSTASH_REDIS_REST_* names) are
set, reports also go to Upstash Redis over HTTPS, which survives both, and
reads come from there. A KV failure falls back to SQLite.

KV keys, prefixed so the store can be shared with organogram-engine:
    itdeals:reports         sorted set of run_ids, score = ts
    itdeals:meta            hash run_id -> JSON summary row (what listing reads)
    itdeals:data:{run_id}   gzip+base64 JSON result data
"""

import asyncio
import base64
import gzip
import json
import logging
import os
import sqlite3
import time

import httpx

logger = logging.getLogger("reports")

_DB_PATH = os.path.join(os.getenv("USAGE_DB_DIR", "/tmp"), "gemini_usage.db")


_IDS, _META, _DATA = "itdeals:reports", "itdeals:meta", "itdeals:data:"
_MAX_KV_REPORTS = 1000  # oldest are dropped beyond this


def _kv_config() -> tuple[str, str]:
    url = os.getenv("KV_REST_API_URL") or os.getenv("UPSTASH_REDIS_REST_URL") or ""
    token = os.getenv("KV_REST_API_TOKEN") or os.getenv("UPSTASH_REDIS_REST_TOKEN") or ""
    return url.strip().rstrip("/"), token.strip()


def storage_backend() -> str:
    """'kv' survives restarts; 'ephemeral' does not. Shown on /health."""
    return "kv" if all(_kv_config()) else "ephemeral"


def _kv(*commands: list) -> list:
    url, token = _kv_config()
    resp = httpx.post(f"{url}/pipeline", json=list(commands), timeout=15,
                      headers={"Authorization": f"Bearer {token}"})
    resp.raise_for_status()
    out = resp.json()
    for item in out:
        if item.get("error"):
            raise RuntimeError(f"KV error: {item['error']}")
    return [item.get("result") for item in out]


def _kv_try(what: str, fn):
    """(True, result) from KV, or (False, None) when it is unset or failing."""
    if storage_backend() != "kv":
        return False, None
    try:
        return True, fn()
    except Exception as e:
        # Type only: httpx messages carry the store's URL.
        logger.warning(f"report KV {what} failed: {type(e).__name__}")
        return False, None


def _kv_save(row: dict, data: dict) -> None:
    rid = row["run_id"]
    blob = base64.b64encode(gzip.compress(json.dumps(data).encode())).decode()
    # Data first, so a listed report can always be opened.
    _kv(["SET", _DATA + rid, blob])
    old = _kv(["HSET", _META, rid, json.dumps(row)],
              ["ZADD", _IDS, str(row["ts"]), rid],
              ["ZRANGE", _IDS, "0", str(-_MAX_KV_REPORTS - 1)])[2]
    if old:
        _kv_delete(old)


def _kv_delete(ids: list[str]) -> None:
    _kv(["ZREM", _IDS, *ids], ["HDEL", _META, *ids], ["DEL", *[_DATA + i for i in ids]])


def _kv_list(module: str, limit: int) -> list[dict]:
    ids = _kv(["ZREVRANGE", _IDS, "0", "-1"])[0]
    if not ids:
        return []
    rows = [json.loads(m) for m in _kv(["HMGET", _META, *ids])[0] if m]
    return [r for r in rows if not module or r["module"] == module][:limit]


def _kv_get(run_id: str) -> dict | None:
    meta, blob = _kv(["HGET", _META, run_id], ["GET", _DATA + run_id])
    if not meta or not blob:
        return None
    return {**json.loads(meta), "data": json.loads(gzip.decompress(base64.b64decode(blob)))}


def _retrying(fn, *, attempts: int = 8, base_delay: float = 0.05):
    last_err = None
    for attempt in range(attempts):
        try:
            return fn()
        except sqlite3.OperationalError as e:
            last_err = e
            if "locked" not in str(e).lower():
                raise
            time.sleep(base_delay * (attempt + 1))
    raise last_err


def _get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(_DB_PATH, timeout=10)

    def _setup():
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=10000")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS reports (
                run_id TEXT PRIMARY KEY,
                ts REAL NOT NULL,
                module TEXT NOT NULL,
                target TEXT,
                summary TEXT,
                usage_json TEXT,
                data_json TEXT
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_reports_module ON reports(module)")
        conn.commit()

    _retrying(_setup)
    return conn


def save_report(run_id: str, module: str, target: str, summary: str,
                 usage: dict | None, data: dict | None = None) -> None:
    """Record one completed report, including its full result data so it can
    later be opened for detail regardless of which client generated it.
    Never raises — a ledger write failure must never break the response the
    caller is waiting on."""
    if not run_id:
        return
    _kv_try("save", lambda: _kv_save(
        {"run_id": run_id, "ts": time.time(), "module": module, "target": target or "",
         "summary": summary or "", "usage": usage or {}}, data if data is not None else {}))
    try:
        conn = _get_conn()
        try:
            def _insert():
                conn.execute(
                    "INSERT OR REPLACE INTO reports "
                    "(run_id, ts, module, target, summary, usage_json, data_json) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (run_id, time.time(), module, target or "", summary or "",
                     json.dumps(usage or {}), json.dumps(data if data is not None else {})),
                )
                conn.commit()
            _retrying(_insert)
        finally:
            conn.close()
    except Exception as e:
        logger.warning(f"save_report failed for {module}/{run_id}: {e}")


_saving: set[asyncio.Task] = set()  # strong refs, so a save is never garbage-collected mid-write


def save_report_detached(run_id: str, module: str, target: str, summary: str, data: dict) -> asyncio.Task:
    """Save in a task of its own and return it (result: the run's usage).

    Use this from a stream's `finally`. When the caller hangs up, Starlette
    cancels the request, and any `await` in that `finally` is cancelled too —
    so awaiting the save there silently drops the report."""
    from usage_logger import get_usage_by_run

    async def _save():
        usage = await asyncio.to_thread(get_usage_by_run, run_id)
        await asyncio.to_thread(save_report, run_id, module, target, summary, usage, data)
        return usage

    task = asyncio.create_task(_save())
    _saving.add(task)
    task.add_done_callback(_saving.discard)
    return task


def list_reports(module: str = "", limit: int = 100) -> list[dict]:
    """Summary listing only — no data_json, keeps this cheap for the History panel."""
    ok, rows = _kv_try("list", lambda: _kv_list(module, limit))
    if ok:
        return rows
    conn = _get_conn()
    try:
        if module:
            rows = conn.execute(
                "SELECT run_id, ts, module, target, summary, usage_json FROM reports "
                "WHERE module = ? ORDER BY ts DESC LIMIT ?",
                (module, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT run_id, ts, module, target, summary, usage_json FROM reports "
                "ORDER BY ts DESC LIMIT ?",
                (limit,),
            ).fetchall()
    finally:
        conn.close()

    out = []
    for run_id, ts, mod, target, summary, usage_json in rows:
        try:
            usage = json.loads(usage_json) if usage_json else {}
        except Exception:
            usage = {}
        out.append({"run_id": run_id, "ts": ts, "module": mod, "target": target,
                     "summary": summary, "usage": usage})
    return out


def get_report(run_id: str) -> dict | None:
    """Full record including result data — for opening an entry's detail view."""
    ok, found = _kv_try("get", lambda: _kv_get(run_id))
    if ok and found:
        return found
    conn = _get_conn()
    try:
        row = conn.execute(
            "SELECT run_id, ts, module, target, summary, usage_json, data_json "
            "FROM reports WHERE run_id = ?",
            (run_id,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    run_id, ts, mod, target, summary, usage_json, data_json = row
    try:
        usage = json.loads(usage_json) if usage_json else {}
    except Exception:
        usage = {}
    try:
        data = json.loads(data_json) if data_json else {}
    except Exception:
        data = {}
    return {"run_id": run_id, "ts": ts, "module": mod, "target": target,
            "summary": summary, "usage": usage, "data": data}


def delete_report(run_id: str) -> None:
    _kv_try("delete", lambda: _kv_delete([run_id]))
    conn = _get_conn()
    try:
        conn.execute("DELETE FROM reports WHERE run_id = ?", (run_id,))
        conn.commit()
    finally:
        conn.close()


def clear_reports(module: str = "") -> None:
    def _clear():
        ids = [r["run_id"] for r in _kv_list(module, _MAX_KV_REPORTS)]
        if ids:
            _kv_delete(ids)
    _kv_try("clear", _clear)
    conn = _get_conn()
    try:
        if module:
            conn.execute("DELETE FROM reports WHERE module = ?", (module,))
        else:
            conn.execute("DELETE FROM reports")
        conn.commit()
    finally:
        conn.close()
