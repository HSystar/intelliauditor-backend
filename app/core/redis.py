import json
from typing import Any

_client = None

async def _get():
    global _client
    if _client is None:
        try:
            import redis.asyncio as aioredis
            from app.core.config import settings
            c = aioredis.from_url(settings.REDIS_URL, decode_responses=True,
                                  socket_connect_timeout=1)
            await c.ping()
            _client = c
        except Exception:
            _client = None
    return _client

async def set_bill_status(bill_id: str, status: str, meta: dict | None = None) -> None:
    r = await _get()
    if r:
        try: await r.setex(f"bill_status:{bill_id}", 3600,
                           json.dumps({"status": status, **(meta or {})}))
        except Exception: pass

async def get_bill_status(bill_id: str) -> dict | None:
    r = await _get()
    if r:
        try:
            raw = await r.get(f"bill_status:{bill_id}")
            return json.loads(raw) if raw else None
        except Exception: pass
    return None

async def cache_set(key: str, value: Any, ttl: int = 300) -> None:
    r = await _get()
    if r:
        try: await r.setex(key, ttl, json.dumps(value, default=str))
        except Exception: pass

async def cache_get(key: str) -> Any | None:
    r = await _get()
    if r:
        try:
            raw = await r.get(key)
            return json.loads(raw) if raw else None
        except Exception: pass
    return None

async def check_redis_health() -> bool:
    r = await _get()
    if not r: return False
    try: await r.ping(); return True
    except Exception: return False
