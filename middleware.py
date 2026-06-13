import time
from collections import defaultdict
from threading import Lock

from fastapi import HTTPException, Request

from config import RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW_SECONDS

_rate_lock = Lock()
_rate_buckets = defaultdict(list)


def client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    if request.client:
        return request.client.host
    return "unknown"


def enforce_rate_limit(request: Request) -> None:
    ip = client_ip(request)
    now = time.time()
    window_start = now - RATE_LIMIT_WINDOW_SECONDS

    with _rate_lock:
        timestamps = [ts for ts in _rate_buckets[ip] if ts >= window_start]
        if len(timestamps) >= RATE_LIMIT_REQUESTS:
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded. Please try again later.",
            )
        timestamps.append(now)
        _rate_buckets[ip] = timestamps
