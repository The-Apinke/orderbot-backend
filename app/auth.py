import hmac
import os
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request, Security
from fastapi.security.api_key import APIKeyHeader

from app.client_ip import client_ip

api_key_header = APIKeyHeader(name="X-Admin-Key", auto_error=False)

# Lockout after repeated WRONG keys only. Correct keys never count, so the
# dashboard's 30-second refresh can't lock its own owner out.
MAX_FAILURES = 5
WINDOW_SECONDS = 15 * 60

# In memory: resets when Render restarts the app. That's acceptable here:
# it turns unlimited guessing into 5 per 15 minutes per address.
_failures: dict[str, deque] = defaultdict(deque)


def _recent_failures(ip: str, now: float) -> deque:
    attempts = _failures[ip]
    while attempts and now - attempts[0] > WINDOW_SECONDS:
        attempts.popleft()
    return attempts


def admin_required(request: Request, key: str = Security(api_key_header)):
    ip = client_ip(request)
    now = time.monotonic()
    attempts = _recent_failures(ip, now)
    if len(attempts) >= MAX_FAILURES:
        raise HTTPException(status_code=429, detail="Too many wrong passwords. Try again in 15 minutes.")

    admin_key = os.getenv("ADMIN_API_KEY", "")
    # compare_digest takes the same time whether the first or last character
    # is wrong, so the key can't be guessed one character at a time.
    if not admin_key or not key or not hmac.compare_digest(key.encode(), admin_key.encode()):
        attempts.append(now)
        raise HTTPException(status_code=401, detail="Unauthorized")

    _failures.pop(ip, None)
