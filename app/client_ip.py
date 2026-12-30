"""Which customer is this? The rate limiter's answer.

On Render, every request reaches the app from Render's own proxy, so
request.client.host is the proxy, not the customer: everyone would share
one rate-limit bucket. The customer's address is in X-Forwarded-For.

That header is a list, and the CLIENT writes the start of it. Each proxy
appends the address it received the request from. So the leftmost entry
is whatever the client claims (spoofable: a random value per request
would dodge any limit), and the trustworthy entry is the one added by
the last proxy we control, counted from the RIGHT.

TRUSTED_PROXY_HOPS (default 1) is how many proxies sit in front of the
app. Verify it after deploying with GET /audit/client-ip (admin only).
"""
import os


def _trusted_hops() -> int:
    try:
        return max(0, int(os.getenv("TRUSTED_PROXY_HOPS", "1")))
    except ValueError:
        return 1


def client_ip(request) -> str:
    """request: a Starlette Request (only .headers and .client are used)."""
    hops = _trusted_hops()
    forwarded = request.headers.get("x-forwarded-for", "")
    chain = [h.strip() for h in forwarded.split(",") if h.strip()]
    if hops and chain:
        # Rightmost `hops` entries were written by our proxies; the one
        # furthest left of those is the address our outermost proxy saw.
        return chain[-hops] if len(chain) >= hops else chain[0]
    return request.client.host if request.client else "unknown"
