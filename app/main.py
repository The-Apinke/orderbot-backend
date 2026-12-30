import json
import os

from dotenv import load_dotenv
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler as _slowapi_429
from slowapi.errors import RateLimitExceeded

from app.client_ip import client_ip

load_dotenv()

# Keyed on the real customer address behind Render's proxy, not the
# proxy's own address (which would put every customer in one bucket).
limiter = Limiter(key_func=client_ip)

# Voice notes: 2 MB of browser Opus audio is several minutes, far more than
# anyone needs to order suya. Whisper bills per minute, so this caps cost.
MAX_AUDIO_BYTES = 2 * 1024 * 1024
_MULTIPART_OVERHEAD = 16 * 1024

from app.routes import router
from app.audit_routes import router as audit_router
from app.database import supabase

# The interactive API explorer (/docs, /redoc, /openapi.json) is off in
# production: every endpoint is protected either way, but there's no reason
# to hand visitors a map and a "try it" button. Set ENABLE_API_DOCS=1 in
# your local .env to get it back while developing.
_docs = os.getenv("ENABLE_API_DOCS") == "1"
app = FastAPI(
    title="OrderBot API",
    version="1.0.0",
    docs_url="/docs" if _docs else None,
    redoc_url="/redoc" if _docs else None,
    openapi_url="/openapi.json" if _docs else None,
)
app.state.limiter = limiter
def rate_limit_exceeded(request: Request, exc: RateLimitExceeded):
    """slowapi's 429 plus a human `detail` the frontend can show as-is.
    A per-day limit is the site-wide RuleCheck cap: nothing the visitor
    did, so the message says so instead of blaming them."""
    response = _slowapi_429(request, exc)
    if "day" in str(exc.detail):
        detail = "RuleCheck has reached today's demo limit. Please come back tomorrow."
    elif request.url.path.startswith("/audit"):
        detail = "Audit limit reached (3 per hour per visitor). Please try again later."
    else:
        detail = "Too many requests. Please wait a moment and try again."
    body = json.loads(response.body)
    body["detail"] = detail
    new = JSONResponse(body, status_code=429)
    for k, v in response.headers.items():
        if k.lower().startswith(("x-ratelimit", "retry-after")):
            new.headers[k] = v
    return new


app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded)

def _allowed_origins() -> list[str]:
    """ALLOWED_ORIGINS: comma-separated sites allowed to call this API from
    a browser, e.g. "https://your-site.vercel.app,http://localhost:3000".
    Unset falls back to "*" (the old behaviour) with a warning, so a deploy
    before the variable is set cannot take the live site down."""
    raw = os.getenv("ALLOWED_ORIGINS", "").strip()
    if not raw:
        print("WARNING: ALLOWED_ORIGINS is not set; CORS allows every origin.")
        return ["*"]
    return [o.strip().rstrip("/") for o in raw.split(",") if o.strip()]


app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins(),
    allow_credentials=False,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["Content-Type", "X-Admin-Key"],
)

@app.middleware("http")
async def cap_audio_upload(request: Request, call_next):
    """Refuse oversized voice uploads from the Content-Length header, before
    the body is read. Requests with no length (chunked) are refused too,
    since their size can't be known in advance. Browsers always send it."""
    if request.method == "POST" and request.url.path == "/chat/transcribe":
        length = request.headers.get("content-length", "")
        if not length.isdigit():
            return JSONResponse(status_code=411, content={"detail": "Upload size is required."})
        if int(length) > MAX_AUDIO_BYTES + _MULTIPART_OVERHEAD:
            return JSONResponse(status_code=413, content={"detail": "That voice note is too long. Please keep it under a minute or two."})
    return await call_next(request)


app.include_router(router)
app.include_router(audit_router)

@app.get("/")
def root():
    return {"message": "OrderBot API is running"}
