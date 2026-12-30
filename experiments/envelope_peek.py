"""
Rung 2 of the Intercept ladder: the payload has a name, so it can be measured.

Rung 1 could only print. This file proves what naming the payload buys:
build_chat_payload() returns the envelope and sends nothing, so we can
token-count it, break it down by slot, and only then spend an API call --
and compare what we predicted against what we were billed.

Run it:
    PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe experiments/envelope_peek.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# app.main must load first: routes.py imports app.main and app.main imports
# routes.py, so importing routes directly hits a circular import.
import app.main  # noqa: F401
from app.routes import validate_phones_in_message
from app.agent import SYSTEM_PROMPT, build_chat_payload, client, get_streaming_response
from common import fetch_menu

MODEL = "claude-haiku-4-5-20251001"
DUMMY = [{"role": "user", "content": "hi"}]


def count(system, messages):
    """Exact token count from the API. Sends no generation, costs nothing."""
    kwargs = {"model": MODEL, "messages": messages}
    if system is not None:
        kwargs["system"] = system
    return client.messages.count_tokens(**kwargs).input_tokens


menu = fetch_menu()
print(f"menu fetched from Supabase: "
      f"{sum(len(v) for v in menu.values())} items in {len(menu)} categories\n")

# The customer's message, rewritten the way routes.py line 117 rewrites it.
typed = "my name is Ife and my number is 08012345678"
validated = validate_phones_in_message(typed)
messages = [{"role": "user", "content": validated}]

# ---- Rung 2: the envelope exists as an object, unsent ----------------------
payload = build_chat_payload(messages, menu)

print("=" * 68)
print("THE PAYLOAD -- built, not sent")
print("=" * 68)
for key in payload:
    shape = f"{len(payload[key])} chars" if isinstance(payload[key], str) else payload[key]
    print(f"  {key:12} {shape if key != 'messages' else f'{len(payload[key])} message(s)'}")

# count_tokens takes the same shape as the real call, minus max_tokens.
count_args = {k: v for k, v in payload.items() if k != "max_tokens"}
total_predicted = client.messages.count_tokens(**count_args).input_tokens

# Isolate each slot by subtraction: every count below carries the same fixed
# per-request overhead, so the differences between them are clean.
overhead = count(None, DUMMY)                      # request frame + "hi"
persona_plus = count(SYSTEM_PROMPT, DUMMY)         # + persona
full_plus = count(payload["system"], DUMMY)        # + persona + menu

persona = persona_plus - overhead
menu_tokens = full_plus - persona_plus
messages_tokens = total_predicted - full_plus + overhead

print("\n" + "=" * 68)
print("COMPOSITION -- real tokens, measured, nothing estimated")
print("=" * 68)
rows = [
    ("system: persona + rules", persona),
    ("system: menu", menu_tokens),
    ("messages (this turn)", messages_tokens),
    ("request overhead", overhead),
]
for label, n in rows:
    pct = n / total_predicted * 100
    bar = "#" * max(1, round(pct / 2))
    print(f"  {label:26} {n:>6} tok  {pct:>5.1f}%  {bar}")
print(f"  {'TOTAL PREDICTED':26} {total_predicted:>6} tok")

# ---- Prompt caching: compare against the real floor for this model --------
CACHE_FLOOR = {"Haiku 4.5 (yours)": 4096, "Sonnet 5": 1024, "Opus 5.5": 512}
print("\n" + "=" * 68)
print("CACHEABILITY -- same bytes, different answer per model")
print("=" * 68)
static = persona + menu_tokens
print(f"  static prefix (persona + menu): {static} tokens\n")
for name, floor in CACHE_FLOOR.items():
    verdict = "CACHES" if static >= floor else f"TOO SHORT by {floor - static}"
    print(f"  floor {floor:>5} -- {name:20} {verdict}")

# ---- Rung 3: send it, and compare prediction against the bill -------------
print("\n" + "=" * 68)
print("THE RECEIPT -- what we were actually billed")
print("=" * 68)
with get_streaming_response(messages, menu) as stream:
    reply = "".join(stream.text_stream)
    final = stream.get_final_message()

u = final.usage
billed = u.input_tokens + (getattr(u, "cache_creation_input_tokens", 0) or 0) \
         + (getattr(u, "cache_read_input_tokens", 0) or 0)
print(f"  predicted (count_tokens) : {total_predicted}")
print(f"  billed    (usage)        : {billed}")
print(f"  gap                      : {billed - total_predicted}")
print(f"  output_tokens            : {u.output_tokens}")
print(f"  cache_read               : {getattr(u, 'cache_read_input_tokens', 0) or 0}")
print(f"  cache_creation           : {getattr(u, 'cache_creation_input_tokens', 0) or 0}")
print(f"\n  reply: {reply[:160]}")
