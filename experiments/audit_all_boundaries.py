"""
Audit every live model call site in one run, each measured separately.

Call sites (found by searching for messages.create / messages.stream):
  1. get_streaming_response   -> build_chat_payload       (live, every message)
  2. extract_order_inventory  -> build_inventory_payload  (live, packaging msgs)
  3. get_welcome_message      -> never called, nothing to measure

Run:
    PYTHONIOENCODING=utf-8 ./venv/Scripts/python.exe experiments/audit_all_boundaries.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app.main  # noqa: F401  (must load first: routes <-> main circular import)
from app.agent import build_chat_payload, build_inventory_payload, client
from app.routes import validate_phones_in_message
from common import fetch_menu


def tokens(payload):
    """Exact input tokens for a payload, via the counting endpoint. Sends no generation."""
    args = {k: v for k, v in payload.items() if k != "max_tokens"}
    return client.messages.count_tokens(**args).input_tokens


def slot_chars(payload):
    system = payload.get("system", "")
    msgs = sum(len(m["content"]) for m in payload["messages"])
    return len(system) if isinstance(system, str) else 0, msgs


menu = fetch_menu()

SHORT = "I want 3 beef suya, put 2 of them separate"
LONG = ("I want 3 beef suya and 10 chicken suya, put 2 beef in one pack for me, "
        "1 beef separate for my oga, and the rest of the chicken in individual "
        "packs, plus 2 cokes together")

chat_msg = validate_phones_in_message("what is on the menu?")

cases = [
    ("1. main chat   (every message)", build_chat_payload([{"role": "user", "content": chat_msg}], menu)),
    ("2. inventory   (short packaging msg)", build_inventory_payload(SHORT)),
    ("2. inventory   (long packaging msg)", build_inventory_payload(LONG)),
]

print(f"{'call site':40} {'system':>8} {'messages':>9} {'tokens':>8}")
print("-" * 69)
results = {}
for label, payload in cases:
    sys_chars, msg_chars = slot_chars(payload)
    n = tokens(payload)
    results[label] = n
    print(f"{label:40} {sys_chars:>7}c {msg_chars:>8}c {n:>8}")
print("-" * 69)
print("3. welcome      (dead code)                 never called")

chat = results[cases[0][0]]
short = results[cases[1][0]]
long_ = results[cases[2][0]]

print("\nWhat one user action costs in input tokens:")
print(f"  plain message                    : {chat:>5}   (1 call)")
print(f"  packaging message, short         : {chat + short:>5}   (2 calls: {chat} + {short})")
print(f"  packaging message, long          : {chat + long_:>5}   (2 calls: {chat} + {long_})")
print(f"\nExtraction call as a share of the chat call: {short / chat * 100:.1f}% (short), {long_ / chat * 100:.1f}% (long)")
