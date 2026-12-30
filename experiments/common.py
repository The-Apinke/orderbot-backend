"""
Shared helpers for the prompt-caching experiment.

Everything here mirrors the production path in app/agent.py + app/routes.py
exactly, so the numbers we measure are the numbers production would see.
Nothing in this folder is imported by the app.
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import anthropic
from dotenv import load_dotenv

from app.agent import SYSTEM_PROMPT
from app.database import supabase

load_dotenv()

MODEL = "claude-haiku-4-5-20251001"   # same model production calls
MAX_TOKENS = 600                      # same as get_streaming_response()

# Published price for Haiku 4.5, USD per million tokens.
PRICE_INPUT_PER_MTOK = 1.00
PRICE_OUTPUT_PER_MTOK = 5.00
# Prompt-caching multipliers on the base input price.
CACHE_WRITE_MULTIPLIER_5M = 1.25      # 5-minute TTL write premium
CACHE_READ_MULTIPLIER = 0.10          # ~90% off

client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))


def fetch_menu() -> dict:
    """Byte-for-byte the same query routes.py /chat runs on every request."""
    resp = supabase.table("menu_items").select("*").eq("available", True).execute()
    menu = {}
    for item in resp.data:
        category = item["category"]
        if category not in menu:
            menu[category] = []
        menu[category].append({
            "name": item["name"],
            "description": item["description"],
            "price": item["price"],
        })
    return menu


def build_menu_text(menu: dict) -> str:
    """Copied verbatim from agent.get_streaming_response()."""
    menu_text = (
        "Here is today's menu (customers may refer to items by their number, "
        "e.g. 'no4' or '#4' means item 4):\n\n"
    )
    counter = 1
    for category, items in menu.items():
        menu_text += f"{category}:\n"
        for item in items:
            menu_text += f"  #{counter:02d} {item['name']}: ₦{item['price']:,}"
            if item["description"]:
                menu_text += f" ({item['description']})"
            menu_text += "\n"
            counter += 1
        menu_text += "\n"
    return menu_text


def build_full_system(menu: dict) -> str:
    """The exact string production passes as `system=`."""
    return SYSTEM_PROMPT + "\n\n" + build_menu_text(menu)


# The test conversation: greeting -> menu question -> order -> modify -> confirm.
TEST_TURNS = [
    "hello",
    "what do you have on the menu?",
    "let me get 2 beef suya and 1 chicken suya",
    "actually make the chicken suya extra pepper, no onions",
    "that's all, my name is Ife and my number is 08012345678",
    "yes that's correct, please confirm the order",
]


def cost_usd(input_tokens, output_tokens, cache_write_tokens=0, cache_read_tokens=0):
    """Cost of a single API call in USD, at published Haiku 4.5 rates."""
    return (
        input_tokens * PRICE_INPUT_PER_MTOK / 1_000_000
        + cache_write_tokens * PRICE_INPUT_PER_MTOK * CACHE_WRITE_MULTIPLIER_5M / 1_000_000
        + cache_read_tokens * PRICE_INPUT_PER_MTOK * CACHE_READ_MULTIPLIER / 1_000_000
        + output_tokens * PRICE_OUTPUT_PER_MTOK / 1_000_000
    )


def run_conversation(system_param, label):
    """
    Drive the 6-turn test conversation and record per-call telemetry.

    `system_param` is passed straight through to the API as `system=`, so the
    only difference between the baseline and cached runs is its shape.
    """
    history = []
    rows = []

    for i, user_text in enumerate(TEST_TURNS, start=1):
        history.append({"role": "user", "content": user_text})

        started = time.perf_counter()
        with client.messages.stream(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=system_param,
            messages=history,
        ) as stream:
            reply = "".join(stream.text_stream)
            final = stream.get_final_message()
        latency_ms = (time.perf_counter() - started) * 1000

        u = final.usage
        cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
        cache_read = getattr(u, "cache_read_input_tokens", 0) or 0

        rows.append({
            "run": label,
            "turn": i,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "user_message": user_text,
            "input_tokens": u.input_tokens,
            "cache_creation_input_tokens": cache_write,
            "cache_read_input_tokens": cache_read,
            "output_tokens": u.output_tokens,
            "total_prompt_tokens": u.input_tokens + cache_write + cache_read,
            "latency_ms": round(latency_ms, 1),
            "cost_usd": cost_usd(u.input_tokens, u.output_tokens, cache_write, cache_read),
            "reply_preview": reply[:120].replace("\n", " "),
        })

        history.append({"role": "assistant", "content": reply})
        print(
            f"  turn {i}: in={u.input_tokens:>5}  write={cache_write:>5}  "
            f"read={cache_read:>5}  out={u.output_tokens:>4}  {latency_ms:>7.0f}ms"
        )

    return rows
