"""
Phase 1: audit the current prompt before changing anything.

Answers three questions:
  1. How big is the static block, in real tokens (not characters)?
  2. Does it clear the model's minimum cacheable prefix?
  3. Is the menu deterministic call-to-call, or does it shift bytes?

Degrades gracefully: if Supabase is unreachable, it still reports the exact
persona/rules token count (which is the dominant term) and says so plainly
rather than guessing at the menu.
"""
import sys

from common import (
    MODEL, SYSTEM_PROMPT, build_full_system, build_menu_text, client, fetch_menu,
)

# Minimum cacheable prefix for Haiku 4.5. Below this the API silently
# refuses to cache: no error, cache_creation_input_tokens just stays 0.
# This is model-specific -- Opus 5 is 512, Sonnet 4.6 is 1024, Haiku 4.5 is 4096.
MIN_CACHEABLE_PREFIX = 4096


def count(text):
    """Real token count from the API. Never estimate this from characters."""
    return client.messages.count_tokens(
        model=MODEL,
        system=text,
        messages=[{"role": "user", "content": "hi"}],
    ).input_tokens


def bar(n, threshold, width=44):
    filled = min(int(width * n / threshold), width)
    return "#" * filled + "." * (width - filled)


print("=" * 64)
print("PHASE 1 AUDIT")
print("=" * 64)
print(f"model                    {MODEL}")
print(f"min cacheable prefix     {MIN_CACHEABLE_PREFIX:,} tokens  (model-specific)")
print()

# ---- Part A: persona + rules. Needs the API only. -----------------------
try:
    persona_tokens = count(SYSTEM_PROMPT)
except Exception as e:
    print(f"FATAL: could not reach the Messages API -- {type(e).__name__}: {e}")
    print("Fix ANTHROPIC_API_KEY in .env and re-run. No estimating.")
    sys.exit(1)

print(f"SYSTEM_PROMPT chars      {len(SYSTEM_PROMPT):,}")
print(f"SYSTEM_PROMPT tokens     {persona_tokens:,}   <- EXACT, measured")
print()

# ---- Part B: the menu. Needs Supabase. ----------------------------------
menu_ok = True
try:
    menu_a = fetch_menu()
    menu_b = fetch_menu()   # second identical query, to test row-order determinism
except Exception as e:
    menu_ok = False
    print(f"menu               UNAVAILABLE -- {type(e).__name__}")
    print("                   (Supabase unreachable; menu tokens not measured)")
    print()

if menu_ok:
    text_a, text_b = build_menu_text(menu_a), build_menu_text(menu_b)
    full = build_full_system(menu_a)
    full_tokens = count(full)
    menu_tokens = full_tokens - persona_tokens

    print(f"menu_text chars          {len(text_a):,}")
    print(f"menu tokens              {menu_tokens:,}")
    print(f"FULL static block        {full_tokens:,} tokens   <- EXACT, measured")
    print()
    print(f"  [{bar(full_tokens, MIN_CACHEABLE_PREFIX)}] {full_tokens:,} / {MIN_CACHEABLE_PREFIX:,}")
    print()
    if full_tokens >= MIN_CACHEABLE_PREFIX:
        print(f"VERDICT: CACHEABLE -- clears the minimum by "
              f"{full_tokens - MIN_CACHEABLE_PREFIX:,} tokens.")
    else:
        print(f"VERDICT: TOO SHORT TO CACHE -- short by "
              f"{MIN_CACHEABLE_PREFIX - full_tokens:,} tokens.")
        print("         cache_control here would be a SILENT no-op:")
        print("         no error, cache_creation_input_tokens stays 0.")
    print()
    print("-- menu determinism --")
    print(f"identical across two fetches?  {text_a == text_b}")
    print(f"category order, fetch A        {list(menu_a.keys())}")
    print(f"category order, fetch B        {list(menu_b.keys())}")
    print(f"items per category             { {k: len(v) for k, v in menu_a.items()} }")
    if text_a != text_b:
        print("WARNING: menu bytes differ between two identical queries.")
        print("         No ORDER BY -> row order is not guaranteed -> cache breaks.")
else:
    print(f"lower bound on static block   {persona_tokens:,} tokens (persona only)")
    print(f"  [{bar(persona_tokens, MIN_CACHEABLE_PREFIX)}] {persona_tokens:,} / {MIN_CACHEABLE_PREFIX:,}")
    print()
    gap = MIN_CACHEABLE_PREFIX - persona_tokens
    if gap > 0:
        print(f"The menu would need to add {gap:,}+ tokens to reach the minimum.")
    else:
        print("Persona alone already clears the minimum; menu only adds headroom.")

print("=" * 64)
