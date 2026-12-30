"""Server-side order building.

The model (or the browser cart) only says WHAT the customer wants. This
module decides what it COSTS. Every name is matched against the live menu
table, every price comes from the database, and the total is recomputed
here. Prices and totals sent by the model or the browser are ignored.

Pure functions only: no Supabase, no network. Routes fetch the menu rows
and pass them in, so this can be unit-tested without spending anything.
"""
import json
import re

ORDER_BLOCK_PATTERN = re.compile(r"\[ORDER_CONFIRMED\](.*?)\[/ORDER_CONFIRMED\]", re.DOTALL)

MAX_LINES = 50          # distinct entries in one order
MAX_QTY_PER_LINE = 50   # units of one entry
MAX_NAME_LEN = 80
MAX_NOTE_LEN = 500
MAX_PACKAGING_NOTE_LEN = 200


class OrderValidationError(ValueError):
    """The order cannot be placed as given. The message is safe to show
    the customer: it names menu problems, never internals."""


# --- Phone numbers ---------------------------------------------------------
# One definition, used by both the chat validation note and order creation,
# so the bot can never accept a number the order endpoint then rejects.

def classify_nigerian_phone(raw: str):
    """Return (kind, normalized_local) or (None, digits).

    kind is "international", "mobile" or "landline"; normalized_local is
    the number in local 0xxx format, which is what gets stored.
    """
    digits = re.sub(r"\D", "", raw or "")
    if len(digits) == 13 and digits.startswith("234"):
        return "international", "0" + digits[3:]
    if len(digits) == 11 and digits.startswith("0"):
        return "mobile", digits
    if 7 <= len(digits) <= 10 and re.match(r"^0[1-4]", digits):
        return "landline", digits
    return None, digits


def normalize_phone(raw: str) -> str:
    kind, normalized = classify_nigerian_phone(raw)
    if kind is None:
        raise OrderValidationError("That phone number doesn't look like a valid Nigerian number.")
    return normalized


# --- Parsing the model's block --------------------------------------------

def extract_order_block(text: str):
    """Return the parsed ORDER_CONFIRMED payload, or None if there is no block.

    Raises OrderValidationError if a block is present but is not valid JSON:
    the model tried to confirm an order and got the format wrong.
    """
    match = ORDER_BLOCK_PATTERN.search(text or "")
    if not match:
        return None
    try:
        payload = json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        raise OrderValidationError("I couldn't read the order details.")
    if not isinstance(payload, dict):
        raise OrderValidationError("I couldn't read the order details.")
    return payload


# --- Pricing ---------------------------------------------------------------

def _key(name) -> str:
    return re.sub(r"\s+", " ", str(name or "")).strip().lower()


def _quantity(value) -> int:
    # bool is a subclass of int in Python; True must not become 1 unit.
    if isinstance(value, bool):
        raise OrderValidationError("Each item needs a quantity.")
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, str) and value.strip().isdigit():
        value = int(value.strip())
    if not isinstance(value, int):
        raise OrderValidationError("Each item needs a whole-number quantity.")
    if not 1 <= value <= MAX_QTY_PER_LINE:
        raise OrderValidationError(f"Quantities must be between 1 and {MAX_QTY_PER_LINE}.")
    return value


def price_items(raw_items, menu_rows):
    """Match each requested item to an available menu row and price it.

    Returns (lines, total). Lookup is by menu id when one is given (the
    cart sends ids), otherwise by case-insensitive name (the model sends
    names). Unknown or unavailable items are collected and rejected
    together, so the customer hears about all of them at once.
    """
    if not isinstance(raw_items, list) or not raw_items:
        raise OrderValidationError("The order has no items.")
    if len(raw_items) > MAX_LINES:
        raise OrderValidationError(f"An order can have at most {MAX_LINES} entries.")

    available = [r for r in menu_rows if r.get("available", True)]
    by_id = {str(r["id"]): r for r in available if r.get("id") is not None}
    by_name = {_key(r["name"]): r for r in available}

    lines, unknown = [], []
    for raw in raw_items:
        if not isinstance(raw, dict):
            raise OrderValidationError("I couldn't read one of the items.")

        row = None
        if raw.get("id") is not None:
            row = by_id.get(str(raw["id"]))
        if row is None:
            row = by_name.get(_key(raw.get("name")))
        if row is None:
            unknown.append(str(raw.get("name") or raw.get("id") or "an unnamed item"))
            continue

        qty = _quantity(raw.get("quantity", 1))
        unit_price = row["price"]
        note = raw.get("packaging_note") or ""
        lines.append({
            "menu_item_id": row.get("id"),
            "name": row["name"],              # canonical menu name, not what was typed
            "price": unit_price,              # from the database, never from the request
            "quantity": qty,
            "line_total": unit_price * qty,
            "packaging_note": str(note)[:MAX_PACKAGING_NOTE_LEN],
        })

    if unknown:
        raise OrderValidationError(
            "These aren't on today's menu: " + ", ".join(unknown) + "."
        )

    total = sum(line["line_total"] for line in lines)
    return lines, total


def build_order(payload: dict, menu_rows) -> dict:
    """Turn a model- or cart-supplied payload into a row ready to insert."""
    name = str(payload.get("customer_name") or "").strip()
    if not name:
        raise OrderValidationError("I still need a name for the order.")
    if len(name) > MAX_NAME_LEN:
        raise OrderValidationError("That name is too long.")

    phone = normalize_phone(str(payload.get("customer_phone") or ""))
    lines, total = price_items(payload.get("items"), menu_rows)

    return {
        "customer_name": name,
        "customer_phone": phone,
        "items": lines,
        "total_price": total,
        "status": "pending",
        "notes": str(payload.get("notes") or "")[:MAX_NOTE_LEN],
    }


def claimed_total(payload: dict):
    """What the model said the total was, for drift logging only."""
    value = payload.get("total_price")
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None
