from fastapi import APIRouter, UploadFile, File, Request, Depends, HTTPException
from pydantic import BaseModel
from app.database import supabase
from app.agent import (
    get_streaming_response, has_packaging_instructions, extract_order_inventory,
    check_inventory_vs_response, PACKAGING_KEYWORDS,
)
from app.auth import admin_required
from fastapi.responses import StreamingResponse, JSONResponse
from app.main import limiter, MAX_AUDIO_BYTES
from app.tracing import langfuse
from app.redact import redact_phone_numbers
from app.orders import (
    OrderValidationError, build_order, claimed_total, classify_nigerian_phone,
    extract_order_block,
)
from app.history import (
    HistoryError, check_limits, sign_history, strip_fake_notes, verify_history,
)
import json
import os
import io
import re
from datetime import datetime, timezone
from typing import Literal
from openai import OpenAI

def validate_phones_in_message(message: str) -> str:
    """Find phone numbers in message and append an authoritative validation note.

    Uses the same classify_nigerian_phone as order creation, so chat can
    never accept a number that /orders would then reject.
    """
    matches = re.findall(r'\+?\d{7,13}', message)
    if not matches:
        return message
    notes = []
    for m in matches:
        kind, local = classify_nigerian_phone(m)
        if kind == "international":
            notes.append(f"[SYSTEM VALIDATION: '{m}' is a valid Nigerian number in international format (local: {local}). Accept it.]")
        elif kind == "mobile":
            notes.append(f"[SYSTEM VALIDATION: '{m}' = 11 digits → VALID Nigerian mobile number. Accept it.]")
        elif kind == "landline":
            notes.append(f"[SYSTEM VALIDATION: '{m}' is a valid Nigerian landline number. Accept it.]")
        else:
            notes.append(f"[SYSTEM VALIDATION: '{m}' = {len(local)} digits → INVALID Nigerian number. Ask customer to re-enter.]")
    return message + "\n\n" + " ".join(notes)

def get_openai_client():
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set")
    return OpenAI(api_key=key)

router = APIRouter()

CUSTOMER_ERROR_MESSAGE = "Sorry, something went wrong on our side. Please try that again in a moment."

class ChatRequest(BaseModel):
    session_id: str
    message: str
    conversation_history: list = []
    # The server's signature on conversation_history, from the last reply.
    history_sig: str | None = None

def fetch_menu_rows() -> list:
    """Available menu rows straight from the database: the only source of prices."""
    return supabase.table("menu_items").select("*").eq("available", True).execute().data


def group_menu(rows: list, include_id: bool = True) -> dict:
    menu = {}
    for item in rows:
        entry = {
            "name": item["name"],
            "description": item["description"],
            "price": item["price"],
        }
        if include_id:
            entry = {"id": item["id"], **entry}
        menu.setdefault(item["category"], []).append(entry)
    return menu


@router.get("/menu")
def get_menu():
    return {"menu": group_menu(fetch_menu_rows())}

@router.get("/chat/welcome")
def welcome():
    return {"message": "Welcome — I'm Soji. Tell me what you want and how you want it. Or tap something from the menu below to get started."}

@router.post("/chat/transcribe")
@limiter.limit("6/minute")
async def transcribe(request: Request, audio: UploadFile = File(...)):
    content_type = (audio.content_type or "").split(";")[0].strip().lower()
    if not (content_type.startswith("audio/") or content_type == "video/webm"):
        raise HTTPException(status_code=415, detail="Please send an audio recording.")

    # Second size check on the actual bytes, in case Content-Length lied.
    contents = await audio.read(MAX_AUDIO_BYTES + 1)
    if len(contents) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="That voice note is too long. Please keep it under a minute or two.")
    if not contents:
        raise HTTPException(status_code=400, detail="The recording was empty.")

    audio_file = io.BytesIO(contents)
    audio_file.name = audio.filename or "audio.webm"
    try:
        transcript = get_openai_client().audio.transcriptions.create(
            model="whisper-1",
            file=audio_file,
        )
    except Exception as e:
        # Log the detail, show the customer something human.
        print(f"[transcribe failed] {type(e).__name__}: {e}")
        raise HTTPException(status_code=502, detail="Couldn't understand the recording. Please try again or type your order.")
    return {"transcript": transcript.text}

@router.post("/chat")
@limiter.limit("15/minute")
async def chat(request: Request, chat_request: ChatRequest):
    # One trace_id ties every span below to the same story: one customer
    # message in, one reply out, with everything that happened in between.
    trace_id = langfuse.create_trace_id()

    # Checked before anything costs money: no menu fetch, no model call.
    try:
        history = verify_history(chat_request.conversation_history, chat_request.history_sig)
        customer_message = strip_fake_notes(chat_request.message)
        if not customer_message:
            raise HistoryError("Please type a message.")
        check_limits(history, customer_message)
    except HistoryError as e:
        return JSONResponse(status_code=400, content={"detail": str(e)})

    try:
        # --- Span 1: menu fetch ---------------------------------------
        with langfuse.start_as_current_observation(
            trace_context={"trace_id": trace_id},
            name="menu_fetch",
            as_type="span",
            metadata={"session_id": chat_request.session_id, "table": "menu_items"},
        ) as menu_span:
            menu_rows = fetch_menu_rows()
            # Same shape the prompt has always had: no ids, so the system
            # prompt bytes (and any future cache prefix) stay unchanged.
            menu = group_menu(menu_rows, include_id=False)
            menu_span.update(output={"item_count": sum(len(v) for v in menu.values())})

        validated_message = validate_phones_in_message(customer_message)
        messages = history + [
            {"role": "user", "content": validated_message}
        ]

        async def generate():
            full_reply = ""

            try:
                # --- Span 2: the packaging keyword gate -----------------
                # A regex decision, not a model decision — the model never
                # sees this happen. We log it so a missed keyword is
                # findable later instead of invisible.
                with langfuse.start_as_current_observation(
                    trace_context={"trace_id": trace_id},
                    name="packaging_gate",
                    as_type="span",
                ) as gate_span:
                    matched_keyword = next(
                        (kw for kw in PACKAGING_KEYWORDS if kw in customer_message.lower()),
                        None
                    )
                    gate_matched = matched_keyword is not None
                    gate_span.update(output={"matched": gate_matched, "matched_keyword": matched_keyword})
                    # No separate "raw message" event here — it duplicated
                    # what the main_chat_completion generation already
                    # carries as its own input. One canonical copy, not two.

                # --- Span 3 (conditional): inventory_extraction, wired in agent.py ---
                inventory = {}
                if gate_matched:
                    inventory = extract_order_inventory(customer_message, trace_id=trace_id)

                # --- Span 4: the main chat completion --------------------
                # input/output on the generation itself are the canonical
                # copy of what the customer said and what the model replied
                # — this is what a "generation" is for, so no separate
                # events duplicate it. Phone digits are redacted only in
                # what's sent to Langfuse; the real digits still go to
                # Claude (messages, below) and to the customer's own screen.
                with langfuse.start_as_current_observation(
                    trace_context={"trace_id": trace_id},
                    name="main_chat_completion",
                    as_type="generation",
                    model="claude-haiku-4-5-20251001",
                    input=redact_phone_numbers(validated_message),
                ) as chat_gen:
                    first_token_time = None
                    with get_streaming_response(messages, menu) as stream:
                        for text in stream.text_stream:
                            if first_token_time is None:
                                first_token_time = datetime.now(timezone.utc)
                            full_reply += text
                            yield f"data: {json.dumps({'token': text})}\n\n"
                        final = stream.get_final_message()

                    u = final.usage
                    chat_gen.update(
                        output=redact_phone_numbers(full_reply),
                        completion_start_time=first_token_time,
                        usage_details={
                            "input": u.input_tokens,
                            "output": u.output_tokens,
                            # Logged even at zero — see the caching-floor finding.
                            "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
                            "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
                        },
                    )

                # --- Span 5: the Python inventory recount ----------------
                # This is the span that matters most for trust: it's where
                # the server sometimes writes words into the model's own
                # reply that the model never generated.
                if inventory:
                    with langfuse.start_as_current_observation(
                        trace_context={"trace_id": trace_id},
                        name="inventory_recount",
                        as_type="span",
                    ) as recount_span:
                        unassigned = check_inventory_vs_response(inventory, full_reply)
                        if unassigned:
                            items_str = ", ".join(f"{qty}x {item}" for item, qty in unassigned.items())
                            verb = "it doesn't appear" if len(unassigned) == 1 else "they don't appear"
                            pronoun = "that" if len(unassigned) == 1 else "those"
                            correction = (
                                f"\n\nHold on — you ordered {items_str} but {verb} "
                                f"in any package above. Which package should {pronoun} go into?"
                            )
                            recount_span.update(output={"unassigned_found": True, "correction_injected": True})
                            langfuse.create_event(
                                name="correction_text_injected",
                                output=correction,
                                metadata={"note": "written by Python, never generated by the model"},
                            )
                            yield f"data: {json.dumps({'token': correction})}\n\n"
                            full_reply += correction
                        else:
                            recount_span.update(output={"unassigned_found": False, "correction_injected": False})

                # --- Span 6 (conditional): server-side order creation -----
                # The model's ORDER_CONFIRMED block is a REQUEST, not a
                # record. Names are matched to the menu, prices come from
                # the database, the total is recomputed here. The model's
                # own prices and total are discarded (its total is only
                # logged, so arithmetic drift is visible in Langfuse).
                order_event = None
                try:
                    order_payload = extract_order_block(full_reply)
                except OrderValidationError as e:
                    order_payload, order_error = None, str(e)
                else:
                    order_error = None

                if order_payload is not None or order_error:
                    with langfuse.start_as_current_observation(
                        trace_context={"trace_id": trace_id},
                        name="order_creation",
                        as_type="span",
                    ) as order_span:
                        try:
                            if order_error:
                                raise OrderValidationError(order_error)
                            record = build_order(order_payload, menu_rows)
                            inserted = supabase.table("orders").insert(record).execute()
                            model_total = claimed_total(order_payload)
                            order_event = {
                                "order_id": inserted.data[0]["id"],
                                "customer_name": record["customer_name"],
                                "customer_phone": record["customer_phone"],
                                "total_price": record["total_price"],
                                "items": record["items"],
                            }
                            order_span.update(output={
                                "created": True,
                                "server_total": record["total_price"],
                                "model_total": model_total,
                                "total_drift": (record["total_price"] - model_total) if model_total is not None else None,
                            })
                        except OrderValidationError as e:
                            notice = (
                                f"\n\nSorry, I couldn't place that order yet. {e} "
                                "Let's fix that and I'll confirm again."
                            )
                            order_span.update(output={"created": False, "reason": str(e)}, level="WARNING")
                            langfuse.create_event(
                                name="order_rejection_text_injected",
                                output=notice,
                                metadata={"note": "written by Python, never generated by the model"},
                            )
                            yield f"data: {json.dumps({'token': notice})}\n\n"
                            full_reply += notice

                updated_history = messages + [{"role": "assistant", "content": full_reply}]
                if order_event:
                    yield f"data: {json.dumps({'order': order_event})}\n\n"
                yield f"data: {json.dumps({'done': True, 'conversation_history': updated_history, 'history_sig': sign_history(updated_history)})}\n\n"
            except Exception as e:
                # Full detail goes to the server log and the trace; the
                # customer gets a human sentence, never a stack or key name.
                print(f"ERROR in generate: {e}")
                import traceback
                traceback.print_exc()
                langfuse.create_event(name="chat_error", output={"type": type(e).__name__}, level="ERROR")
                yield f"data: {json.dumps({'token': CUSTOMER_ERROR_MESSAGE})}\n\n"
            finally:
                # Flush now rather than waiting on the background batch —
                # so a trace is visible in Langfuse right after one message.
                langfuse.flush()

        return StreamingResponse(generate(), media_type="text/event-stream")
    except Exception as e:
        print(f"ERROR in chat: {e}")
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=503, content={"detail": CUSTOMER_ERROR_MESSAGE})

class OrderRequest(BaseModel):
    """What the cart may send. Any price or total_price field in the body
    is ignored (pydantic drops unknown fields), so an older frontend that
    still sends them keeps working, but cannot set what an order costs."""
    customer_name: str
    customer_phone: str
    items: list
    notes: str = ""


@router.post("/orders")
@limiter.limit("5/minute")
def create_order(request: Request, order: OrderRequest):
    try:
        record = build_order(order.model_dump(), fetch_menu_rows())
    except OrderValidationError as e:
        raise HTTPException(status_code=422, detail=str(e))

    response = supabase.table("orders").insert(record).execute()
    return {
        "message": "Order placed successfully!",
        "order_id": response.data[0]["id"],
        "customer_name": record["customer_name"],
        "customer_phone": record["customer_phone"],
        "total_price": record["total_price"],
        "items": record["items"],
    }

@router.get("/orders", dependencies=[Depends(admin_required)])
def get_orders():
    response = supabase.table("orders").select("*").order("created_at", desc=True).execute()
    return {"orders": response.data}

class OrderStatusUpdate(BaseModel):
    # The three statuses the dashboard offers. Anything else is a 422.
    status: Literal["pending", "confirmed", "fulfilled"]

@router.patch("/orders/{order_id}", dependencies=[Depends(admin_required)])
def update_order_status(order_id: str, update: OrderStatusUpdate):
    response = supabase.table("orders").update({
        "status": update.status
    }).eq("id", order_id).execute()

    if not response.data:
        raise HTTPException(status_code=404, detail="Order not found")
    return {"message": "Order status updated", "status": update.status}