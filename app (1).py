# app.py
import os
import json
import uuid
import time
import base64
import mimetypes
from datetime import datetime
from pathlib import Path
import re
import requests
import gradio as gr
from huggingface_hub import InferenceClient
from typing import Optional
from PIL import Image
from io import BytesIO
try:
    from together import Together
except Exception:
    Together = None

# Load environment from .env if available
try:
    from dotenv import load_dotenv  # optional dependency
    load_dotenv()
except Exception:
    pass

HF_TOKEN = os.environ.get("HF_TOKEN")
TOGETHER_API_KEY = os.environ.get("TOGETHER_API_KEY")
TOGETHER_CHAT_MODEL = os.environ.get("TOGETHER_CHAT_MODEL", "qwen2.5-7b-instruct")
TOGETHER_VLM_MODEL = os.environ.get("TOGETHER_VLM_MODEL", "qwen2.5-vl-7b-instruct")
TOGETHER_IMAGE_MODEL = os.environ.get("TOGETHER_IMAGE_MODEL", "black-forest-labs/FLUX.1-dev")
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-VL-7B-Instruct")
OCR_MODEL_ID = os.environ.get("OCR_MODEL_ID", "microsoft/Florence-2-large")
IMAGE_MODEL_ID = os.environ.get("IMAGE_MODEL_ID", TOGETHER_IMAGE_MODEL)
IMAGE_OUTPUT_DIR = Path(os.environ.get("IMAGE_OUTPUT_DIR", "storage/images"))
IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
BOT_NAME = os.environ.get("BOT_NAME", "CamAI")
PASSCODE = os.environ.get("PASSCODE", "HC117623")  # admin deletion passcode
ACCESS_PASSCODE = os.environ.get("ACCESS_PASSCODE", "67")  # UI access passcode
ACCESS_HINT = os.environ.get("ACCESS_HINT", "Hint: What comes after 5 and before 8?")
BING_VISUAL_SEARCH_KEY = os.environ.get("BING_VISUAL_SEARCH_KEY")
BING_VISUAL_SEARCH_ENDPOINT = os.environ.get("BING_VISUAL_SEARCH_ENDPOINT", "https://api.bing.microsoft.com/v7.0/images/visualsearch")

BASE_DIR = Path(os.environ.get("CHAT_STORAGE_DIR", "storage")) / "conversations"
BASE_DIR.mkdir(parents=True, exist_ok=True)

DEFAULT_SYSTEM_MESSAGE = "You are a helpful assistant named CamAI. When an image includes a person, you may attempt to identify public figure(s). Provide a confidence estimate and include sources/URLs for any identification. If uncertain, list the top 3 candidates with links. Do not identify private individuals."
DEFAULT_PARAMS = {"max_tokens": 512, "temperature": 0.7, "top_p": 0.95, "model_id": MODEL_ID, "ocr_model_id": OCR_MODEL_ID, "profanity_enabled": True, "reverse_lookup": True, "image_model_id": IMAGE_MODEL_ID, "image_steps": 28, "image_cfg": 1.0}

# ----- Simple per-device rate limiting -----
# Allow up to RATE_LIMIT_PER_MIN messages per minute per device
# and enforce a minimal interval between sends
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", 10))
MIN_INTERVAL_SEC = float(os.environ.get("MIN_INTERVAL_SEC", 1.5))
_device_rates: dict[str, list[float]] = {}
_last_send_time: dict[str, float] = {}

def _rate_limit_check(device_id: str) -> tuple[bool, str]:
    now = time.time()
    # minimal interval
    last = _last_send_time.get(device_id, 0.0)
    if now - last < MIN_INTERVAL_SEC:
        wait = max(0.0, MIN_INTERVAL_SEC - (now - last))
        return False, f"You're sending too fast. Please wait {wait:.1f}s."
    # sliding 60s window
    arr = _device_rates.get(device_id, [])
    arr = [t for t in arr if now - t < 60.0]
    if len(arr) >= RATE_LIMIT_PER_MIN:
        return False, "Rate limit reached. Please wait a bit before sending more messages."
    arr.append(now)
    _device_rates[device_id] = arr
    _last_send_time[device_id] = now
    return True, ""

client = InferenceClient(token=HF_TOKEN, model=MODEL_ID) if HF_TOKEN else None
try:
    ocr_client = InferenceClient(token=HF_TOKEN, model=OCR_MODEL_ID) if HF_TOKEN else None
    image_client = InferenceClient(token=HF_TOKEN, model=IMAGE_MODEL_ID) if HF_TOKEN else None
except Exception:
    ocr_client = None
    image_client = None

# Together client (optional)
together_client = None
if os.environ.get("TOGETHER_API_KEY") and Together is not None:
    try:
        together_client = Together(api_key=os.environ.get("TOGETHER_API_KEY"))
    except Exception:
        together_client = None

# ----- Profanity filtering -----
# Simple list-based profanity filtering. Extend as needed.
PROFANITY_WORDS = [
    "fuck", "shit", "bitch", "asshole", "bastard", "dick", "pussy", "cunt",
    "faggot", "slut", "whore", "nigger", "retard", "motherfucker", "cock",
    "twat", "bollocks", "wanker", "prick"
]
_PROFANITY_RE = re.compile(r"\b(" + "|".join(re.escape(w) for w in PROFANITY_WORDS) + r")\b", re.IGNORECASE)

def _mask_match(m: re.Match) -> str:
    """Mask a matched profane word, keeping first/last chars if length > 2."""
    w = m.group(0)
    if len(w) <= 2:
        return "*" * len(w)
    return w[0] + "*" * (len(w) - 2) + w[-1]

def censor_profanity(text: str) -> str:
    """Return text with profane words masked with asterisks."""
    if not text:
        return text
    return _PROFANITY_RE.sub(_mask_match, text)

def encode_image_to_data_url(path: str) -> str:
    """Return a data URL (data:mime;base64,...) for an image filepath."""
    if not path:
        return ""
    mime, _ = mimetypes.guess_type(path)
    if not mime:
        mime = "image/png"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    return f"data:{mime};base64,{b64}"


def save_pil_image(img: Image.Image, prefix: str = "gen") -> str:
    """Save a PIL image to IMAGE_OUTPUT_DIR and return the file path."""
    IMAGE_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fname = f"{prefix}-{datetime.utcnow().strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}.png"
    path = IMAGE_OUTPUT_DIR / fname
    try:
        img.save(str(path))
    except Exception:
        # Fallback to RGB
        img.convert("RGB").save(str(path))
    return str(path)


def generate_image_file(prompt: str, steps: int = 28, cfg: float = 1.0, init_image_path: Optional[str] = None, strength: float = 0.7) -> tuple[bool, str]:
    """Generate an image via Together (preferred) or HF. Returns (ok, path_or_error)."""
    if not prompt or prompt.strip() == "":
        return False, f"{BOT_NAME}: Please provide a prompt."

    # 1) Prefer Together if configured
    if together_client is not None and TOGETHER_API_KEY:
        try:
            # Together images.generate returns base64 or URL depending on provider; request base64 to save locally.
            init_bytes_b64 = None
            if init_image_path:
                with open(init_image_path, "rb") as f:
                    init_bytes_b64 = base64.b64encode(f.read()).decode("utf-8")
            resp = together_client.images.generate(
                model=os.environ.get("TOGETHER_IMAGE_MODEL", TOGETHER_IMAGE_MODEL),
                prompt=prompt,
                width=1024,
                height=1024,
                steps=int(steps),
                guidance=float(cfg),
                image=init_bytes_b64 if init_bytes_b64 else None,
                strength=float(strength) if init_bytes_b64 else None,
                response_format="b64_json",
            )
            # Expect data[0].b64_json
            data = getattr(resp, "data", None) or resp.get("data", [])
            if not data:
                raise RuntimeError("No image data returned")
            b64 = data[0].get("b64_json") or data[0].get("b64")
            if not b64:
                # If URL was returned, fetch it
                url = data[0].get("url")
                if not url:
                    raise RuntimeError("No base64 or URL provided by Together")
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                img = Image.open(BytesIO(r.content))
            else:
                img_bytes = base64.b64decode(b64)
                img = Image.open(BytesIO(img_bytes))
            return True, save_pil_image(img)
        except Exception as e:
            return False, f"{BOT_NAME}: Image generation failed (Together): {e}"

    # 2) Fallback to HF if available
    if not HF_TOKEN or image_client is None:
        return False, f"{BOT_NAME}: Image generation not configured (set TOGETHER_API_KEY or HF_TOKEN)."
    try:
        if init_image_path:
            fn = getattr(image_client, "image_to_image", None)
            if callable(fn):
                with open(init_image_path, "rb") as f:
                    base_img = f.read()
                img = fn(
                    image=base_img,
                    prompt=prompt,
                    strength=float(strength),
                    guidance_scale=float(cfg),
                    num_inference_steps=int(steps),
                )
            else:
                img = image_client.text_to_image(prompt, guidance_scale=float(cfg), num_inference_steps=int(steps))
        else:
            img = image_client.text_to_image(prompt, guidance_scale=float(cfg), num_inference_steps=int(steps))
        return True, save_pil_image(img)
    except Exception as e:
        return False, f"{BOT_NAME}: Image generation failed (HF): {e}"


def ocr_extract_text(image_path: str, ocr_model_id: Optional[str] = None) -> str:
    """Run OCR model to extract text from an image. Returns empty string on failure.

    If ocr_model_id is provided and HF_TOKEN is set, a temporary client is created
    for that model; otherwise the global ocr_client is used.
    """
    if not image_path:
        return ""
    tmp_client = None
    if ocr_model_id and HF_TOKEN:
        try:
            tmp_client = InferenceClient(token=HF_TOKEN, model=ocr_model_id)
        except Exception:
            tmp_client = None
    active_client = tmp_client or ocr_client
    if not active_client:
        return ""
    try:
        with open(image_path, "rb") as f:
            img_bytes = f.read()
        result = active_client.image_to_text(img_bytes, max_new_tokens=2048)
        if isinstance(result, dict):
            text = result.get("generated_text") or result.get("text") or ""
        elif isinstance(result, list) and result and isinstance(result[0], dict):
            text = result[0].get("generated_text") or result[0].get("text") or ""
        else:
            text = str(result)
        return text.strip()
    except Exception:
        return ""


def reverse_image_search_person(image_path: str) -> str:
    """Use Bing Visual Search to identify a public figure from an image, if possible.
    Returns a short string with best-guess name + source link, or empty string on failure.
    Requires BING_VISUAL_SEARCH_KEY env var.
    """
    if not image_path or not BING_VISUAL_SEARCH_KEY:
        return ""
    try:
        headers = {"Ocp-Apim-Subscription-Key": BING_VISUAL_SEARCH_KEY}
        files = {"image": (os.path.basename(image_path), open(image_path, "rb"), "application/octet-stream")}
        resp = requests.post(BING_VISUAL_SEARCH_ENDPOINT, headers=headers, files=files, timeout=15)
        if resp.status_code != 200:
            return ""
        data = resp.json()
        # Heuristic: look for entities/celebrity or relatedSearches
        name = ""
        url = ""
        tags = (data or {}).get("tags") or []
        for t in tags:
            actions = t.get("actions") or []
            for a in actions:
                if a.get("actionType") in ("VisualEntityRecognition", "PagesIncluding"):
                    # Try entities first
                    ent = (a.get("data") or {}).get("value") or []
                    if ent and isinstance(ent, list):
                        v0 = ent[0]
                        name = v0.get("name") or name
                        url = v0.get("webSearchUrl") or url
                        if name:
                            break
                if a.get("actionType") == "RelatedSearches":
                    rs = (a.get("data") or {}).get("value") or []
                    if rs and isinstance(rs, list):
                        name = name or rs[0].get("displayText")
                        url = url or rs[0].get("webSearchUrl")
            if name:
                break
        if name:
            return f"Possible match: {name}{(' — ' + url) if url else ''}"
        return ""
    except Exception:
        return ""

def _now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"

def _device_dir(device_id: str) -> Path:
    if not device_id or device_id.strip() == "":
        device_id = "anon"  # never empty; avoids dumping into root
    d = BASE_DIR / device_id
    d.mkdir(parents=True, exist_ok=True)
    return d

def _conv_path(conv_id: str, device_id: str) -> Path:
    return _device_dir(device_id) / f"{conv_id}.json"

def _load_conv(conv_id: str, device_id: str) -> dict:
    p = _conv_path(conv_id, device_id)
    if not p.exists():
        raise FileNotFoundError(f"Conversation {conv_id} not found for device {device_id}")
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)

def _save_conv(conv: dict, device_id: str) -> None:
    conv["updated_at"] = _now_iso()
    with _conv_path(conv["id"], device_id).open("w", encoding="utf-8") as f:
        json.dump(conv, f, ensure_ascii=False, indent=2)

def _list_convs_meta(device_id: str) -> list:
    items = []
    for p in _device_dir(device_id).glob("*.json"):
        try:
            with p.open("r", encoding="utf-8") as f:
                data = json.load(f)
            items.append({
                "id": data.get("id", p.stem),
                "title": data.get("title", "New Chat"),
                "updated_at": data.get("updated_at", "1970-01-01T00:00:00Z"),
            })
        except Exception:
            continue
    items.sort(key=lambda x: x["updated_at"], reverse=True)
    return items

def _create_conv(device_id: str, title: str = "New Chat") -> dict:
    conv = {
        "id": str(uuid.uuid4()),
        "title": title,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
        "system_message": DEFAULT_SYSTEM_MESSAGE,
        "params": DEFAULT_PARAMS.copy(),
        "messages": [],
        "device_id": device_id,
    }
    _save_conv(conv, device_id)
    return conv

def _ensure_at_least_one_conv(device_id: str) -> dict:
    items = _list_convs_meta(device_id)
    if not items:
        return _create_conv(device_id)
    return _load_conv(items[0]["id"], device_id)

def _derive_title_from_first_user_message(text: str) -> str:
    t = (text or "").strip().splitlines()[0]
    return (t[:40] + "...") if len(t) > 40 else (t or "New Chat")

# ----- Gradio handlers -----

def init_app(device_id: str, already_inited: bool):
    # Guard: do not re-init if front-end mounts twice
    if already_inited:
        items = _list_convs_meta(device_id)
        choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
        selected_label = choices[0] if choices else None
        return (gr.update(choices=choices, value=selected_label),
                [], DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                DEFAULT_PARAMS["model_id"], DEFAULT_PARAMS["ocr_model_id"], DEFAULT_PARAMS["profanity_enabled"], DEFAULT_PARAMS["reverse_lookup"],
                None, [], True)

    conv = _ensure_at_least_one_conv(device_id)
    items = _list_convs_meta(device_id)
    choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
    choice_map = {f'{it["title"]} ({it["id"][:8]})': it["id"] for it in items}
    selected_label = choices[0] if choices else None
    selected_id = choice_map.get(selected_label)

    chatbot_messages = conv.get("messages", [])
    system_msg = conv.get("system_message", DEFAULT_SYSTEM_MESSAGE)
    params = conv.get("params", DEFAULT_PARAMS)

    return (gr.update(choices=choices, value=selected_label),
            chatbot_messages, system_msg,
            params.get("max_tokens", DEFAULT_PARAMS["max_tokens"]),
            params.get("temperature", DEFAULT_PARAMS["temperature"]),
            params.get("top_p", DEFAULT_PARAMS["top_p"]),
            params.get("model_id", DEFAULT_PARAMS["model_id"]),
            params.get("ocr_model_id", DEFAULT_PARAMS["ocr_model_id"]),
            params.get("profanity_enabled", DEFAULT_PARAMS["profanity_enabled"]),
            params.get("reverse_lookup", DEFAULT_PARAMS["reverse_lookup"]),
            selected_id, chatbot_messages, True)

def new_chat(device_id, current_conv_id, messages_state):
    # Simple debounce to avoid multiple creations from rapid/double clicks
    lock = _device_dir(device_id) / ".new_chat.lock"
    now = time.time()
    try:
        last = float(lock.read_text())
    except Exception:
        last = 0.0
    if now - last < 0.75:
        # Return current state without creating a new one
        items = _list_convs_meta(device_id)
        choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
        selected_label = next(iter(choices), None)
        return (gr.update(choices=choices, value=selected_label), [], DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                current_conv_id, messages_state, gr.update(interactive=True))
    lock.write_text(str(now))

    conv = _create_conv(device_id)
    items = _list_convs_meta(device_id)
    choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
    selected_label = f'{conv["title"]} ({conv["id"][:8]})'

    return (gr.update(choices=choices, value=selected_label), [],
            conv["system_message"], DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
            conv["id"], [], gr.update(interactive=True))

def select_conv(selected_label, device_id, current_conv_id, messages_state):
    if not selected_label:
        return (gr.update(), messages_state, DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                DEFAULT_PARAMS["model_id"], DEFAULT_PARAMS["ocr_model_id"], DEFAULT_PARAMS["profanity_enabled"], DEFAULT_PARAMS["reverse_lookup"],
                current_conv_id, messages_state)

    items = _list_convs_meta(device_id)
    label_to_id = {f'{it["title"]} ({it["id"][:8]})': it["id"] for it in items}
    conv_id = label_to_id.get(selected_label)
    if not conv_id:
        return (gr.update(), messages_state, DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                DEFAULT_PARAMS["model_id"], DEFAULT_PARAMS["ocr_model_id"], DEFAULT_PARAMS["profanity_enabled"], DEFAULT_PARAMS["reverse_lookup"],
                current_conv_id, messages_state)

    conv = _load_conv(conv_id, device_id)
    chatbot_messages = conv.get("messages", [])
    system_msg = conv.get("system_message", DEFAULT_SYSTEM_MESSAGE)
    params = conv.get("params", DEFAULT_PARAMS)

    return (gr.update(value=selected_label), chatbot_messages, system_msg,
            params.get("max_tokens", DEFAULT_PARAMS["max_tokens"]),
            params.get("temperature", DEFAULT_PARAMS["temperature"]),
            params.get("top_p", DEFAULT_PARAMS["top_p"]),
            params.get("model_id", DEFAULT_PARAMS["model_id"]),
            params.get("ocr_model_id", DEFAULT_PARAMS["ocr_model_id"]),
            params.get("profanity_enabled", DEFAULT_PARAMS["profanity_enabled"]),
            params.get("reverse_lookup", DEFAULT_PARAMS["reverse_lookup"]),
            conv_id, chatbot_messages)


def delete_conv(passcode, device_id, current_conv_id, messages_state):
    """Delete the currently selected conversation if passcode matches.

    Returns same outputs shape as select_conv:
    - conv_list (with updated choices and selected value)
    - chatbot messages
    - system message
    - max_tokens
    - temperature
    - top_p
    - current_conv_id
    - messages_state
    """
    # Validate passcode
    if passcode != PASSCODE:
        # No changes on incorrect passcode
        return (gr.update(), messages_state, DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                current_conv_id, messages_state)

    if not current_conv_id:
        # Nothing selected; just refresh list
        items = _list_convs_meta(device_id)
        choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
        return (gr.update(choices=choices), messages_state, DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                current_conv_id, messages_state)

    # Delete the file
    try:
        p = _conv_path(current_conv_id, device_id)
        if p.exists():
            p.unlink()
    except Exception:
        # On failure, keep state unchanged
        return (gr.update(), messages_state, DEFAULT_SYSTEM_MESSAGE,
                DEFAULT_PARAMS["max_tokens"], DEFAULT_PARAMS["temperature"], DEFAULT_PARAMS["top_p"],
                current_conv_id, messages_state)

    # After deletion, choose next available convo or create a new one
    items = _list_convs_meta(device_id)
    if not items:
        conv = _create_conv(device_id)
        items = _list_convs_meta(device_id)

    choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
    label_to_id = {f'{it["title"]} ({it["id"][:8]})': it["id"] for it in items}
    selected_label = choices[0] if choices else None
    new_conv_id = label_to_id.get(selected_label) if selected_label else None

    if new_conv_id:
        conv = _load_conv(new_conv_id, device_id)
        chatbot_messages = conv.get("messages", [])
        system_msg = conv.get("system_message", DEFAULT_SYSTEM_MESSAGE)
        params = conv.get("params", DEFAULT_PARAMS)
        return (
            gr.update(choices=choices, value=selected_label),
            chatbot_messages,
            system_msg,
            params.get("max_tokens", DEFAULT_PARAMS["max_tokens"]),
            params.get("temperature", DEFAULT_PARAMS["temperature"]),
            params.get("top_p", DEFAULT_PARAMS["top_p"]),
            new_conv_id,
            chatbot_messages,
        )

    # Fallback: no selection
    return (
        gr.update(choices=choices, value=None),
        [],
        DEFAULT_SYSTEM_MESSAGE,
        DEFAULT_PARAMS["max_tokens"],
        DEFAULT_PARAMS["temperature"],
        DEFAULT_PARAMS["top_p"],
        None,
        [],
    )

def save_settings(system_message, max_tokens, temperature, top_p, model_id, ocr_model_id, profanity_enabled, reverse_lookup, device_id, current_conv_id, messages_state, image_model_id=None, image_steps=None, image_cfg=None):
    if not current_conv_id:
        return
    conv = _load_conv(current_conv_id, device_id)
    conv["system_message"] = system_message
    conv["params"] = {
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
        "top_p": float(top_p),
        "model_id": (model_id or MODEL_ID),
        "ocr_model_id": (ocr_model_id or OCR_MODEL_ID),
        "profanity_enabled": bool(profanity_enabled),
        "reverse_lookup": bool(reverse_lookup),
        "image_model_id": (image_model_id or IMAGE_MODEL_ID),
        "image_steps": int(image_steps or DEFAULT_PARAMS.get("image_steps", 28)),
        "image_cfg": float(image_cfg or DEFAULT_PARAMS.get("image_cfg", 1.0)),
    }
    _save_conv(conv, device_id)

def send_message(user_message, image_path, system_message, max_tokens, temperature, top_p, device_id, current_conv_id, messages_state, infinite_mode):
    """Stream a response, optionally continuing indefinitely until stopped.

    If infinite_mode is True, we repeatedly request more tokens in chunks,
    updating the last assistant message until the user presses Stop.
    """
    if (not user_message or user_message.strip() == "") and not image_path:
        yield (messages_state, messages_state, gr.update())
        return

    # Rate limiting
    ok_rate, msg_rate = _rate_limit_check(device_id or "anon")
    if not ok_rate:
        warn = f"{BOT_NAME}: {msg_rate}"
        new_messages = messages_state + [
            {"role": "user", "content": (user_message or "")},
            {"role": "assistant", "content": warn},
        ]
        yield (new_messages, new_messages, gr.update())
        return

    # Profanity filter toggle
    use_profanity = True
    try:
        if current_conv_id:
            conv_tmp = _load_conv(current_conv_id, device_id)
            use_profanity = conv_tmp.get("params", {}).get("profanity_enabled", True)
    except Exception:
        pass

    clean_user = censor_profanity(user_message or "") if use_profanity else (user_message or "")
    lower_msg = clean_user.lower()
    has_image = bool(image_path)
    image_data_url = encode_image_to_data_url(image_path) if has_image else ""
    if clean_user and ("your name" in lower_msg or "who are you" in lower_msg) and not has_image:
        assistant_text = f"{BOT_NAME}: I am {BOT_NAME}!"
        new_messages = messages_state + [
            {"role": "user", "content": clean_user},
            {"role": "assistant", "content": assistant_text},
        ]
        if current_conv_id:
            conv = _load_conv(current_conv_id, device_id)
            conv["messages"] = new_messages
            _save_conv(conv, device_id)
        yield (new_messages, new_messages, gr.update())
        return

    # Natural-language image generation triggers
    trigger_phrases = [
        "make an image", "generate an image", "create an image", "make a picture",
        "create a picture", "generate a picture", "make a photo", "create a photo",
        "draw me", "draw a", "draw an", "sketch", "paint",
        "image of", "picture of", "photo of"
    ]
    wants_image = any(tp in lower_msg for tp in trigger_phrases)
    if wants_image:
        # Read active image params from current conversation
        steps = DEFAULT_PARAMS.get("image_steps", 28)
        cfg = DEFAULT_PARAMS.get("image_cfg", 1.0)
        model_id = IMAGE_MODEL_ID
        try:
            if current_conv_id:
                conv_cfg = _load_conv(current_conv_id, device_id)
                p = conv_cfg.get("params", {})
                steps = int(p.get("image_steps", steps))
                cfg = float(p.get("image_cfg", cfg))
                model_id = p.get("image_model_id", model_id)
        except Exception:
            pass

        # Ensure image client matches selected model
        global image_client
        if HF_TOKEN and model_id and (getattr(image_client, "model", None) != model_id):
            try:
                image_client = InferenceClient(token=HF_TOKEN, model=model_id)
            except Exception:
                err = f"{BOT_NAME}: Failed to init image model."
                new_messages = messages_state + [
                    {"role": "user", "content": clean_user},
                    {"role": "assistant", "content": err},
                ]
                if current_conv_id:
                    conv = _ensure_at_least_one_conv(device_id)
                    conv = _load_conv(current_conv_id or conv["id"], device_id)
                    conv["messages"] = new_messages
                    _save_conv(conv, device_id)
                yield (new_messages, new_messages, gr.update())
                return

        # Try to extract a cleaner prompt from the user's instruction
        prompt_text = clean_user or ""
        try:
            patterns = [
                r"^(?:please\s+)?(?:make|generate|create)\s+(?:an?\s+)?(?:image|picture|photo|art|drawing)\s+of\s+",
                r"^(?:please\s+)?(?:make|generate|create)\s+(?:an?\s+)?(?:image|picture|photo|art|drawing)\s*",
                r"^(?:please\s+)?(?:draw|sketch|paint)\s+(?:me\s+)?",
                r"^(?:an?\s+)?(?:image|picture|photo)\s+of\s+",
            ]
            desc = prompt_text
            for pat in patterns:
                desc = re.sub(pat, "", desc, flags=re.IGNORECASE).strip()
            prompt_text = desc or prompt_text
        except Exception:
            pass

        ok, val = generate_image_file(prompt_text or "", steps=steps, cfg=cfg, init_image_path=image_path or None)
        if not ok:
            new_messages = messages_state + [
                {"role": "user", "content": clean_user},
                {"role": "assistant", "content": val},
            ]
            if current_conv_id:
                conv = _ensure_at_least_one_conv(device_id)
                conv = _load_conv(current_conv_id or conv["id"], device_id)
                conv["messages"] = new_messages
                _save_conv(conv, device_id)
            yield (new_messages, new_messages, gr.update())
            return

        # Success: add generated image to chat
        msg_user = {"role": "user", "content": clean_user or "Generate an image"}
        msg = {"role": "assistant", "content": f"{BOT_NAME}: Generated image below."}
        data_url = encode_image_to_data_url(val)
        img_msg = {"role": "assistant", "content": f"![]({data_url})"}
        try:
            conv = _ensure_at_least_one_conv(device_id)
            conv = _load_conv(current_conv_id or conv["id"], device_id)
            conv["messages"] = conv.get("messages", []) + [msg_user, msg, img_msg]
            _save_conv(conv, device_id)
            updated = conv["messages"]
        except Exception:
            updated = messages_state + [msg_user, msg, img_msg]

        # Optionally refresh sidebar selection like the normal path
        if current_conv_id:
            items = _list_convs_meta(device_id)
            choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
            selected_label = next((f'{it["title"]} ({it["id"][:8]})' for it in items if it["id"] == current_conv_id), None)
            yield (updated, updated, gr.update(choices=choices, value=selected_label))
        else:
            yield (updated, updated, gr.update())
        return

    # Resolve per-conversation params (model choices and toggles)
    active_model_id = MODEL_ID
    active_ocr_id = OCR_MODEL_ID
    active_image_id = IMAGE_MODEL_ID
    active_image_steps = DEFAULT_PARAMS.get("image_steps", 28)
    active_image_cfg = DEFAULT_PARAMS.get("image_cfg", 1.0)
    reverse_lookup_enabled = True
    if current_conv_id:
        try:
            conv_tmp = _load_conv(current_conv_id, device_id)
            p = conv_tmp.get("params", {})
            active_model_id = p.get("model_id", MODEL_ID)
            active_ocr_id = p.get("ocr_model_id", OCR_MODEL_ID)
            active_image_id = p.get("image_model_id", IMAGE_MODEL_ID)
            active_image_steps = int(p.get("image_steps", DEFAULT_PARAMS.get("image_steps", 28)))
            active_image_cfg = float(p.get("image_cfg", DEFAULT_PARAMS.get("image_cfg", 1.0)))
            reverse_lookup_enabled = p.get("reverse_lookup", True)
        except Exception:
            pass

    # Create a client for the selected chat model if needed
    active_client = None
    if HF_TOKEN:
        try:
            if active_model_id == MODEL_ID and client is not None:
                active_client = client
            else:
                active_client = InferenceClient(token=HF_TOKEN, model=active_model_id)
        except Exception:
            active_client = None

    # If neither Together nor HF chat is configured, bail out
    together_ok = together_client is not None and TOGETHER_API_KEY
    hf_ok = HF_TOKEN and active_client is not None
    if not together_ok and not hf_ok:
        assistant_text = f"{BOT_NAME}: Server configuration error: no chat provider configured (set TOGETHER_API_KEY or HF_TOKEN)."
        new_messages = messages_state + [
            {"role": "user", "content": clean_user},
            {"role": "assistant", "content": assistant_text},
        ]
        if current_conv_id:
            conv = _load_conv(current_conv_id, device_id)
            conv["messages"] = new_messages
            _save_conv(conv, device_id)
        yield (new_messages, new_messages, gr.update())
        return

    # Append user and placeholder assistant
    user_content = (f"{clean_user}\n\n[Image attached]" if clean_user else "Describe this image in detail and answer any questions implied.") if has_image else (clean_user or "")
    new_messages = messages_state + [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": f"{BOT_NAME}: "},
    ]
    if current_conv_id:
        conv = _load_conv(current_conv_id, device_id)
        conv["messages"] = new_messages
        if conv.get("title", "New Chat") == "New Chat" and len(new_messages) <= 2:
            conv["title"] = _derive_title_from_first_user_message(clean_user)
        conv["system_message"] = system_message
        conv["params"] = {
            "max_tokens": int(max_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "model_id": active_model_id,
            "ocr_model_id": active_ocr_id,
            "profanity_enabled": use_profanity,
            "reverse_lookup": reverse_lookup_enabled,
            "image_model_id": active_image_id,
            "image_steps": int(active_image_steps),
            "image_cfg": float(active_image_cfg),
        }
        _save_conv(conv, device_id)

    # Show the placeholder immediately
    yield (new_messages, new_messages, gr.update())

    response_accum = ""

    def stream_once(messages):
        nonlocal response_accum
        try:
            # Prefer Together if available
            if together_ok:
                model = TOGETHER_VLM_MODEL if has_image else TOGETHER_CHAT_MODEL
                stream = together_client.chat.completions.create(
                    model=model,
                    messages=messages,
                    max_tokens=int(max_tokens),
                    temperature=float(temperature),
                    top_p=float(top_p),
                    stream=True,
                )
                for event in stream:
                    token = ""
                    try:
                        choices = getattr(event, "choices", None) or event.get("choices", [])
                        if choices:
                            delta = choices[0].get("delta") if isinstance(choices[0], dict) else getattr(choices[0], "delta", None)
                            if delta:
                                token = delta.get("content") if isinstance(delta, dict) else getattr(delta, "content", None) or ""
                            else:
                                # Some SDKs put text directly on choices[0].message.content
                                msg = choices[0].get("message") if isinstance(choices[0], dict) else getattr(choices[0], "message", None)
                                if msg:
                                    token = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None) or ""
                    except Exception:
                        token = ""
                    if token:
                        response_accum += token
                        new_messages[-1]["content"] = f"{BOT_NAME}: {censor_profanity(response_accum) if use_profanity else response_accum}"
                        yield (new_messages, new_messages, gr.update())
                return True
            # Fallback to HF
            for event in active_client.chat_completion(
                messages,
                max_tokens=int(max_tokens),
                stream=True,
                temperature=float(temperature),
                top_p=float(top_p),
            ):
                choices = getattr(event, "choices", None) or event.get("choices", [])
                token = ""
                if len(choices):
                    delta = choices[0].get("delta") if isinstance(choices[0], dict) else getattr(choices[0], "delta", None)
                    if delta:
                        token = delta.get("content") if isinstance(delta, dict) else getattr(delta, "content", None) or ""
                if token:
                    response_accum += token
                    new_messages[-1]["content"] = f"{BOT_NAME}: {censor_profanity(response_accum) if use_profanity else response_accum}"
                    yield (new_messages, new_messages, gr.update())
        except Exception as e:
            new_messages[-1]["content"] = f"{BOT_NAME}: [Error while generating response: {e}]"
            yield (new_messages, new_messages, gr.update())
            return False
        return True

    # Initial generation using the user's message
    # Build base messages; include image if provided using multi-part content
    user_message_block = {"role": "user", "content": []}
    if has_image and image_data_url:
        # First, OCR pass
        ocr_text = ocr_extract_text(image_path, active_ocr_id)
        # Compose a well-structured instruction for the VLM
        prompt_parts = []
        if user_content:
            prompt_parts.append(user_content)
        # Encourage identification of public figures with sources/confidence
        prompt_parts.append(
            "If a person appears in the image, attempt to identify likely public figure(s). "
            "Provide 1-3 candidates with confidence estimates and include sources/URLs. "
            "If uncertain, explain why and still provide best candidates."
        )
        if ocr_text:
            prompt_parts.append("OCR transcription from image (may contain errors):\n" + ocr_text)
        prompt_parts.append("Verify visible text against the image, correct any OCR mistakes, then answer clearly with steps.")
        combined_text = "\n\n".join(p for p in prompt_parts if p)

        # Always attempt reverse image search when allowed and a key is configured
        rev = ""
        if reverse_lookup_enabled and BING_VISUAL_SEARCH_KEY:
            rev = reverse_image_search_person(image_path)
            if rev:
                combined_text += f"\n\nReverse image lookup hint: {rev}"

        user_message_block["content"].append({"type": "text", "text": combined_text})
        user_message_block["content"].append({"type": "image_url", "image_url": {"url": image_data_url}})
    else:
        user_message_block = {"role": "user", "content": user_content}

    base_messages = (
        [{"role": "system", "content": system_message}] +
        new_messages[:-1] +
        [user_message_block]
    )
    ok = True
    for out in stream_once(base_messages):
        yield out
        ok = True  # if we got here, we streamed at least something

    # If nothing streamed and we had an image, try a fallback format (markdown image)
    if not response_accum and has_image and image_data_url:
        new_messages[-1]["content"] = f"{BOT_NAME}: Trying an alternate image format..."
        yield (new_messages, new_messages, gr.update())
        alt_user = f"{user_content}\n\n![]({image_data_url})"
        alt_messages = (
            [{"role": "system", "content": system_message}] +
            new_messages[:-1] +
            [{"role": "user", "content": alt_user}]
        )
        for out in stream_once(alt_messages):
            yield out

    # Persist after each chunk
    if current_conv_id:
        conv = _load_conv(current_conv_id, device_id)
        conv["messages"] = new_messages
        _save_conv(conv, device_id)

    # If infinite mode is enabled, keep asking for continuation chunks
    if infinite_mode:
        while True:
            # Ask the model to continue without adding visible user messages
            cont_messages = (
                [{"role": "system", "content": system_message}] +
                new_messages +
                [{"role": "user", "content": "CONTINUE"}]
            )
            for out in stream_once(cont_messages):
                yield out
                ok = True
            if current_conv_id:
                conv = _load_conv(current_conv_id, device_id)
                conv["messages"] = new_messages
                _save_conv(conv, device_id)
            # Loop continues indefinitely; user can press Stop to cancel

    # Final UI refresh for sidebar label selection
    if current_conv_id:
        items = _list_convs_meta(device_id)
        choices = [f'{it["title"]} ({it["id"][:8]})' for it in items]
        selected_label = next((f'{it["title"]} ({it["id"][:8]})' for it in items if it["id"] == current_conv_id), None)
        yield (new_messages, new_messages, gr.update(choices=choices, value=selected_label))
    else:
        yield (new_messages, new_messages, gr.update())

# ----- UI -----

def check_access(code):
    ok = str(code).strip() == ACCESS_PASSCODE
    if ok:
        return gr.update(visible=False), gr.update(visible=True), ""
    else:
        return gr.update(visible=True), gr.update(visible=False), ""

with gr.Blocks() as demo:
    gr.Markdown(f"## {BOT_NAME}")
    gen_preview = gr.Image(label="Last generated image", visible=False)  # updated on generation

    device_id_state = gr.State("")      # set via JS
    init_done_state = gr.State(False)   # guard
    current_conv_id = gr.State(None)
    messages_state = gr.State([])
    image_state = gr.State("")

    # Access gate
    with gr.Group(visible=True) as gate_box:
        gr.Markdown(f"### Access Required\n{ACCESS_HINT}")
        access_tb = gr.Textbox(label="Enter passcode", placeholder="Enter passcode", type="password")
        access_btn = gr.Button("Enter")

    # Main app UI (hidden until access granted)
    with gr.Group(visible=False) as app_box:
        with gr.Row():
            with gr.Column(scale=1, min_width=260):
                gr.Markdown("#### History")
                new_chat_btn = gr.Button("New Chat", variant="primary")
                conv_list = gr.Radio(label="Conversations", choices=[], value=None, interactive=True)
                passcode_tb = gr.Textbox(label="Admin passcode", placeholder="Enter passcode", type="password")
                delete_btn = gr.Button("Delete Selected Chat", variant="secondary")
            with gr.Column(scale=4):
                chatbot = gr.Chatbot(type="messages", label=BOT_NAME, height=520)
                with gr.Accordion("Settings", open=False):
                    system_msg_tb = gr.Textbox(value=DEFAULT_SYSTEM_MESSAGE, label="System message")
                    max_tokens_sl = gr.Slider(minimum=1, maximum=2048, value=DEFAULT_PARAMS["max_tokens"], step=1, label="Max new tokens")
                    temperature_sl = gr.Slider(minimum=0.1, maximum=4.0, value=DEFAULT_PARAMS["temperature"], step=0.1, label="Temperature")
                    top_p_sl = gr.Slider(minimum=0.1, maximum=1.0, value=DEFAULT_PARAMS["top_p"], step=0.05, label="Top-p (nucleus sampling)")
                    model_dd = gr.Dropdown(choices=[], value=DEFAULT_PARAMS["model_id"], allow_custom_value=True, label="Chat model")
                    ocr_model_dd = gr.Dropdown(choices=[], value=DEFAULT_PARAMS["ocr_model_id"], allow_custom_value=True, label="OCR model")
                    profanity_cb = gr.Checkbox(value=DEFAULT_PARAMS["profanity_enabled"], label="Profanity filter")
                    reverse_lookup_cb = gr.Checkbox(value=DEFAULT_PARAMS["reverse_lookup"], label="Reverse image lookup hints")
                    gr.Markdown("---")
                    image_model_dd = gr.Dropdown(choices=[], value=DEFAULT_PARAMS["image_model_id"], allow_custom_value=True, label="Image model")
                    image_steps_sl = gr.Slider(minimum=1, maximum=150, value=DEFAULT_PARAMS["image_steps"], step=1, label="Image steps")
                    image_cfg_sl = gr.Slider(minimum=0.1, maximum=10.0, value=DEFAULT_PARAMS["image_cfg"], step=0.1, label="Guidance (CFG)")
                with gr.Row():
                    user_in = gr.Textbox(placeholder="Type your message...", show_label=False)
                    image_in = gr.Image(type="filepath", label="Upload image (optional)")
                with gr.Row():
                    google_btn = gr.Button("Open Google Images")
                    yandex_btn = gr.Button("Open Yandex Images")
                    tineye_btn = gr.Button("Open TinEye")
                with gr.Row():
                    send_btn = gr.Button("Send")
                    gen_btn = gr.Button("Generate Image", variant="primary")
                with gr.Row():
                    infinite_cb = gr.Checkbox(label="Infinite typing", value=False)
                    stop_btn = gr.Button("Stop", variant="secondary")

    # Access gate wiring
    access_btn.click(
        check_access,
        inputs=[access_tb],
        outputs=[gate_box, app_box, access_tb],
    )
    access_tb.submit(
        check_access,
        inputs=[access_tb],
        outputs=[gate_box, app_box, access_tb],
    )

    # 1) Determine device_id in browser:
    demo.load(
        lambda did: did,
        inputs=device_id_state,
        outputs=[device_id_state],
        js="""
() => {
  const url = new URL(window.location.href);
  // Prefer URL param / hash from parent embed
  let id = url.searchParams.get("device_id");
  if (!id) {
    const hash = new URLSearchParams((window.location.hash||"").replace(/^#/, ""));
    id = hash.get("device_id");
  }
  // Fallbacks: localStorage, cookie
  if (!id) {
    try { id = localStorage.getItem("camai_device_id"); } catch(e) {}
  }
  if (!id) {
    try {
      const m = document.cookie.match(/(?:^|; )camai_device_id=([^;]+)/);
      if (m) id = decodeURIComponent(m[1]);
    } catch(e) {}
  }
  if (!id) {
    id = (crypto.randomUUID ? crypto.randomUUID() : Math.random().toString(36).slice(2));
  }
  // Persist where possible
  try { localStorage.setItem("camai_device_id", id); } catch(e) {}
  try { document.cookie = "camai_device_id=" + encodeURIComponent(id) + "; path=/; max-age=31536000; SameSite=None; Secure"; } catch(e) {}
  return id;
}
""",
    )

    # 2) Initialize once
    demo.load(
        init_app,
        inputs=[device_id_state, init_done_state],
        outputs=[conv_list, chatbot, system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, model_dd, ocr_model_dd, profanity_cb, reverse_lookup_cb, current_conv_id, messages_state, init_done_state],
    )

    # Populate model dropdowns with common choices
    def _model_choices():
        # Curated list with (label, value) pairs
        chat_models = [
            ("Qwen 2.5 VL 7B Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"),
            ("Qwen 2.5 7B Instruct", "Qwen/Qwen2.5-7B-Instruct"),
            ("Qwen 2.5 14B Instruct", "Qwen/Qwen2.5-14B-Instruct"),
            ("Llama 3.1 8B Instruct", "meta-llama/Meta-Llama-3.1-8B-Instruct"),
            ("Llama 3.1 70B Instruct", "meta-llama/Meta-Llama-3.1-70B-Instruct"),
            ("Gemma 2 9B IT", "google/gemma-2-9b-it"),
            ("Mistral 7B Instruct v0.3", "mistralai/Mistral-7B-Instruct-v0.3"),
            ("Mixtral 8x7B Instruct v0.1", "mistralai/Mixtral-8x7B-Instruct-v0.1"),
            ("Hermes 2 Pro (Llama 3 8B)", "NousResearch/Hermes-2-Pro-Llama-3-8B"),
        ]
        # OCR / vision-text models
        ocr_models = [
            ("Florence-2 Large", "microsoft/Florence-2-large"),
            ("Florence-2 Base", "microsoft/Florence-2-base"),
            ("Qwen2 VL 7B Instruct", "Qwen/Qwen2-VL-7B-Instruct"),
            ("Qwen2.5 VL 7B Instruct", "Qwen/Qwen2.5-VL-7B-Instruct"),
        ]
        image_models = [
            ("FLUX.1 dev", "black-forest-labs/FLUX.1-dev"),
            ("FLUX.1 Schnell", "black-forest-labs/FLUX.1-schnell"),
            ("Stable Diffusion XL base 1.0", "stabilityai/stable-diffusion-xl-base-1.0"),
        ]
        return chat_models, ocr_models, image_models

    def _populate_models():
        chat_choices, ocr_choices, image_choices = _model_choices()
        return gr.update(choices=chat_choices), gr.update(choices=ocr_choices), gr.update(choices=image_choices)

    demo.load(_populate_models, inputs=None, outputs=[model_dd, ocr_model_dd, image_model_dd])

    # New chat (disable while processing to prevent duplicates)
    new_chat_btn.click(
        lambda: gr.update(interactive=False), None, [new_chat_btn]
    ).then(
        new_chat,
        inputs=[device_id_state, current_conv_id, messages_state],
        outputs=[conv_list, chatbot, system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, current_conv_id, messages_state, new_chat_btn],
    )

    # Select conversation
    conv_list.change(
        select_conv,
        inputs=[conv_list, device_id_state, current_conv_id, messages_state],
        outputs=[conv_list, chatbot, system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, model_dd, ocr_model_dd, profanity_cb, reverse_lookup_cb, current_conv_id, messages_state],
    )

    # Delete selected conversation (requires passcode)
    delete_btn.click(
        delete_conv,
        inputs=[passcode_tb, device_id_state, current_conv_id, messages_state],
        outputs=[conv_list, chatbot, system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, current_conv_id, messages_state],
    ).then(lambda: "", None, passcode_tb)

    # Persist settings (any change updates per-conversation config)
    for comp in (system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, model_dd, ocr_model_dd, profanity_cb, reverse_lookup_cb, image_model_dd, image_steps_sl, image_cfg_sl):
        comp.change(
            save_settings,
            inputs=[system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, model_dd, ocr_model_dd, profanity_cb, reverse_lookup_cb, device_id_state, current_conv_id, messages_state, image_model_dd, image_steps_sl, image_cfg_sl],
            outputs=[],
        )

    # Reverse image search buttons (open external sites)
    google_btn.click(fn=lambda: None, inputs=None, outputs=[], js="() => { window.open('https://images.google.com', '_blank'); }")
    yandex_btn.click(fn=lambda: None, inputs=None, outputs=[], js="() => { window.open('https://yandex.com/images', '_blank'); }")
    tineye_btn.click(fn=lambda: None, inputs=None, outputs=[], js="() => { window.open('https://tineye.com', '_blank'); }")

    # Send (Enter)
    submit_ev = user_in.submit(
        send_message,
        inputs=[user_in, image_in, system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, device_id_state, current_conv_id, messages_state, infinite_cb],
        outputs=[chatbot, messages_state, conv_list],
    )
    submit_ev.then(lambda: "", None, user_in)
    submit_ev.then(lambda: None, None, image_in)

    # Send (button)
    click_ev = send_btn.click(
        send_message,
        inputs=[user_in, image_in, system_msg_tb, max_tokens_sl, temperature_sl, top_p_sl, device_id_state, current_conv_id, messages_state, infinite_cb],
        outputs=[chatbot, messages_state, conv_list],
    )
    click_ev.then(lambda: "", None, user_in)
    click_ev.then(lambda: None, None, image_in)

    # Image generation handler
    def _do_generate_image(prompt, init_img_path, device_id, current_conv_id, messages_state):
        # read active image params
        steps = DEFAULT_PARAMS.get("image_steps", 28)
        cfg = DEFAULT_PARAMS.get("image_cfg", 1.0)
        model_id = IMAGE_MODEL_ID
        try:
            if current_conv_id:
                conv = _load_conv(current_conv_id, device_id)
                p = conv.get("params", {})
                steps = int(p.get("image_steps", steps))
                cfg = float(p.get("image_cfg", cfg))
                model_id = p.get("image_model_id", model_id)
        except Exception:
            pass
        # swap model if changed
        global image_client
        if HF_TOKEN and model_id and (getattr(image_client, "model", None) != model_id):
            try:
                image_client = InferenceClient(token=HF_TOKEN, model=model_id)
            except Exception:
                err = f"{BOT_NAME}: Failed to init image model."
                new_messages = messages_state + [{"role":"assistant","content": err}]
                return gr.update(value=None, visible=False), new_messages, new_messages
        ok, val = generate_image_file(prompt or "", steps=steps, cfg=cfg, init_image_path=init_img_path or None)
        if not ok:
            new_messages = messages_state + [{"role":"assistant","content": val}]
            return gr.update(value=None, visible=False), new_messages, new_messages
        # add to chat
        msg_user = {"role": "user", "content": prompt or "Generate an image"}
        msg = {"role": "assistant", "content": f"{BOT_NAME}: Generated image below."}
        data_url = encode_image_to_data_url(val)
        img_msg = {"role": "assistant", "content": f"![]({data_url})"}
        try:
            conv = _ensure_at_least_one_conv(device_id)
            conv = _load_conv(current_conv_id or conv["id"], device_id)
            conv["messages"] = conv.get("messages", []) + [msg_user, msg, img_msg]
            _save_conv(conv, device_id)
            updated = conv["messages"]
        except Exception:
            updated = messages_state + [msg_user, msg, img_msg]
        return gr.update(value=val, visible=True), updated, updated

    gen_btn.click(_do_generate_image, inputs=[user_in, image_in, device_id_state, current_conv_id, messages_state], outputs=[gen_preview, chatbot, messages_state])

    # Stop ongoing generation (cancel the base streaming events)
    stop_btn.click(fn=lambda: None, cancels=[submit_ev, click_ev])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 7860))
    demo.launch(server_name="0.0.0.0", server_port=port)
    