# newdevelopment.py
import os
import pathlib
from typing import List, Tuple

from fastapi import FastAPI
import gradio as gr

# Local CPU inference via llama.cpp bindings
# You must provide a local GGUF model file via MODEL_PATH.
# Example small model: TinyLlama 1.1B Chat (q4_0 or q4_K_M).
from llama_cpp import Llama

APP_NAME = os.getenv("BOT_NAME", "CamAI (Local)")
MODEL_PATH = os.getenv("MODEL_PATH", "models/model.gguf")  # absolute or relative
N_THREADS = int(os.getenv("N_THREADS", "4"))
N_CTX = int(os.getenv("N_CTX", "4096"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.7"))
TOP_P = float(os.getenv("TOP_P", "0.95"))

SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful assistant. Answer concisely and clearly."
)

# Lazily initialized model
_llm = None

def get_llm() -> Llama:
    global _llm
    if _llm is None:
        model_path = pathlib.Path(MODEL_PATH)
        if not model_path.exists():
            raise FileNotFoundError(
                f"MODEL_PATH not found: {model_path}. "
                "Provide a small GGUF model and set MODEL_PATH env var."
            )
        # Initialize llama.cpp in CPU-only mode
        _llm = Llama(
            model_path=str(model_path),
            n_ctx=N_CTX,
            n_threads=N_THREADS,
            n_gpu_layers=0,  # CPU only
            # Many small chat models work fine without a chat template.
        )
    return _llm

def format_dialog(history: List[Tuple[str, str]], user_msg: str) -> str:
    """
    Simple instruction-style prompt:
    - Includes a system prompt
    - Converts history into alternating 'User' / 'Assistant'
    - Ends with 'Assistant:' for continuation
    """
    lines = [f"System: {SYSTEM_PROMPT}"]
    for u, a in history:
        if u:
            lines.append(f"User: {u}")
        if a:
            lines.append(f"Assistant: {a}")
    lines.append(f"User: {user_msg}")
    lines.append("Assistant:")
    return "\n".join(lines)

def respond(user_message: str, history: List[Tuple[str, str]]):
    """
    Stream tokens from the local model. Gradio ChatInterface supports generators.
    """
    if not user_message or user_message.strip() == "":
        yield ""
        return

    llm = get_llm()
    prompt = format_dialog(history, user_message)

    # Stream generation
    stream = llm.create_completion(
        prompt=prompt,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        max_tokens=512,
        stream=True,
        stop=["\nUser:", "\nSystem:"],
    )

    acc = ""
    for tok in stream:
        # Each event contains 'choices' with 'text' deltas for completion API
        try:
            choices = tok.get("choices", [])
            if choices:
                piece = choices[0].get("text", "")
                if piece:
                    acc += piece
                    yield acc
        except Exception:
            continue

# Gradio UI (text-only)
demo = gr.ChatInterface(
    fn=respond,
    title=f"{APP_NAME} — Local LLM (CPU)",
    description="Fully self-hosted, CPU-only text chatbot powered by llama.cpp (no external APIs).",
)

# FastAPI app + mount Gradio
app = FastAPI()

# Mount Gradio onto FastAPI (Gradio v4 preferred, fallback for older versions)
try:
    app = gr.mount_gradio_app(app, demo, path="/")
except Exception:
    from gradio.routes import mount_gradio_app  # type: ignore
    app = mount_gradio_app(app, demo, path="/")

@app.get("/health")
def health():
    return {"status": "ok"}
