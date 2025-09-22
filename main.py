import os
from importlib.machinery import SourceFileLoader
from importlib.util import spec_from_loader, module_from_spec
from fastapi import FastAPI
import gradio as gr


def load_demo():
    """Dynamically load the Gradio Blocks `demo` from app (1).py.
    This avoids renaming the original file and keeps local run behavior intact.
    """
    here = os.path.dirname(__file__)
    app_py = os.path.join(here, "app (1).py")
    if not os.path.exists(app_py):
        raise FileNotFoundError(f"Could not find 'app (1).py' at {app_py}")
    loader = SourceFileLoader("camai_app", app_py)
    spec = spec_from_loader(loader.name, loader)
    module = module_from_spec(spec)
    loader.exec_module(module)
    demo = getattr(module, "demo", None)
    if demo is None:
        raise RuntimeError("'demo' Gradio app not found in app (1).py")
    return demo


demo = load_demo()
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