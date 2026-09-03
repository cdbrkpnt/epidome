"""
Hugging Face Spaces entry point for Voice Fusion Studio.

Spaces auto-detects this file via the Gradio SDK and runs it directly --
no share=True needed, since Spaces already provides its own public URL
(unlike the Colab/Kaggle path in playground.launch(), which tunnels
through gradio.live).

Defaults to the small "gpt2" checkpoint so it runs acceptably on a free
CPU Space. Override via the MODEL_NAME env var (e.g. "gpt2-medium" on a
paid GPU Space) without touching this file.
"""
import os
from playground import Playground, build_app

MODEL_NAME = os.environ.get("MODEL_NAME", "gpt2")

playground = Playground(model_name=MODEL_NAME)
app = build_app(playground)

if __name__ == "__main__":
    app.launch()
