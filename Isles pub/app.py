"""
Hugging Face Spaces / 雲端部署用進入點。
本機開發仍可使用：python gradio_mvp.py
"""
import os

import gradio_mvp

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    gradio_mvp.demo.launch(
        server_name="0.0.0.0",
        server_port=port,
        show_error=True,
    )
