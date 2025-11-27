
# Modal deployment: use FastAPI app from fastapi_app.py, and mount model weights and dependencies
import modal

image = (
    modal.Image.debian_slim()
    .pip_install_from_requirements("modal_app/requirements.txt")
    .add_local_file(local_path="modal_app/model_def.py", remote_path="/root/modal_app/model_def.py")
    .add_local_file(local_path="MODELS/efficientnetb7_20.pt", remote_path="/root/MODELS/efficientnetb7_20.pt")
    .add_local_file(local_path="fastapi_app.py", remote_path="/root/fastapi_app.py")
)

app = modal.App("eyedisease-efficientnetb7-api")

@app.function(image=image)
@modal.asgi_app()
def fastapi_app():
    import sys
    import importlib.util
    import os
    # Ensure /root is in sys.path for imports
    sys.path.insert(0, "/root")
    # Dynamically import FastAPI app from fastapi_app.py
    spec = importlib.util.spec_from_file_location("fastapi_app_module", "/root/fastapi_app.py")
    fastapi_app_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fastapi_app_module)
    return fastapi_app_module.app
