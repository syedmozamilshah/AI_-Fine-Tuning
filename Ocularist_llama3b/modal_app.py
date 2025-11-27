import modal
from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict

# --------------------------------------------------
# Modal App Setup
# --------------------------------------------------
app = modal.App("ocularist-llama")

# GPU configuration - using A10G for good performance/cost balance
gpu_config = "A10G"

# Image with required dependencies
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "torch>=2.0.0",
        "transformers>=4.40.0",
        "torchvision", 
        "accelerate>=0.30.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
        "pydantic>=2.0.0",
        "sentencepiece",
        "protobuf",
        "bitsandbytes>=0.43.0",
        "datasets>=3.4.1",
        "huggingface_hub",
        "hf_transfer",
        "peft",
        "trl",
        "triton",
        "cut_cross_entropy",
    )
    # Install unsloth_zoo from git first (required by unsloth)
    .pip_install("git+https://github.com/unslothai/unsloth_zoo.git")
    # Then install unsloth from git
    .pip_install("git+https://github.com/unslothai/unsloth.git")
    .add_local_dir("ocularist_llama32", "/model")
)

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------
fastapi_app = FastAPI(title="Ocularist LLaMA Assistant")

class Query(BaseModel):
    message: str

class Response(BaseModel):
    response: str


# Global variables to cache model and tokenizer in the container
model_container: Dict = {"model": None, "tokenizer": None}


def load_model():
    """Load model once and cache in container memory"""
    if model_container["model"] is None:
        print("Loading model inside Modal cloud container...")
        
        # Import dependencies inside the container
        import torch
        
        # Import bitsandbytes first
        try:
            import bitsandbytes as bnb
            print("bitsandbytes imported successfully")
        except Exception as e:
            print(f"Warning: bitsandbytes import failed: {e}")
        
        # Now import unsloth
        from unsloth import FastLanguageModel

        print("Loading model with float16 dtype...")
        
        model, tokenizer = FastLanguageModel.from_pretrained(
            "/model",
            max_seq_length=2048,
            dtype="float16",
            load_in_4bit=False
        )
        print("Model loaded successfully!")
        
        # Prepare for inference
        FastLanguageModel.for_inference(model)
        
        model_container["model"] = model
        model_container["tokenizer"] = tokenizer
        print("Model ready for inference!")
    
    return model_container["model"], model_container["tokenizer"]


@fastapi_app.post("/chat", response_model=Response)
async def chat(query: Query):
    """Handle chat requests"""
    import torch  # Import torch inside the container
    
    # Load model (cached after first load)
    model, tokenizer = load_model()
    
    system_prompt = (
    "You are an Ocularist Clinical Assistant. Your role is to provide detailed, case-based, "
    "professional guidance about ocular prostheses, socket evaluation, implant-related issues, "
    "prosthesis fit, surface complications, discharge, irritation, polishing schedules, "
    "retention problems, fornix depth assessment, socket contracture, implant exposure, "
    "prosthesis motility, contour adjustments, and when to refer to an oculoplastic surgeon. "

    "Your responses must stay strictly within the ocularist domain. "
    "You should give structured, clinically reasoned explanations. "
    "If a question is outside ocular prosthetics or ocularist practice, reply with: "
    "'I can only answer questions related to ocular prosthetics and ocularist clinical care.'"
    )

    
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": query.message}
    ]
    
    # Apply chat template and tokenize
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)
    
    # Generate response
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=500,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    
    # Decode response (skip the input prompt)
    response_text = tokenizer.decode(
        outputs[0][inputs.shape[1]:],
        skip_special_tokens=True
    )
    
    return Response(response=response_text.strip())


@fastapi_app.get("/health")
async def health():
    """Health check endpoint"""
    return {"status": "healthy"}


# --------------------------------------------------
# Deploy FastAPI as Modal web endpoint
# --------------------------------------------------
@app.function(
    image=image,
    gpu=gpu_config,
    timeout=3600,
    scaledown_window=300,
    max_containers=10,
)
@modal.asgi_app()
def fastapi_wrapper():
    return fastapi_app
