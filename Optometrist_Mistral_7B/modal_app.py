import modal
from fastapi import FastAPI
from pydantic import BaseModel
from typing import List, Dict

# --------------------------------------------------
# Modal App Setup
# --------------------------------------------------
app = modal.App("optometrist-mistral7b")

gpu_config = "A10G"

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
    .pip_install("git+https://github.com/unslothai/unsloth_zoo.git")
    .pip_install("git+https://github.com/unslothai/unsloth.git")
    # Bundle the locally fine-tuned adapter/tokenizer weights into the image
    .add_local_dir("Optemetrist_Mistral_7B", "/model")
)

# --------------------------------------------------
# FastAPI App
# --------------------------------------------------
fastapi_app = FastAPI(title="Optometrist Mistral7B Assistant")

# MULTI-TURN INPUT SCHEMA
class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]

class ChatResponse(BaseModel):
    response: str


# Cache model + tokenizer
model_container: Dict = {"model": None, "tokenizer": None}


def load_model():
    """Load the model once per container lifecycle"""
    if model_container["model"] is None:
        print("Loading model inside Modal cloud container...")
        import torch
        from unsloth import FastLanguageModel
        from unsloth.chat_templates import get_chat_template

        # LOAD EXACTLY LIKE TRAINING (4bit, dtype=None)
        model, tokenizer = FastLanguageModel.from_pretrained(
            "/model",
            max_seq_length=2048,
            dtype=None,
            load_in_4bit=True
        )

        print("Model loaded successfully!")

        # APPLY THE SAME MISTRAL CHAT TEMPLATE USED IN TRAINING
        tokenizer = get_chat_template(tokenizer, chat_template="mistral")

        # ENABLE UNSLOTH INFERENCE MODE
        model = FastLanguageModel.for_inference(model)

        model_container["model"] = model
        model_container["tokenizer"] = tokenizer

        print("Model ready for inference!")

    return model_container["model"], model_container["tokenizer"]


@fastapi_app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Multi-turn chat endpoint. Pass full messages list."""
    import torch
    import re

    model, tokenizer = load_model()

    # Define patterns for detecting non-optician questions (used in pre and post validation)
    non_optometrist_patterns = [
        r'\b(capital|country|city|president|government|history|geography|science|math|recipe|cooking|sports|weather|movie|music|book)\b',
        r'what is the (capital|population|currency|language)',
        r'who is (the president|the prime minister|the king|the queen)',
        r'tell me about (history|geography|science|politics)',
    ]
    
    # Check if question contains symptoms/diagnosis keywords (these should be rejected too)
    medical_patterns = [
        r'\b(symptom|diagnose|disease|condition|infection|injury|pain|redness|irritation|vision loss|blur|double vision|test|exam|diagnosis)\b',
        r'what (are|is) the (symptoms|signs|causes|treatments|effects)',
        r'symptoms? of',
        r'signs? of',
    ]
    
    rejection_message = (
        "I can only answer optometrist questions about comprehensive eye exams, prescriptions, "
        "and vision correction options. For other topics, please consult the appropriate professional."
    )

    # Pre-check: Reject clearly non-optician questions immediately
    if req.messages:
        latest_message = req.messages[-1].content.lower()
        
        is_non_optometrist = any(re.search(pattern, latest_message) for pattern in non_optometrist_patterns)
        is_medical = any(re.search(pattern, latest_message) for pattern in medical_patterns)
        
        # If clearly non-optician or medical, reject immediately
        if is_non_optometrist or is_medical:
            return ChatResponse(response=rejection_message)

    # SYSTEM MESSAGE ENFORCED HERE
    system_prompt = {
        "role": "system",
        "content": (
            "You are an Optometrist Clinical Assistant. "
            "Optometrists handle comprehensive eye exams, prescriptions, and non-surgical vision care. "
            "\n"
            "CRITICAL INSTRUCTIONS: "
            "1. You MUST answer ONLY the specific question asked by the user. "
            "2. Read the question word-by-word to understand what is being asked. "
            "3. Provide a direct, relevant answer that directly addresses that specific question. "
            "4. Do NOT give generic responses that could apply to any question. "
            "5. Do NOT repeat the same response for different questions. "
            "6. If asked 'How do I read my prescription?', explain the prescription format (OD, OS, SPH, CYL, AXIS, ADD, PD). "
            "7. If asked about lens types, explain the differences clearly. "
            "8. If asked about frames, provide specific guidance on selection or fitting. "
            "9. Match your response to the exact topic of the question. "
            "\n"
            "You can help with: "
            "- Comprehensive eye exam components: visual acuity, refraction, binocular vision testing, ocular health screening "
            "- Eyeglass/contact prescriptions: interpreting SPH, CYL, AXIS, ADD, base curve, diameter "
            "- Contact lens selection: material differences, replacement schedules, fitting considerations "
            "- Vision correction options: single vision, multifocal, toric contacts, specialty lenses "
            "- Eye care guidance: dry eye management tips, computer vision ergonomics, ocular surface hygiene "
            "- Clinical measurements: keratometry, intraocular pressure screening considerations (without diagnosis) "
            "\n"
            "You CANNOT help with: "
            "- Surgical ophthalmology (LASIK, cataract surgery, retinal procedures) "
            "- Systemic or emergency medical conditions "
            "- Diagnosing diseases beyond sharing general exam components "
            "- General knowledge questions unrelated to optometry "
            "\n"
            "If asked about surgical, systemic, or non-optometry topics, "
            "you MUST reply EXACTLY: "
            "'I can only answer optometrist questions about comprehensive eye exams, prescriptions, and vision correction options. "
            "For other topics, please consult the appropriate professional.'"
        )
    }

    # INSERT system prompt at the start, then add the user's messages
    messages = [system_prompt] + [m.model_dump() for m in req.messages]

    # APPLY CHAT TEMPLATE CORRECTLY
    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt"
    ).to(model.device)

    # GENERATE with adjusted parameters for more accurate, focused responses
    with torch.inference_mode():
        outputs = model.generate(
            input_ids=inputs,
            max_new_tokens=1024,
            temperature=0.8,  # Lower temperature for more focused, deterministic responses
            top_p=0.8,  # Slightly lower for better focus
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2  # Reduce repetition
        )

    # Decode only the newly generated tokens (skip input tokens)
    input_length = inputs.shape[1]
    generated_tokens = outputs[0][input_length:]
    response_text = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()
    
    # Extract text after the last [/INST] tag
    # This handles cases where the model may regenerate parts of the prompt
    if "[/INST]" in response_text:
        # Take everything after the last [/INST]
        response_text = response_text.rsplit("[/INST]", 1)[-1].strip()
    
    # Remove any remaining instruction tags and clean up
    response_text = response_text.replace("[INST]", "").strip()
    if "<|assistant|>" in response_text:
        response_text = response_text.split("<|assistant|>")[-1].strip()

    # Post-validation: Check if response contains rejection message (should be present for non-optician questions)
    # If the question was about symptoms/medical/general knowledge but response doesn't contain rejection, enforce it
    if req.messages:
        latest_message_lower = req.messages[-1].content.lower()
        response_lower = response_text.lower()
        
        # Check if question was clearly non-optician or medical
        question_is_non_optometrist = any(re.search(pattern, latest_message_lower) 
                                      for pattern in non_optometrist_patterns + medical_patterns)
        
        # Check if response contains the rejection message
        has_rejection = ("only answer optometrist questions" in response_lower or 
                        "consult the appropriate professional" in response_lower or
                        "cannot answer" in response_lower)
        
        # If question was non-optician/medical but response doesn't reject it, enforce rejection
        if question_is_non_optometrist and not has_rejection:
            return ChatResponse(response=rejection_message)

    return ChatResponse(response=response_text.strip())


@fastapi_app.get("/health")
async def health():
    return {"status": "healthy"}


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
