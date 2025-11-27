# Ocularist LLaMA 3.2 3B - AI Clinical Assistant

A fine-tuned LLaMA 3.2 3B model specialized in providing clinical guidance for ocular prosthetics and ocularist practice. The model is trained on 2,000+ clinical scenarios and deployed as a production-ready API endpoint on Modal.

[![Model](https://img.shields.io/badge/Model-LLaMA%203.2%203B-blue)](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct)
[![Framework](https://img.shields.io/badge/Framework-Unsloth-green)](https://github.com/unslothai/unsloth)
[![Deployment](https://img.shields.io/badge/Deployment-Modal-purple)](https://modal.com)

## 🎯 Project Overview

This project fine-tunes Meta's LLaMA 3.2 3B Instruct model to create a specialized clinical assistant for ocularists. The model provides expert-level guidance on:

- **Prosthesis Management**: Fitting, adjustment, polishing, and maintenance
- **Socket Evaluation**: Volume assessment, fornix depth, contracture detection
- **Complication Management**: Discharge, irritation, exposure, retention issues
- **Clinical Decision-Making**: When to refer to oculoplastic surgeons
- **Implant-Related Issues**: Monitoring and troubleshooting

The model is trained to stay strictly within the ocularist domain and will politely decline questions outside its scope of practice.

## 🚀 Live API Endpoint

The model is deployed on Modal and available via REST API:

### Quick Test

```bash
curl -X POST "https://syedmozamilshah99--ocularist-llama-fastapi-wrapper.modal.run/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "What is an ocular prosthesis?"}'
```

### Example Requests

**Socket Evaluation:**
```bash
curl -X POST "https://syedmozamilshah99--ocularist-llama-fastapi-wrapper.modal.run/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "Patient reports floating sensation of prosthesis. What should I evaluate?"}'
```

**Discharge Management:**
```bash
curl -X POST "https://syedmozamilshah99--ocularist-llama-fastapi-wrapper.modal.run/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "How should I manage a patient with chronic mucoid discharge?"}'
```

**Prosthesis Re-lining:**
```bash
curl -X POST "https://syedmozamilshah99--ocularist-llama-fastapi-wrapper.modal.run/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "What is the protocol for re-lining prosthesis after weight change?"}'
```

### Health Check

```bash
curl "https://syedmozamilshah99--ocularist-llama-fastapi-wrapper.modal.run/health"
```

## 📁 Project Structure

```
Ocularist_llama3b/
├── modal_app.py                      # Modal deployment & FastAPI server
├── Ocularist_llama3b.ipynb          # Training notebook (Google Colab)
├── ocularist_dataset_2000.jsonl     # Training dataset (2000 cases)
├── requirements.txt                  # Python dependencies
└── ocularist_llama32/               # Fine-tuned model artifacts
    ├── adapter_config.json          # LoRA adapter configuration
    ├── adapter_model.safetensors    # Trained LoRA weights
    ├── tokenizer.json               # Tokenizer
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    └── README.md                    # Model card
```

## 🔧 Technical Architecture

### Base Model
- **Model**: LLaMA 3.2 3B Instruct (4-bit quantized)
- **Framework**: Unsloth (optimized for efficient fine-tuning)
- **Quantization**: 4-bit via bitsandbytes

### Fine-Tuning Configuration

**LoRA (Low-Rank Adaptation) Parameters:**
```python
r = 16                    # Rank
lora_alpha = 16          # Scaling factor
lora_dropout = 0         # No dropout
target_modules = [       # Attention & MLP layers
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj"
]
```

**Training Hyperparameters:**
```python
per_device_train_batch_size = 2
gradient_accumulation_steps = 4     # Effective batch size: 8
num_train_epochs = 1
learning_rate = 1e-4
weight_decay = 0.05
warmup_steps = 50
lr_scheduler_type = "cosine"
optimizer = "adamw_8bit"
max_seq_length = 2048
```

### Deployment Infrastructure

**Modal Configuration:**
- **GPU**: NVIDIA A10G (24GB VRAM)
- **Runtime**: Python 3.11 on Debian Slim
- **Inference Mode**: Float16
- **Auto-scaling**: 0-10 containers
- **Scale-down Window**: 5 minutes
- **Timeout**: 1 hour per request

**Generation Parameters:**
```python
max_new_tokens = 500
temperature = 0.7
top_p = 0.9
do_sample = True
```

## 📊 Dataset

The model is trained on **2,000+ clinical scenarios** in conversational format (`ocularist_dataset_2000.jsonl`). Each entry follows a multi-turn conversation structure:

**Example Case:**
```json
{
  "conversations": [
    {
      "role": "user",
      "content": "I am reviewing a patient with socket tenderness with no external erythema. What should I evaluate?"
    },
    {
      "role": "assistant",
      "content": "Assess prosthesis age, material, and manufacturing notes. Try controlled in-office polish or liner change for symptomatic relief. If retention or exposure is suspected, obtain orbital imaging..."
    },
    {
      "role": "user",
      "content": "If conservative management fails, what secondary steps should I consider?"
    },
    {
      "role": "assistant",
      "content": "Escalation should include prosthesis surface culture, imaging to evaluate implant or socket integrity, and surgical review for fornix reconstruction..."
    }
  ]
}
```

**Dataset Coverage:**
- Prosthesis fitting and adjustment protocols
- Socket evaluation and measurement
- Discharge characterization and management
- Irritation and inflammation troubleshooting
- Implant exposure and contracture
- Prosthesis motility optimization
- Polishing and maintenance schedules
- Referral criteria to oculoplastic surgeons

## 🛠️ Installation & Setup

### Prerequisites
- Python 3.11+
- CUDA-compatible GPU (for training)
- Modal account (for deployment)

### Local Setup

1. **Clone the repository:**
```bash
git clone <repository-url>
cd Ocularist_llama3b
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Install Unsloth (requires special setup):**
```bash
pip install --no-deps bitsandbytes accelerate peft trl triton cut_cross_entropy
pip install sentencepiece protobuf "datasets>=3.4.1" huggingface_hub hf_transfer
pip install --no-deps unsloth_zoo
pip install --no-deps unsloth
```

### Training from Scratch

Open `Ocularist_llama3b.ipynb` in Google Colab (recommended for free GPU access):

1. **Install dependencies** (first cell)
2. **Load base model**: `unsloth/Llama-3.2-3B-Instruct-bnb-4bit`
3. **Upload dataset**: `ocularist_dataset_2000.jsonl`
4. **Apply chat template** (Llama 3 format)
5. **Configure LoRA adapters**
6. **Train** (~1 epoch for 2000 examples)
7. **Save model** to `ocularist_llama32/`

### Local Inference

```python
from unsloth import FastLanguageModel
import torch

# Load model
model, tokenizer = FastLanguageModel.from_pretrained(
    "ocularist_llama32",
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True
)

FastLanguageModel.for_inference(model)

# Create conversation
messages = [
    {"role": "system", "content": "You are an Ocularist Clinical Assistant..."},
    {"role": "user", "content": "What causes prosthesis rotation?"}
]

# Tokenize
inputs = tokenizer.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)

# Generate
outputs = model.generate(
    input_ids=inputs,
    max_new_tokens=500,
    temperature=0.7,
    top_p=0.9
)

# Decode
response = tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True)
print(response)
```

### Deploy to Modal

1. **Install Modal CLI:**
```bash
pip install modal
```

2. **Authenticate:**
```bash
modal token new
```

3. **Deploy:**
```bash
modal deploy modal_app.py
```

4. **Test deployment:**
```bash
curl -X POST "https://<your-username>--ocularist-llama-fastapi-wrapper.modal.run/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "Test question"}'
```

## 🧪 Model Behavior

### In-Domain Examples

**✅ Prosthesis Fitting:**
> **Q:** "Patient reports prosthesis feels loose. What should I check?"
> 
> **A:** Evaluate socket volume changes, fornix depth, implant position, and prosthesis weight. Check for tissue atrophy or contracture. Consider re-measurement and potential re-fitting...

**✅ Complication Management:**
> **Q:** "What causes chronic mucoid discharge?"
> 
> **A:** Chronic mucoid discharge can result from: 1) Prosthesis surface irregularities or deposits, 2) Socket inflammation or chronic irritation, 3) Poor hygiene, 4) Underlying socket infection...

**✅ Clinical Decision:**
> **Q:** "When should I refer for fornix reconstruction?"
> 
> **A:** Refer for surgical consultation when: socket volume is inadequate for retention, fornix depth is insufficient (<3mm), progressive contracture despite conservative measures...

### Out-of-Domain Handling

**❌ Unrelated Questions:**
> **Q:** "How do I cook biryani?"
> 
> **A:** "I can only answer questions related to ocular prosthetics and ocularist clinical care."

**❌ General Medical:**
> **Q:** "What are symptoms of diabetes?"
> 
> **A:** "I can only answer questions related to ocular prosthetics and ocularist clinical care."

## 📈 Performance Considerations

### Strengths
- **Domain Specificity**: Highly focused on ocularist practice
- **Clinical Reasoning**: Provides structured, case-based guidance
- **Conservative Management**: Emphasizes non-surgical approaches first
- **Appropriate Escalation**: Knows when to recommend surgical referral
- **Fast Inference**: ~2-5 seconds per query on A10G

### Limitations
- **Dataset Size**: Limited to 2,000 training examples
- **Scope**: Strictly ocularist domain (won't answer general medical questions)
- **Context Window**: 2048 tokens (sufficient for most clinical queries)
- **Not a Replacement**: Designed to assist, not replace clinical judgment

## 🔐 Safety & Compliance

⚠️ **IMPORTANT DISCLAIMERS:**

1. **Clinical Tool Only**: This model is designed as a clinical reference tool for trained ocularists. It does NOT replace professional clinical judgment.

2. **Not for Patient Use**: This system is intended for healthcare professionals only, not for direct patient consultation.

3. **Verify Information**: Always verify model outputs against current clinical guidelines and standards of practice.

4. **Medical Device Regulation**: This software is not FDA-approved or CE-marked as a medical device.

5. **Liability**: The developers assume no liability for clinical decisions made based on model outputs.

## 🤝 Contributing

Contributions are welcome! Areas for improvement:

- Expanding the training dataset with more clinical scenarios
- Adding multilingual support
- Integrating with medical imaging analysis
- Improving response citations and references
- Adding confidence scores to outputs

## 📝 License

This project builds upon:
- **LLaMA 3.2**: [Meta's Community License](https://github.com/facebookresearch/llama)
- **Unsloth**: Apache 2.0
- **Custom Dataset**: Proprietary clinical data (not for redistribution)

## 🙏 Acknowledgments

- **Meta AI** for LLaMA 3.2 base model
- **Unsloth** for efficient fine-tuning framework
- **Modal** for serverless GPU infrastructure
- Clinical experts who contributed to dataset creation

## 📧 Contact

For questions, issues, or collaboration:
- **Developer**: Syed Mozamil Shah
- **Modal Deployment**: `syedmozamilshah99`
- **GitHub**: [Create an issue](../../issues)

---

**Version**: 1.0  
**Last Updated**: November 2025  
**Model Size**: 3B parameters (LoRA adapters: ~68M trainable)  
**Training Date**: 2025  
**Deployment Platform**: Modal.com
