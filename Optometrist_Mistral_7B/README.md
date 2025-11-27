# 👓 Optometrist Mistral 7B Assistant

A fine-tuned **Mistral 7B** model specialized for optometry clinical assistance, deployed on Modal.com. This AI assistant helps with comprehensive eye exams, prescription interpretation, and vision correction guidance.

[![Modal Deployment](https://img.shields.io/badge/Deployed%20on-Modal-blue)](https://modal.com)
[![Model](https://img.shields.io/badge/Model-Mistral%207B-orange)](https://huggingface.co/mistralai/Mistral-7B-v0.1)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 🚀 Live API Endpoint

**Base URL:** `https://syedmozamilshah99--optometrist-mistral7b-fastapi-wrapper.modal.run`

### Endpoints

- **POST** `/chat` - Multi-turn conversation endpoint
- **GET** `/health` - Health check endpoint

## 📋 Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Model Details](#model-details)
- [API Usage](#api-usage)
- [Local Development](#local-development)
- [Deployment](#deployment)
- [Training](#training)
- [Project Structure](#project-structure)
- [Technical Details](#technical-details)
- [Limitations](#limitations)
- [Contributing](#contributing)

## 🔍 Overview

This project fine-tunes the **Mistral 7B** model using **Unsloth** for efficient training with LoRA (Low-Rank Adaptation) to create a specialized optometry assistant. The model is trained on optometry-specific data and deployed as a serverless API using Modal.com.

### What the Assistant Can Help With:

✅ **Comprehensive eye exams**: Visual acuity, refraction, binocular vision testing, ocular health screening  
✅ **Prescription interpretation**: SPH, CYL, AXIS, ADD, PD, base curve, diameter  
✅ **Contact lens guidance**: Material differences, replacement schedules, fitting considerations  
✅ **Vision correction options**: Single vision, multifocal, toric contacts, specialty lenses  
✅ **Eye care advice**: Dry eye management, computer vision ergonomics, ocular hygiene  
✅ **Clinical measurements**: Keratometry, intraocular pressure screening  

### What the Assistant Cannot Do:

❌ Surgical ophthalmology (LASIK, cataract surgery, retinal procedures)  
❌ Medical diagnosis or emergency conditions  
❌ General knowledge questions unrelated to optometry  

## ✨ Features

- **🎯 Domain-Specific**: Fine-tuned on 10,000+ optometry-specific Q&A pairs
- **💬 Multi-Turn Conversations**: Supports contextual dialogue with conversation history
- **🔒 Safety Guardrails**: Built-in validation to reject non-optometry questions
- **⚡ Fast Inference**: Optimized with Unsloth for 2x faster inference
- **🌐 Serverless Deployment**: Auto-scaling on Modal with A10G GPU
- **📊 4-bit Quantization**: Efficient memory usage with maintained accuracy

## 🤖 Model Details

- **Base Model**: `unsloth/mistral-7b-bnb-4bit`
- **Training Method**: LoRA (Low-Rank Adaptation) with Supervised Fine-Tuning (SFT)
- **Training Framework**: Unsloth + Hugging Face Transformers
- **Quantization**: 4-bit bitsandbytes quantization
- **Context Length**: 2048 tokens
- **LoRA Parameters**:
  - Rank: 16
  - Alpha: 16
  - Target Modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
  - Dropout: 0%

## 🔌 API Usage

### Making a Request

**Endpoint**: `POST https://syedmozamilshah99--optometrist-mistral7b-fastapi-wrapper.modal.run/chat`

**Request Body**:
```json
{
  "messages": [
    {
      "role": "user",
      "content": "How do I read my eyeglass prescription?"
    }
  ]
}
```

**Response**:
```json
{
  "response": "An eyeglass prescription typically contains several components:\n\n1. **OD (Right Eye)** and **OS (Left Eye)**: These indicate which eye the prescription is for.\n\n2. **SPH (Sphere)**: This indicates the lens power needed to correct nearsightedness (negative number) or farsightedness (positive number).\n\n3. **CYL (Cylinder)**: This corrects astigmatism. A value here means you have astigmatism.\n\n4. **AXIS**: Works with CYL, ranging from 1-180 degrees, indicating the orientation of astigmatism correction.\n\n5. **ADD**: Additional magnifying power for the bottom of multifocal lenses, used for reading.\n\n6. **PD (Pupillary Distance)**: The distance between your pupils in millimeters, essential for proper lens centering.\n\nEach value is measured in diopters. Your optometrist will explain the specific values for your eyes."
}
```

### Multi-Turn Conversation

```json
{
  "messages": [
    {
      "role": "user",
      "content": "What is the difference between single vision and progressive lenses?"
    },
    {
      "role": "assistant",
      "content": "Single vision lenses have one prescription power throughout the entire lens, used for either distance or reading. Progressive lenses have multiple prescription zones that gradually change from distance at the top to reading at the bottom, allowing clear vision at all distances without visible lines."
    },
    {
      "role": "user",
      "content": "Which one is better for computer work?"
    }
  ]
}
```

### cURL Example

```bash
curl -X POST "https://syedmozamilshah99--optometrist-mistral7b-fastapi-wrapper.modal.run/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {
        "role": "user",
        "content": "What are the benefits of daily disposable contact lenses?"
      }
    ]
  }'
```

### Python Example

```python
import requests

url = "https://syedmozamilshah99--optometrist-mistral7b-fastapi-wrapper.modal.run/chat"

payload = {
    "messages": [
        {
            "role": "user",
            "content": "How often should I replace my contact lenses?"
        }
    ]
}

response = requests.post(url, json=payload)
print(response.json()["response"])
```

### JavaScript Example

```javascript
const url = "https://syedmozamilshah99--optometrist-mistral7b-fastapi-wrapper.modal.run/chat";

const payload = {
  messages: [
    {
      role: "user",
      content: "What is the difference between hard and soft contact lenses?"
    }
  ]
};

fetch(url, {
  method: "POST",
  headers: {
    "Content-Type": "application/json"
  },
  body: JSON.stringify(payload)
})
  .then(response => response.json())
  .then(data => console.log(data.response))
  .catch(error => console.error("Error:", error));
```

## 💻 Local Development

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (for training/inference)
- Modal account (for deployment)

### Installation

1. **Clone the repository**:
```bash
git clone <your-repo-url>
cd Optometrist_Mistral_7B
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

3. **Install Unsloth** (for training):
```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
pip install --no-deps "xformers<0.0.27" "trl<0.9.0" peft accelerate bitsandbytes
```

### Running Locally

To test the model locally, you can use the Jupyter notebook:

```bash
jupyter notebook Optometrist_Mistral_7B.ipynb
```

## 🚀 Deployment

### Deploy to Modal

1. **Install Modal**:
```bash
pip install modal
```

2. **Authenticate Modal**:
```bash
modal token new
```

3. **Deploy the application**:
```bash
modal deploy modal_app.py
```

4. **Run locally with Modal**:
```bash
modal serve modal_app.py
```

### Configuration

The deployment uses:
- **GPU**: A10G (configurable in `modal_app.py`)
- **Timeout**: 3600 seconds
- **Scale-down window**: 300 seconds (5 minutes)
- **Max containers**: 10

## 🎓 Training

The model was trained using the following process:

### Training Data

- **Dataset**: `optometrist_10k_cleaned_final.jsonl`
- **Size**: ~10,000 optometry-specific Q&A pairs
- **Format**: JSONL with conversation format

### Training Configuration

```python
training_args = TrainingArguments(
    output_dir="./optometry_finetune",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    warmup_steps=5,
    max_steps=500,
    learning_rate=2e-4,
    fp16=not torch.cuda.is_bf16_supported(),
    bf16=torch.cuda.is_bf16_supported(),
    logging_steps=1,
    optim="adamw_8bit",
    weight_decay=0.01,
    lr_scheduler_type="linear",
    seed=3407,
)
```

### Training Steps

1. Load base model with 4-bit quantization
2. Apply LoRA adapters (rank 16)
3. Fine-tune on optometry dataset
4. Save adapter weights to `Optemetrist_Mistral_7B/`

To retrain the model, open `Optometrist_Mistral_7B.ipynb` and run all cells.

## 📁 Project Structure

```
Optometrist_Mistral_7B/
│
├── modal_app.py                              # Modal deployment script (FastAPI)
├── Optometrist_Mistral_7B.ipynb             # Training notebook
├── requirements.txt                          # Python dependencies
├── optometrist_10k_cleaned_final (1).jsonl  # Training dataset
│
├── Optemetrist_Mistral_7B/                  # Fine-tuned model adapters
│   ├── adapter_config.json
│   ├── adapter_model.safetensors
│   ├── chat_template.jinja
│   ├── README.md
│   ├── special_tokens_map.json
│   ├── tokenizer_config.json
│   ├── tokenizer.json
│   └── tokenizer.model
│
└── __pycache__/                             # Python cache files
```

## 🔧 Technical Details

### Architecture

- **Base Model**: Mistral 7B (7 billion parameters)
- **Fine-tuning**: LoRA adapters (~16M trainable parameters)
- **Inference Optimization**: Unsloth 2x faster inference
- **Quantization**: 4-bit bitsandbytes (reduces memory by ~4x)

### Safety Features

The model includes multi-layer safety validation:

1. **Pre-check validation**: Rejects non-optometry questions before inference
2. **System prompt enforcement**: Clear scope definition in every request
3. **Post-check validation**: Ensures responses stay within optometry domain
4. **Rejection patterns**: Regex-based detection for off-topic queries

### Generation Parameters

```python
max_new_tokens=1024
temperature=0.8       # Focused but natural responses
top_p=0.8            # Nucleus sampling
repetition_penalty=1.2  # Reduces repetition
```

### Performance

- **Inference Time**: ~2-5 seconds per response (cold start: ~30s)
- **Max Context**: 2048 tokens
- **GPU Memory**: ~6-8 GB (4-bit quantization)
- **Throughput**: Scales automatically with demand

## ⚠️ Limitations

1. **Not a replacement for professional optometrists**: This is an educational tool only
2. **Cannot diagnose medical conditions**: Refer to licensed professionals for diagnosis
3. **No emergency advice**: Seek immediate medical attention for eye emergencies
4. **Limited to optometry scope**: Cannot answer about surgical procedures or general medicine
5. **Context window**: Limited to 2048 tokens (approximately 1500 words)

## 📊 Example Questions

**Good Questions**:
- "How do I choose the right contact lens for dry eyes?"
- "What does CYL -1.25 mean on my prescription?"
- "What's the difference between bifocals and progressives?"
- "How often should I replace monthly contact lenses?"

**Rejected Questions**:
- "What are the symptoms of cataracts?" (Medical diagnosis)
- "How is LASIK surgery performed?" (Surgical ophthalmology)
- "What is the capital of France?" (General knowledge)
- "My eye hurts, what should I do?" (Medical emergency)

## 🤝 Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/YourFeature`)
3. Commit your changes (`git commit -m 'Add YourFeature'`)
4. Push to the branch (`git push origin feature/YourFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Unsloth**: For efficient fine-tuning framework
- **Modal**: For serverless GPU deployment
- **Mistral AI**: For the base Mistral 7B model
- **Hugging Face**: For transformers and model hosting

## 📧 Contact

For questions, issues, or collaboration:
- Create an issue on GitHub
- Deploy your own instance using Modal

## 🔗 Links

- [Modal Deployment](https://syedmozamilshah99--optometrist-mistral7b-fastapi-wrapper.modal.run)
- [Unsloth GitHub](https://github.com/unslothai/unsloth)
- [Mistral AI](https://mistral.ai/)
- [Modal Documentation](https://modal.com/docs)

---

**Disclaimer**: This AI assistant is for educational and informational purposes only. Always consult with licensed optometrists or healthcare professionals for medical advice, diagnosis, or treatment.
