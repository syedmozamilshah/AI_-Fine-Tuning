# Optician Mistral 7B - AI Assistant for Eyewear Professionals

A specialized AI assistant fine-tuned on Mistral 7B for opticians, providing expert guidance on eyeglasses, lenses, prescriptions, and frame fitting. This model is deployed on Modal.com for scalable, serverless inference.

## 🎯 Overview

This project implements a domain-specific chatbot trained to assist with optician-related queries while maintaining strict boundaries to avoid providing medical advice. The model is optimized for:

- **Eyeglass prescriptions**: Reading and interpreting lens specifications (sphere, cylinder, axis, ADD, prism)
- **Lens types**: Single vision, bifocal, trifocal, progressive lenses
- **Frame selection & fitting**: Guidance on choosing and adjusting frames
- **Lens materials & coatings**: CR-39, polycarbonate, high-index, AR coatings, blue light protection
- **Measurements**: Pupillary distance (PD), segment height, frame dimensions
- **Troubleshooting**: Common eyeglass issues and solutions

### What This Model Does NOT Do

The model is explicitly trained to **reject** queries about:
- Eye symptoms, diseases, or medical conditions
- Eye exams, testing, or diagnosis
- Eye health questions requiring medical expertise
- General knowledge questions unrelated to opticianry

## 🚀 Live API

The model is deployed as a serverless API on Modal.com:

**Endpoint**: `https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run`

### Quick Test

```bash
curl -X POST "https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "How do single vision and progressive lenses differ?"}
    ]
  }'
```

### Health Check

```bash
curl "https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run/health"
```

## 📋 API Usage

### Request Format

The API accepts multi-turn conversations using the following schema:

```json
{
  "messages": [
    {"role": "user", "content": "What does SPH mean on my prescription?"},
    {"role": "assistant", "content": "SPH stands for Sphere..."},
    {"role": "user", "content": "What about CYL?"}
  ]
}
```

### Response Format

```json
{
  "response": "CYL stands for Cylinder, which measures the lens power needed to correct astigmatism..."
}
```

### Example Queries

#### 1. Understanding Prescriptions
```bash
curl -X POST "https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "How do I read my eyeglass prescription?"}
    ]
  }'
```

#### 2. Lens Recommendations
```bash
curl -X POST "https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What are the benefits of high-index lenses?"}
    ]
  }'
```

#### 3. Multi-turn Conversation
```bash
curl -X POST "https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [
      {"role": "user", "content": "What is pupillary distance?"},
      {"role": "assistant", "content": "Pupillary distance (PD) is the measurement between your pupils..."},
      {"role": "user", "content": "How do I measure it?"}
    ]
  }'
```

## 🏗️ Architecture

### Model Details

- **Base Model**: Mistral 7B (4-bit quantized)
- **Fine-tuning Method**: LoRA (Low-Rank Adaptation) via Unsloth
- **Training Data**: 10,000 optician-specific conversations (enhanced dataset)
- **Max Sequence Length**: 2048 tokens
- **Deployment**: Modal.com serverless GPU infrastructure

### Tech Stack

- **Framework**: Unsloth (optimized inference)
- **API**: FastAPI + Uvicorn
- **Deployment**: Modal.com (A10G GPU)
- **Quantization**: 4-bit (bitsandbytes)
- **Inference Optimization**: Unsloth's fast inference mode

## 🛠️ Local Development

### Prerequisites

- Python 3.11+
- CUDA-compatible GPU (for local inference)
- Modal account (for deployment)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd Optician_Mistral7b
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Install Unsloth:
```bash
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
```

### Project Structure

```
Optician_Mistral7b/
├── modal_app.py                              # Modal deployment script
├── Optician_mistral7b.ipynb                  # Training notebook
├── optician_10000_clean_enhanced.jsonl       # Training dataset
├── payload_optician.json                     # Example API payload
├── requirements.txt                          # Python dependencies
└── optician_Mistral7B/                       # Fine-tuned model weights
    ├── adapter_config.json                   # LoRA configuration
    ├── adapter_model.safetensors             # LoRA weights
    ├── tokenizer.json                        # Tokenizer files
    └── ...
```

## 🚢 Deployment

### Deploy to Modal

1. Install Modal CLI:
```bash
pip install modal
```

2. Authenticate:
```bash
modal token new
```

3. Deploy the app:
```bash
modal deploy modal_app.py
```

4. Your API endpoint will be generated automatically.

### Configuration

The deployment uses the following Modal settings:

- **GPU**: A10G (configurable in `modal_app.py`)
- **Timeout**: 3600 seconds
- **Scale-down Window**: 300 seconds (5 minutes)
- **Max Containers**: 10
- **Python Version**: 3.11

## 🔧 Model Training

The model was fine-tuned using the notebook `Optician_mistral7b.ipynb` with:

- **Dataset**: 10,000 optician-specific Q&A pairs
- **Split**: 90/10 train/validation
- **Technique**: LoRA fine-tuning with Unsloth
- **Chat Template**: Mistral format with system prompt enforcement

### Training Features

- **System Prompt**: Enforces strict optician-only responses
- **Validation Layers**: Pre and post-generation checks for non-optician queries
- **Temperature**: 0.3 (focused, deterministic responses)
- **Repetition Penalty**: 1.2 (reduces repetitive answers)

## 🔒 Safety & Limitations

### Built-in Safeguards

1. **Pre-validation**: Detects and rejects non-optician questions before generation
2. **System Prompt**: Enforces domain boundaries during generation
3. **Post-validation**: Verifies response appropriateness after generation
4. **Rejection Patterns**: Identifies medical, symptom-based, and general knowledge queries

### Rejection Message

For out-of-scope questions, the model responds:
> "I can only answer questions about eyeglasses, lenses, prescriptions, and frame fitting. For eye health or symptoms, please consult an optometrist or ophthalmologist."

### Limitations

- **Not for medical diagnosis**: Does not replace professional eye care
- **Domain-specific**: Limited to optician-related topics
- **Language**: Primarily trained on English optician terminology
- **Prescription interpretation**: Provides information but doesn't replace professional fitting

## 📊 Performance

- **Inference Time**: ~2-5 seconds per request (cold start: ~30 seconds)
- **Max Tokens**: 512 per response
- **Concurrency**: Up to 10 concurrent containers
- **Auto-scaling**: Scales to zero after 5 minutes of inactivity

## 🧪 Testing

Sample test payload is provided in `payload_optician.json`:

```bash
curl -X POST "https://syedmozamilshah99--optician-mistral7b-fastapi-wrapper.modal.run/chat" \
  -H "Content-Type: application/json" \
  -d @payload_optician.json
```

## 📝 Use Cases

1. **Customer Education**: Help customers understand their prescriptions
2. **Training Tool**: Assist new opticians in learning terminology
3. **Quick Reference**: Fast answers to common optician questions
4. **Product Recommendations**: Guide lens and frame selection
5. **Troubleshooting**: Help resolve common eyewear issues

## 🤝 Contributing

This project is part of a Final Year Project (FYP). For questions or contributions, please contact the project maintainer.

## 📄 License

[Specify your license here]

## 🙏 Acknowledgments

- **Unsloth**: For optimized training and inference
- **Modal**: For serverless GPU infrastructure
- **Mistral AI**: For the base model
- **Hugging Face**: For transformers library

## 📞 Support

For issues or questions:
- Check the `/health` endpoint for API status
- Review the training notebook for model details
- Refer to Modal documentation for deployment issues

---

**Note**: This is an AI assistant tool and should not replace professional optician or optometrist consultation. Always verify critical information with qualified eye care professionals.
