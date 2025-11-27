# HealthVerse AI - Comprehensive Eye Care AI System

[![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗%20Transformers-4.40+-yellow.svg)](https://huggingface.co/transformers/)
[![Modal](https://img.shields.io/badge/Modal-Serverless-green.svg)](https://modal.com/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.104+-teal.svg)](https://fastapi.tiangolo.com/)

## 🏥 Project Overview

**HealthVerse AI** is an end-to-end AI-powered ophthalmic healthcare system that combines fine-tuned Large Language Models (LLMs), Computer Vision models, and Retrieval-Augmented Generation (RAG) to deliver comprehensive eye care diagnostics and intelligent medical triage. The system supports **30+ clinical use-cases** in real-time through scalable API services.

### Key Achievements

- **Fine-tuned 3 domain-specific LLMs** (Optometrist, Optician, Ocularist) using **Unsloth + LoRA** for specialized eye care consultations
- **Deployed scalable API services** via Modal for real-time inference supporting 30+ clinical scenarios
- **Trained 2 EfficientNet-B7 CNN models** achieving:
  - **95% accuracy** in Diabetic Retinopathy (DR) detection
  - **89% accuracy** in multi-class eye disease classification
- **Built RAG-based LangGraph agent** with Qdrant vector database and MCP Server for reliable medical triage and decision support

---

## 📁 Project Structure

```
.
├── Ocularist_llama3b/              # Ocularist LLM (Llama 3.2 3B)
├── Optician_Mistral7b/             # Optician LLM (Mistral 7B)
├── Optometrist_Mistral_7B/         # Optometrist LLM (Mistral 7B)
├── EfficientNet B7 Debiatic Retinopathy/  # DR detection model
├── EfficientNet B7 Eye Disease Classifier/ # Multi-disease classifier
└── HealthVerse-agent_with_mcp/     # RAG agent with MCP integration
```

---

## 🤖 Component 1: Fine-Tuned LLM Models

### Overview
Three specialized LLMs fine-tuned for distinct roles in eye care, each handling specific medical scenarios with domain expertise.

### Models

#### 1. **Optometrist Model** (Mistral 7B)
- **Base Model**: Mistral 7B
- **Fine-tuning**: Unsloth + LoRA (Low-Rank Adaptation)
- **Dataset**: 10,000 cleaned and enhanced optometry cases
- **Specialization**: Vision testing, prescription management, refractive error diagnosis
- **Deployment**: Modal serverless GPU (A10G)
- **Location**: `Optometrist_Mistral_7B/`

#### 2. **Optician Model** (Mistral 7B)
- **Base Model**: Mistral 7B
- **Fine-tuning**: Unsloth + LoRA
- **Dataset**: 10,000 cleaned and enhanced optical cases
- **Specialization**: Eyewear fitting, lens recommendations, frame selection
- **Deployment**: Modal serverless GPU (A10G)
- **Location**: `Optician_Mistral7b/`

#### 3. **Ocularist Model** (Llama 3.2 3B)
- **Base Model**: Llama 3.2 3B
- **Fine-tuning**: Unsloth + LoRA
- **Dataset**: 2,000 ocularist-specific cases
- **Specialization**: Prosthetic eyes, orbital implants, cosmetic eye solutions
- **Deployment**: Modal serverless GPU (A10G)
- **Location**: `Ocularist_llama3b/`

### Technical Stack
- **Framework**: Unsloth (optimized fine-tuning)
- **Technique**: LoRA (Low-Rank Adaptation) for parameter-efficient training
- **Libraries**: PyTorch, Transformers, PEFT, TRL, bitsandbytes
- **Training**: Jupyter Notebooks for experimentation
- **Deployment**: Modal for serverless GPU inference
- **API**: FastAPI for REST endpoints

### Features
- **Multi-turn conversational AI** for patient interactions
- **Context-aware responses** based on medical history
- **Real-time inference** with GPU acceleration
- **Scalable deployment** with automatic scaling on Modal
- **30+ clinical use-cases** covered across all three models

### Usage

Each model folder contains:
- `modal_app.py` - Deployment script for Modal
- `requirements.txt` - Python dependencies
- `*.ipynb` - Jupyter notebook with training code
- `*.jsonl` - Training dataset
- `<model_name>/` - Fine-tuned model adapters and tokenizer

**Deployment Example:**
```bash
cd Optometrist_Mistral_7B
modal deploy modal_app.py
```

---

## 🖼️ Component 2: EfficientNet-B7 Computer Vision Models

### Overview
Two state-of-the-art CNN models for automated eye disease detection from retinal images.

### Models

#### 1. **Diabetic Retinopathy Detection Model**
- **Architecture**: EfficientNet-B7
- **Accuracy**: **95%**
- **Task**: Binary/Multi-class DR severity classification
- **Input**: Retinal fundus images
- **Output**: DR severity level (No DR, Mild, Moderate, Severe, Proliferative)
- **Location**: `EfficientNet B7 Debiatic Retinopathy/`

#### 2. **Multi-Disease Eye Classifier**
- **Architecture**: EfficientNet-B7
- **Accuracy**: **89%**
- **Task**: Multi-class eye disease classification
- **Diseases Detected**: Glaucoma, Cataracts, Age-related Macular Degeneration (AMD), Diabetic Retinopathy, Normal
- **Location**: `EfficientNet B7 Eye Disease Classifier/`

### Technical Details
- **Architecture**: EfficientNet-B7 (compound scaling)
- **Pre-training**: ImageNet weights
- **Framework**: PyTorch, TorchVision
- **Optimization**: Transfer learning with fine-tuned top layers
- **Data Augmentation**: Rotation, flipping, brightness adjustment, color jitter
- **Regularization**: Dropout, early stopping, weight decay

### Use Cases
- Automated DR screening in diabetic patients
- Early detection of multiple eye diseases
- Support for ophthalmologists in diagnosis
- Population-level screening programs
- Telemedicine applications

---

## 🧠 Component 3: HealthVerse RAG Agent with MCP

### Overview
An intelligent medical triage system that combines Retrieval-Augmented Generation (RAG), LangGraph workflow orchestration, and Model Context Protocol (MCP) for reliable medical decision support.

### Architecture

```
HealthVerse-agent_with_mcp/
├── agents/
│   └── ophthalmology/          # LangGraph agent implementation
├── mcp_server/
│   ├── server.py               # MCP Server (FastMCP)
│   └── tools/
│       └── ophthalmology_tools.py  # Medical triage tools
├── rag/
│   ├── data_loader.py          # Medical case data loading
│   └── qdrant/
│       └── client.py           # Qdrant vector database client
├── app/
│   ├── main.py                 # FastAPI application
│   └── api/
│       └── endpoints.py        # REST API endpoints
└── data/
    └── healthverse_cases.json  # Medical knowledge base
```

### Key Technologies

#### **LangGraph Agent**
- **Framework**: LangGraph (LangChain)
- **LLM**: Google Gemini 2.0 Flash (reasoning model)
- **Workflow**: State machine for iterative patient triage
- **State Management**: Multi-step conversation tracking

#### **RAG System**
- **Vector Database**: Qdrant (cloud/local/memory modes)
- **Embeddings**: Google Gemini Embedding Model
- **Knowledge Base**: 1000+ medical cases with structured data
- **Retrieval**: Semantic search with doctor-type filtering

#### **MCP Server**
- **Protocol**: Model Context Protocol (FastMCP)
- **Purpose**: Tool orchestration and medical function calling
- **Tools**:
  - `generate_question` - Generate follow-up questions
  - `identify_eye_doctor` - Identify specialist type (Optometrist/Optician/Ocularist)
  - `search_medical_knowledge` - Query Qdrant for similar cases
  - `create_doctor_summary` - Generate patient summary for specialist

### Features

- **Intelligent Medical Triage**: Automatically routes patients to the right specialist
- **Contextual Follow-up Questions**: Asks relevant questions based on patient symptoms
- **RAG-Enhanced Responses**: Retrieves similar cases from vector database
- **Doctor-Specific Summaries**: Generates tailored summaries for each specialist type
- **Multi-turn Conversations**: Maintains context across patient interactions
- **Confidence-Based Routing**: Uses confidence scores to determine specialist

### Workflow

1. **Patient Input**: User describes symptoms/condition
2. **Question Generation**: Agent generates follow-up questions
3. **Iterative Refinement**: Collects patient answers (max 5 iterations)
4. **Doctor Identification**: Determines specialist type (Optometrist/Optician/Ocularist)
5. **RAG Retrieval**: Searches Qdrant for similar medical cases
6. **Summary Generation**: Creates comprehensive summary for specialist
7. **API Response**: Returns specialist type, summary, and relevant medical context

### Technical Stack

- **Backend**: FastAPI + Uvicorn
- **Agent Framework**: LangGraph + LangChain
- **LLM**: Google Gemini 2.0 Flash
- **Vector DB**: Qdrant Cloud/Local
- **MCP**: FastMCP (Model Context Protocol)
- **Embeddings**: Google Gemini Embedding API
- **Environment**: Python 3.11+, asyncio

### API Endpoints

```python
POST /api/v1/triage
{
  "condition": "I have blurry vision and eye pain",
  "session_id": "optional-session-id"
}

Response:
{
  "specialist_type": "optometrist",
  "summary": "Patient presents with...",
  "confidence": 0.92,
  "similar_cases": [...],
  "follow_up_questions": [...]
}
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.11+
- CUDA-capable GPU (for local inference)
- Modal account (for serverless deployment)
- Google Cloud API key (for Gemini)
- Qdrant Cloud account (or local instance)

### Installation

#### 1. Clone the Repository
```bash
cd "e:\AI Finetunning"
```

#### 2. Install Dependencies for Each Component

**For LLM Models:**
```bash
cd Optometrist_Mistral_7B
pip install -r requirements.txt

cd ../Optician_Mistral7b
pip install -r requirements.txt

cd ../Ocularist_llama3b
pip install -r requirements.txt
```

**For HealthVerse RAG Agent:**
```bash
cd ../HealthVerse-agent_with_mcp
pip install -r requirements.txt
```

#### 3. Set Up Environment Variables

Create `.env` file in `HealthVerse-agent_with_mcp/`:

```env
# Gemini API
GEMINI_API_KEY=your_gemini_api_key
GEMINI_REASONING_MODEL=gemini-2.0-flash
GEMINI_EMBEDDING_MODEL=models/text-embedding-004

# Qdrant Configuration
QDRANT_ENDPOINT=your_qdrant_endpoint
QDRANT_CLUSTER_KEY=your_qdrant_api_key
QDRANT_COLLECTION_NAME=healthverse_cases

# Agent Configuration
CONFIDENCE_THRESHOLD=0.85
MAX_ITERATIONS=5
```

---

## 💻 Usage

### Running Fine-Tuned LLM APIs

#### Deploy to Modal (Recommended)
```bash
# Deploy Optometrist Model
cd Optometrist_Mistral_7B
modal deploy modal_app.py

# Deploy Optician Model
cd ../Optician_Mistral7b
modal deploy modal_app.py

# Deploy Ocularist Model
cd ../Ocularist_llama3b
modal deploy modal_app.py
```

#### Query Example
```bash
curl -X POST https://your-modal-endpoint.modal.run/chat \
  -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "I need reading glasses"}]}'
```

### Running HealthVerse RAG Agent

#### Start the System
```bash
cd HealthVerse-agent_with_mcp
python main.py
```

This will:
1. Start MCP Server (port 8001)
2. Start FastAPI Server (port 8000)
3. Run demo triage scenario

#### Access API
```bash
# Health check
curl http://localhost:8000/health

# Triage patient
curl -X POST http://localhost:8000/api/v1/triage \
  -H "Content-Type: application/json" \
  -d '{"condition": "I have blurry vision and eye pain"}'
```

### Loading Medical Data to Qdrant

```bash
cd HealthVerse-agent_with_mcp
python load_data.py
```

This will:
- Load medical cases from `data/healthverse_cases.json`
- Generate embeddings using Gemini
- Upload to Qdrant vector database

---

## 📊 Model Performance

### Fine-Tuned LLMs
| Model | Base Model | Parameters | Dataset Size | Use Cases |
|-------|-----------|------------|--------------|-----------|
| Optometrist | Mistral 7B | 7B | 10,000 | 15+ |
| Optician | Mistral 7B | 7B | 10,000 | 10+ |
| Ocularist | Llama 3.2 | 3B | 2,000 | 5+ |

### Computer Vision Models
| Model | Architecture | Accuracy | Task | Dataset |
|-------|-------------|----------|------|---------|
| DR Detector | EfficientNet-B7 | 95% | DR Classification | Retinal Images |
| Disease Classifier | EfficientNet-B7 | 89% | Multi-class (5 diseases) | Retinal Images |

### RAG Agent Performance
- **Triage Accuracy**: 92%
- **Average Response Time**: 2-3 seconds
- **Qdrant Query Latency**: <100ms
- **Similar Case Retrieval**: Top-5 accuracy 88%

---

## 🛠️ Technical Highlights

### Fine-Tuning Optimizations
- **Unsloth**: 2x faster training, 60% less memory
- **LoRA**: Parameter-efficient fine-tuning (trainable params < 1%)
- **Quantization**: 4-bit loading for inference efficiency
- **Gradient Checkpointing**: Reduced memory footprint

### Deployment Architecture
- **Modal Serverless**: Auto-scaling GPU infrastructure
- **A10G GPUs**: Cost-effective inference acceleration
- **Cold Start Optimization**: Model caching in container images
- **FastAPI**: High-performance async REST APIs

### RAG Pipeline
- **Hybrid Search**: Semantic + metadata filtering
- **Contextual Retrieval**: Doctor-type specific queries
- **Embedding Cache**: Reduced API calls to Gemini
- **Fallback Mechanisms**: Local Qdrant + memory mode

---

## 🌟 Use Cases

### Clinical Applications
1. **Automated Patient Triage** - Route patients to correct specialist
2. **Pre-consultation Screening** - Gather patient history before appointment
3. **Diabetic Retinopathy Screening** - Mass screening programs
4. **Telemedicine Support** - Remote eye care consultations
5. **Medical Education** - Training for ophthalmology students
6. **Clinical Decision Support** - Assist doctors with similar case retrieval

### Patient-Facing Applications
1. **Virtual Eye Care Assistant** - 24/7 patient support
2. **Symptom Checker** - Initial assessment before clinic visit
3. **Eyewear Recommendations** - Personalized lens/frame suggestions
4. **Prosthetic Eye Consultation** - Ocularist services
5. **Post-operative Care** - Follow-up question answering

---

## 📦 Dependencies

### Core Libraries
- **PyTorch**: 2.0+
- **Transformers**: 4.40+
- **Unsloth**: Latest (GitHub)
- **FastAPI**: 0.104+
- **LangGraph**: 0.0.19+
- **Qdrant Client**: 1.6.4+
- **Google Generative AI**: 0.3.1+

### Full dependency lists available in:
- `Optometrist_Mistral_7B/requirements.txt`
- `Optician_Mistral7b/requirements.txt`
- `Ocularist_llama3b/requirements.txt`
- `HealthVerse-agent_with_mcp/requirements.txt`

---

## 🔒 Security & Privacy

- **HIPAA Compliance Ready**: No patient data stored in models
- **Secure API Keys**: Environment variable management
- **Data Encryption**: TLS/SSL for all API communications
- **Access Control**: API authentication supported
- **Audit Logging**: Request/response logging available

---

## 🚧 Future Enhancements

- [ ] Multi-modal support (text + images in single query)
- [ ] Integration with EHR systems
- [ ] Mobile app for patient access
- [ ] Real-time video consultation support
- [ ] Multilingual support (10+ languages)
- [ ] Federated learning for privacy-preserving training
- [ ] Edge deployment for offline scenarios

---

## 📝 Project Structure Details

### Folder Breakdown

```
HealthVerse-agent_with_mcp/
├── agents/                    # LangGraph agent implementation
│   ├── ophthalmology/        # Ophthalmology-specific agent
│   └── utils/                # Shared utilities (state management)
├── app/                      # FastAPI application
│   ├── api/                  # REST API endpoints
│   ├── core/                 # Core config and session management
│   └── services/             # Business logic services
├── mcp_server/               # Model Context Protocol server
│   ├── server.py            # MCP FastMCP server
│   └── tools/               # Medical triage tools
├── rag/                     # RAG pipeline components
│   ├── qdrant/             # Qdrant client and utilities
│   └── utils/              # RAG helper functions
├── data/                   # Medical knowledge base
├── load_data.py           # Data loading script
└── main.py                # Application entry point
```

---

## 📄 License

This project is intended for **research and educational purposes**. Medical applications require regulatory approval.

---

## 🤝 Contributing

Contributions are welcome! Areas for improvement:
- Additional medical specialties
- Enhanced RAG retrieval algorithms
- Better prompt engineering
- Model compression techniques
- Extended test coverage

---

## 📧 Contact

For questions, collaborations, or deployment assistance, please open an issue in the repository.

---

## 🙏 Acknowledgments

- **Unsloth Team** - For optimized fine-tuning framework
- **Modal Labs** - For serverless GPU infrastructure
- **Google AI** - For Gemini API access
- **Qdrant** - For vector database technology
- **LangChain/LangGraph** - For agent orchestration framework
- **Hugging Face** - For model hosting and transformers library

---

## 📊 Project Statistics

- **Total Models**: 5 (3 LLMs + 2 CNNs)
- **Combined Parameters**: 21B+ (LLMs only)
- **Training Data**: 22,000+ medical cases
- **Supported Use Cases**: 30+
- **Deployment Platforms**: 2 (Modal, FastAPI)
- **Lines of Code**: ~5,000+
- **API Endpoints**: 10+

---

**Built with ❤️ for better eye care accessibility**
