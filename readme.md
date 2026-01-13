# 🧠 RAG-Powered Enterprise AI Assistant

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red)
![Docker](https://img.shields.io/badge/DevOps-Docker-2496ED)
![LangChain](https://img.shields.io/badge/Orchestration-LangChain-green)

A full-stack, containerized AI Assistant capable of **Retrieval-Augmented Generation (RAG)**. This application allows users to upload PDF documents and chat with them in real-time, leveraging the **Groq API** for ultra-low latency inference and **SQLite** for persistent session management.

## 🚀 Key Features

* **📄 RAG (Chat with PDF):** Upload documents to a vector store (FAISS) and perform semantic search to answer context-specific questions.
* **💾 Persistent Memory:** Integrated **SQLite** database to save and retrieve chat history across different sessions, resolving the common "refresh data loss" issue in Streamlit.
* **⚡ Real-Time Streaming:** Implements Python generators to stream LLM responses token-by-token, mimicking a production-grade UX.
* **🐳 Dockerized:** Fully containerized with `docker-compose` for consistent deployment across any environment.
* **🧠 Multi-Model Support:** Built on **Llama 3** (via Groq) for high-speed inference.

## 🛠️ Tech Stack

| Component | Technology |
| :--- | :--- |
| **Frontend** | Streamlit |
| **LLM Orchestration** | LangChain (Core/Community) |
| **Vector Database** | FAISS (CPU) |
| **Embeddings** | HuggingFace (`all-MiniLM-L6-v2`) |
| **Backend DB** | SQLite3 |
| **Inference Engine** | Groq API |
| **Containerization** | Docker & Docker Compose |

## 📂 Project Structure

```bash
├── app.py               # Main Streamlit application entry point
├── rag_engine.py        # Logic for PDF processing, splitting, and vector storage
├── database.py          # SQLite handler for saving/loading chat history
├── Dockerfile           # Docker image configuration
├── docker-compose.yml   # Orchestration for the container
├── requirements.txt     # Python dependencies
└── .env                 # API Keys (Not tracked in Git)
