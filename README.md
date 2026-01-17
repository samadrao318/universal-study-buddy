# 🎓 Universal Study Buddy - Production-Grade RAG Application

![LangChain v1.0](https://img.shields.io/badge/LangChain-v1.0+-blue)
![Azure OpenAI](https://img.shields.io/badge/Azure-OpenAI-0078D4)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red)

A production-ready **Retrieval-Augmented Generation (RAG)** application that lets you chat with your content (YouTube videos, PDFs, and web pages) using LangChain v1.0 and Azure OpenAI.

## ✨ Features

- **🎥 YouTube Support**: Extract and chat with video transcripts
- **📄 PDF Support**: Load and search PDF documents
- **🌐 Web Support**: Index and query web page content
- **📚 Smart Citations**: Automatic source attribution for every answer
- **🔐 Azure OpenAI Only**: Enterprise-grade LLM & embeddings
- **💾 Local Vector Store**: Chroma DB for fast retrieval
- **🎯 LCEL Chains**: Modern LangChain v1.0 expression language
- **🛡️ Error Handling**: Comprehensive validation and error management
- **📱 Responsive UI**: Clean Streamlit interface

## 🏗️ Project Structure

```
Universal_Study_Buddy/
├── .env                          # 🔒 Environment variables (SECRET)
├── .gitignore                    # Git ignore patterns
├── requirements.txt              # Python dependencies
├── README.md                     # This file
├── app.py                        # 🖥️ Main Streamlit frontend
│
└── src/                          # 🧠 Backend logic
    ├── __init__.py              # Package initialization
    ├── config.py                # Azure config management
    ├── loaders.py               # YouTube, PDF, Web loaders
    ├── vector_store.py          # ChromaDB & embeddings
    └── rag_engine.py            # LangChain RAG chain
```

## 📋 Prerequisites

- Python 3.9+
- Azure OpenAI account with:
  - API key
  - Endpoint URL
  - LLM deployment (e.g., `gpt-4`, `gpt-35-turbo`)
  - Embedding deployment (e.g., `text-embedding-3-small`)

## 🚀 Quick Start

### 1. Clone & Setup

```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
uv sync
```

### 2. Configure Environment

Create `.env` file in project root:

```env
# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=your-api-key-here
AZURE_OPENAI_ENDPOINT=https://your-resource.openai.azure.com/
AZURE_OPENAI_API_VERSION=2024-02-15-preview
AZURE_DEPLOYMENT_NAME=gpt-4
AZURE_EMBEDDING_DEPLOYMENT_NAME=text-embedding-3-small
```

### 3. Run Application

```bash
uv run streamlit run app.py
```

The app will open at `http://localhost:8501`

## 📚 Usage Guide

### Loading Content

1. **YouTube Video**
   - Paste YouTube URL in sidebar
   - Click "Load YouTube"
   - Transcript extracted automatically with metadata

2. **PDF Document**
   - Upload PDF file via sidebar
   - Click "Load PDF"
   - Document indexed for search

3. **Web Page**
   - Paste URL in sidebar
   - Click "Load Web"
   - Content extracted and indexed

### Asking Questions

Once content is loaded:
1. Type your question in the chat input
2. AI generates response with citations
3. Citations show source (YouTube timestamp, PDF page, Web domain)

### Chat Format

**AI Response Format:**
```
📹 [Video: Title of the video]
Content snippet...

---

📄 [PDF: document.pdf (Page 5)]
Content snippet...

---

🌐 [Web: example.com]
Content snippet...
```

## 🔧 Configuration Details

### Azure OpenAI Deployment Names

**For LLM:**
- `gpt-4o-mini`
- `gpt-4o`
- `gpt-35-turbo`

**For Embeddings:**
- `text-embedding-3-large`
- `text-embedding-3-small`

## 📦 Dependencies

- **LangChain**: v1.0+ (LCEL, modern architecture)
- **Azure OpenAI**: Latest SDK
- **Chroma**: Vector database
- **Streamlit**: UI framework
- **PyPDF**: PDF processing
- **YouTube Transcript API**: Transcript extraction

See `pyproject.toml` for full list.

## 🏗️ Architecture

### Backend Flow

```
┌─────────────────┐
│  User Input     │
│ (URL/File/URL)  │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ UniversalLoader │ (src/loaders.py)
│ - YouTube       │
│ - PDF           │
│ - Web           │
└────────┬────────┘
         │
         v
┌──────────────────────┐
│ VectorStoreManager   │ (src/vector_store.py)
│ - Split documents    │
│ - Create embeddings  │
│ - Index in Chroma    │
└────────┬─────────────┘
         │
         v
┌─────────────────────┐
│   RAG Engine        │ (src/rag_engine.py)
│ - Create chain      │
│ - Retrieve context  │
│ - Generate response │
│ - Add citations     │
└────────┬────────────┘
         │
         v
┌──────────────────┐
│  Streamlit UI    │ (app.py)
│  - Display chat  │
│  - Manage state  │
│  - User interact │
└──────────────────┘
```

### LangChain LCEL Chain

```python
rag_chain = (
    RunnableParallel(
        context=retriever,
        question=RunnablePassthrough()
    )
    | format_documents
    | prompt_template
    | llm
    | StrOutputParser()
)
```

## 🔐 Security

- `.env` file NOT committed to git (add to `.gitignore`)
- API keys loaded from environment only
- No sensitive data logged
- Pydantic validation for config

## ⚠️ Error Handling

The application handles:

- Missing environment variables
- Invalid Azure credentials
- Invalid YouTube/Web URLs
- Unreadable PDFs
- Empty documents
- LLM timeout
- Vector store initialization failure

Each error displays user-friendly message with guidance.

## 🧪 Testing

### Test YouTube Loading
```bash
# Use public YouTube video
https://www.youtube.com/watch?v=dQw4w9WgXcQ
```

### Test PDF Loading
```bash
# Upload any PDF file
# Ensure it's text-based (not image-only)
```

### Test Web Loading
```bash
# Use any public website
https://en.wikipedia.org/wiki/Artificial_intelligence
```

## 🚨 Troubleshooting

### "Missing env vars" Error
- Check `.env` file exists
- Verify all 5 required variables are set
- Restart Streamlit app

### "Azure OpenAI initialization failed"
- Verify API key is correct
- Check endpoint URL format (must start with `https://`)
- Verify deployment names match Azure portal

### "No transcript found for this video"
- Video must have captions enabled
- Some videos restrict transcript access
- Try different video

### "PDF loading failed"
- PDF must be text-based, not scanned images
- Use OCR tool first if needed
- Check file isn't corrupted

## 📊 Performance

- **Chunk Size**: 1000 tokens (optimal for RAG)
- **Chunk Overlap**: 200 tokens (maintain context)
- **Retrieval K**: 5 documents (balance speed & relevance)
- **Temperature**: 0.7 (balance creativity & consistency)

## 🔄 Development

### Adding New Source Type

1. Add loader method to `UniversalLoader` in `src/loaders.py`
2. Add UI option in `app.py` sidebar
3. Follow same pattern: load → split → index

### Customizing RAG Prompt

Edit system prompt in `src/rag_engine.py`:
```python
system_prompt = """Your custom prompt here..."""
```

## 📝 Environment Variables Reference

| Variable | Required | Example | Description |
|----------|----------|---------|-------------|
| `AZURE_OPENAI_API_KEY` | Yes | `abc123...` | Azure API key |
| `AZURE_OPENAI_ENDPOINT` | Yes | `https://res.openai.azure.com/` | Azure endpoint |
| `AZURE_OPENAI_API_VERSION` | Yes | `2024-02-15-preview` | API version |
| `AZURE_DEPLOYMENT_NAME` | Yes | `gpt-4` | LLM deployment |
| `AZURE_EMBEDDING_DEPLOYMENT_NAME` | Yes | `text-embedding-3-small` | Embedding deployment |

## 📄 License

MIT License - See LICENSE file for details

## 👨‍💻 Contributing

Contributions welcome! Please:
1. Fork repository
2. Create feature branch
3. Submit pull request

## 🤝 Support

For issues or questions:
- Check troubleshooting section
- Review error messages carefully
- Verify Azure setup
- Check internet connection

## 📚 Resources

- [LangChain Documentation](https://docs.langchain.com)
- [Azure OpenAI Documentation](https://learn.microsoft.com/en-us/azure/ai-services/openai/)
- [Streamlit Documentation](https://docs.streamlit.io)
- [Chroma Vector Database](https://www.trychroma.com)

---

**Made with ❤️ for knowledge seekers everywhere** 🎓