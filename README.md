# 📄 DocuMind AI - Intelligent Document Assistant

Upload PDF or TXT files, get automatic summaries, and ask questions answered from your own documents with page citations.

## Features
- Upload multiple PDF and TXT files
- Automatic summary, key topics, takeaways, dates and facts
- Chat with your documents, including follow-up questions
- Sources with file name, page number and relevance score
- Free: a built-in engine needs no API key, account or credits
- Optional: Groq free plan for written answers

## Tech stack
Python, Streamlit, FastAPI, Pydantic, Sentence Transformers (`all-MiniLM-L6-v2`), FAISS, PyMuPDF, Groq free plan (optional)

## How it works
```mermaid
flowchart LR
  A[Upload file] --> B[Extract text]
  B --> C[Split into chunks]
  C --> D[Embeddings]
  D --> E[FAISS index]
  Q[Question] --> E
  E --> F[Best passages]
  F --> G[Built-in engine or Groq]
  G --> H[Answer with citations]
```
This method is called retrieval-augmented generation (RAG). Search combines meaning (65%) and keyword matching (35%).

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit screen; also starts the backend |
| `styles.py` | Theme and layout |
| `api_client.py` | Calls the backend |
| `backend.py` | FastAPI endpoints |
| `documents.py` | Reading, chunking and saving documents |
| `search.py` | Embeddings and FAISS search |
| `ai.py` | Answers, summaries and the optional Groq connection |
| `local_ai.py` | Built-in free engine |
| `config.py` | Settings |

## Run locally (Windows)
Install [Python 3.12](https://www.python.org/downloads/), then:

```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```
Or double-click `run.bat` (macOS/Linux: `bash run.sh`).

- App: http://localhost:8501
- **Live demo:** [https://documind-ai-fd2x8gje7jmnh4whhmivbx.streamlit.app/](https://documind-ai-kqnru8naqo6y3rbdjr3pby.streamlit.app/)
- API docs: http://127.0.0.1:8000/docs

## Deploy free on Streamlit Community Cloud
1. Push these files to GitHub.
2. Create an app on https://share.streamlit.io with main file `app.py` and Python 3.12.
3. Deploy. No secrets are needed.

### Optional: written answers
Create a key at https://console.groq.com/keys (no card) and add it under the app's Secrets:
```
GROQ_API_KEY = "your_key"
```
If Groq is busy or its free limit is used up, the app falls back to the built-in engine.

There is no login and all visitors share one document library, so do not upload private files. With a Groq key, document text is sent to Groq's servers.

## Limitations
- The built-in engine quotes sentences from your document; it does not rephrase or reason
- Scanned PDFs and images are not read
- Answers can be wrong, so check the sources
- Single shared library, no user accounts

## Licence notes
The bundled Plus Jakarta Sans font is under the SIL Open Font License. PyMuPDF is AGPL or commercial.
