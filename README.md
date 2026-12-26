# DocuMind AI - Intelligent Document Assistant

Upload PDF or TXT files, get summaries, and ask questions answered from your documents with page citations.

## Files
| File | What it does |
|---|---|
| `app.py` | The screen (Streamlit). Also starts the backend |
| `styles.py` | Colours, fonts and layout styling |
| `api_client.py` | Sends requests from the screen to the backend |
| `backend.py` | FastAPI endpoints |
| `documents.py` | Reads files, splits them into chunks, saves them |
| `search.py` | Embeddings and FAISS search |
| `ai.py` | Ollama connection, answers with citations, summaries |
| `config.py` | All settings |
| `requirements.txt` | Python packages |
| `run.bat` / `run.sh` | One-step start |
| `.streamlit/config.toml` | Streamlit theme and upload limit |
| `.env.example` | Sample settings |
| `assets/` | Bundled font and its licence |
| `sample_documents/` | Two fictional files for a demo |

## Run on your computer
1. Install Python 3.12 (tick "Add python.exe to PATH") and Ollama (https://ollama.com/download).
2. Unzip, open the `DocuMind-AI` folder, and double-click `run.bat` (macOS/Linux: `./run.sh`).
3. Open http://localhost:8501

Manual start:
```
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
ollama pull qwen3.5:2b-q4_K_M
.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

## Deploy on Streamlit Community Cloud
Ollama cannot run there, so the deployed app uses Ollama Cloud.
1. Create a key at https://ollama.com/settings/keys
2. Push the contents of this folder to a GitHub repository (include `.streamlit`).
3. On https://share.streamlit.io create an app with main file `app.py`.
4. In Advanced settings choose Python 3.12 and add this secret:
```
OLLAMA_API_KEY = "your_key"
```

**Privacy:** there is no login and all visitors share one document library. Do not upload private files to a public deployment. With a cloud key, document text is sent to Ollama's servers.

## Licence notes
Plus Jakarta Sans is under the SIL Open Font License. PyMuPDF is AGPL or commercial.
