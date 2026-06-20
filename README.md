# Universal AI Memory Layer

Local-first multi-LLM chat application based on the build guide in this folder.

## Phase 1 Scope

- React + Vite chat UI with model selector, session sidebar, and settings modal.
- FastAPI backend with a streaming `/api/chat` endpoint.
- Dynamic LLM routing for OpenAI, Anthropic, and Gemini using user-provided API keys.
- Server-Sent Events streaming from backend to frontend.
- Local SQLite storage for settings, sessions, and messages.
- PyInstaller entry point for packaging the backend plus built frontend.

## Development

Backend:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

Frontend:

```powershell
cd frontend
npm install
npm run dev
```

The frontend expects the API at `http://127.0.0.1:8000`.

## Packaging

Build the frontend first:

```powershell
cd frontend
npm install
npm run build
```

Then package the desktop server:

```powershell
cd ..\backend
pip install -r requirements.txt
pyinstaller desktop.spec
```

The executable serves the React build and FastAPI API locally.
