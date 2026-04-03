# Thorax AI Research

Dual-view X-ray diagnostic system with 3D holographic lung visualization and Grad-CAM explainability.

## Prerequisites

- Python 3.10+
- Node.js 18+

## Setup

```bash
# Create virtual environment and install dependencies
python -m venv .venv
source .venv/Scripts/activate   # Windows (Git Bash)
# source .venv/bin/activate     # Linux/macOS
pip install -r backend/requirements.txt

# Install frontend dependencies
cd frontend && npm install && cd ..
```

## Running

**Option 1 — Setup scripts (starts both services):**

```bash
# Windows (PowerShell)
.\setup.ps1

# Git Bash / Linux / macOS
./setup.sh
```

**Option 2 — Start manually in two terminals:**

```bash
# Terminal 1 — Backend (FastAPI on port 8000)
source .venv/Scripts/activate
python backend/main.py

# Terminal 2 — Frontend (Next.js on port 3000)
cd frontend
npm run dev
```

- **Frontend:** http://localhost:3000
- **Backend API:** http://localhost:8000
- **API Docs:** http://localhost:8000/docs

## Stopping

```bash
# Windows (PowerShell)
.\teardown.ps1

# Git Bash / Linux / macOS
./teardown.sh
```

The teardown script kills both services and all child processes. If processes remain, close the terminal windows or run the teardown script again.

## Project Structure

```
backend/
  main.py             FastAPI server — prediction & Grad-CAM endpoint
  model.py            Model training orchestration
  train.py            Fine-tuning DenseNet on CheXpert
frontend/
  src/app/page.tsx    Main UI — upload X-rays, view results
  src/components/
    Thorax3DViewer.tsx 3D lung model viewer (Three.js / React Three Fiber)
  public/models/      GLB lung model for 3D visualization
```
