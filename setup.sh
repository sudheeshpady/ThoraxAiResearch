#!/bin/bash

echo "Starting VisiMed-ML Services..."
mkdir -p .pids

# 1. Start the Backend
echo "Starting FastAPI Backend (Port 8000)..."
source .venv/Scripts/activate && python backend/main.py &
BACKEND_PID=$!
echo $BACKEND_PID > .pids/backend.pid
echo "  Backend PID: $BACKEND_PID"

# 2. Start the Frontend
echo "Starting Next.js Frontend (Port 3000)..."
cd frontend
npm run dev &
FRONTEND_PID=$!
echo $FRONTEND_PID > ../.pids/frontend.pid
cd ..
echo "  Frontend PID: $FRONTEND_PID"

echo ""
echo "Services launched."
echo "  Backend:  http://localhost:8000"
echo "  Frontend: http://localhost:3000"
echo ""
echo "Run ./teardown.sh to stop all services."
