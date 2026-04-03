#!/bin/bash

echo "Stopping VisiMed-ML services..."

# Kill by saved PIDs first (most reliable)
if [ -f .pids/backend.pid ]; then
    BPID=$(cat .pids/backend.pid)
    if kill -0 $BPID 2>/dev/null; then
        echo "Killing backend (PID $BPID) and children..."
        taskkill //F //T //PID $BPID 2>/dev/null || kill -9 $BPID 2>/dev/null || true
    fi
    rm .pids/backend.pid
fi

if [ -f .pids/frontend.pid ]; then
    FPID=$(cat .pids/frontend.pid)
    if kill -0 $FPID 2>/dev/null; then
        echo "Killing frontend (PID $FPID) and children..."
        taskkill //F //T //PID $FPID 2>/dev/null || kill -9 $FPID 2>/dev/null || true
    fi
    rm .pids/frontend.pid
fi

# Fallback: kill by port
for PORT in 8000 3000 3001; do
    PID=$(netstat -ano 2>/dev/null | grep "LISTENING" | grep ":${PORT}" | awk '{print $5}' | head -n 1)
    if [ ! -z "$PID" ]; then
        echo "Killing leftover process on port $PORT (PID $PID)..."
        taskkill //F //T //PID $PID 2>/dev/null || true
    fi
done

rmdir .pids 2>/dev/null || true

echo "Teardown complete!"
