#!/bin/bash
# Supervisor for the custom WS engine.
# NOTE: llama-server Hy-MT3 on :8180 is managed separately (CUDA build, GPU offload).
cd /home/shemhazai/Projects/sugoi-engine

while true; do
  .venv/bin/python engine.py >> "$HOME/.hermes/cache/scratch/custom_engine.log" 2>&1
  echo "[supervisor] engine died ($?), restart in 3s" >> "$HOME/.hermes/cache/scratch/custom_engine.log"
  sleep 3
done
