# triton-llm-starter
# Triton + TensorRT-LLM: Minimal LLM Server

This repo shows how to:
1) build a TensorRT-LLM engine for a small model (TinyLlama by default, Llama 3 optional),
2) serve it with NVIDIA Triton (TensorRT-LLM backend), and
3) call it from a simple Python client.

> Why Triton + TRT-LLM? Triton handles serving, batching, metrics; the **TensorRT-LLM backend** gives you inflight batching, paged attention, LoRA, guided decoding, etc., on NVIDIA GPUs. :contentReference[oaicite:0]{index=0}

## Prerequisites
- NVIDIA GPU + recent driver
- Docker + nvidia-container-toolkit
- ~15–25GB free disk (varies by model/precision)

## Quick start (TinyLlama)
```bash
# 1) Pull submodules/images & download weights
bash scripts/download_tinyllama.sh

# 2) Build the TensorRT-LLM engine (runs inside NVIDIA’s TRT-LLM container)
bash scripts/build_engine.sh tinyllama fp16

# 3) Launch Triton with the TensorRT-LLM backend
docker compose up -d

# 4) Send a request
python3 -m venv .venv && source .venv/bin/activate
pip install tritonclient[http]
python client/generate.py "Explain transformers like I'm 5."
