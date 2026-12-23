# Tone-Aware Streaming ASR (`tone-asr`)

> **Tone-Aware Mixed-Precision Compression for Streaming Multi-Dialect Vietnamese and Code-Switching Speech Recognition** (`FastConformer-TDT-115M`)

## Research Contributions
1. **Tone-Auxiliary CTC + Dialect-Invariant GRL (`src/tone_asr/model_hook.py`):**
   Attaches training-only heads to an intermediate `FastConformer` encoder layer (e.g., layer 9) so acoustic tone contours (`ngang, huyền, sắc, hỏi, ngã, nặng`) and dialect invariance are preserved under aggressive compression — stripped at ONNX export (`0` bytes / `0` ms inference overhead).
2. **Sensitivity-Guided Mixed-Precision QAT (`src/tone_asr/qat_export.py`):**
   Measures per-module tone degradation (`ΔTER`), keeps the top ~10–15% most tone-sensitive modules (`joint`, final encoder layers) in `FP16`, and quantizes the remaining ~85–90% to `INT8`.
3. **Vietnamese Tone & Code-Switching Metrics (`src/tone_asr/tone_utils.py`):**
   Computes `TER` (Tone Error Rate, including per-tone *hỏi/ngã*) and `CS-WER` (Code-Switching WER on English terms).

## Quickstart

### 1. Local Data Prep & Unit Tests ($0)
```bash
pip install -e ".[dev,data]"
pytest
python data_prep/prepare_data.py --out-dir ./data
```

### 2. GPU Training (Spot RTX 4090 / A100 with `nvcr.io/nvidia/nemo:24.09`)
```bash
bash scripts/train_nemo.sh
```

### 3. CPU Benchmark & Hugging Face Upload
```bash
python eval/benchmark.py \
  --model-dir ./runs/tone-asr-fc-tdt-vi-en-115m/release \
  --manifests ./data/test_vimd_north.json ./data/test_vimd_central.json ./data/test_vimd_south.json ./data/test_vivos.json

huggingface-cli upload <username>/tone-asr-fastconformer-tdt-vi-en-115m ./runs/tone-asr-fc-tdt-vi-en-115m/release --repo-type model
```
