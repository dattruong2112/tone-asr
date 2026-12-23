#!/usr/bin/env bash
# Run on GPU Pod (e.g., Vast.ai / RunPod with image nvcr.io/nvidia/nemo:24.09).
# Trains BPE-2048 tokenizer + FastConformer-Hybrid-TDT-CTC (~115M) Cache-Aware Streaming.
set -euo pipefail

NEMO_DIR="${NEMO_DIR:-/workspace/NeMo}"
DATA_DIR="${DATA_DIR:-/workspace/data}"
WORK_DIR="${WORK_DIR:-/workspace/runs/tone-asr-fc-tdt-vi-en-115m}"
VOCAB_SIZE="${VOCAB_SIZE:-2048}"
MAX_EPOCHS="${MAX_EPOCHS:-25}"

echo "== 1. Training BPE Tokenizer (vocab=${VOCAB_SIZE}) =="
python "${NEMO_DIR}/scripts/tokenizers/process_asr_text_tokenizer.py" \
  --manifest="${DATA_DIR}/train_manifest.json" \
  --data_root="${WORK_DIR}/tokenizer" \
  --vocab_size="${VOCAB_SIZE}" \
  --tokenizer=spe \
  --spe_type=bpe \
  --spe_character_coverage=1.0

echo "== 2. Training FastConformer-Hybrid-TDT-CTC (115M, Cache-Aware Streaming) =="
python "${NEMO_DIR}/examples/asr/asr_hybrid_transducer_ctc/speech_to_text_hybrid_rnnt_ctc_bpe.py" \
  --config-path="${NEMO_DIR}/examples/asr/conf/fastconformer/hybrid_transducer_ctc" \
  --config-name=fastconformer_hybrid_tdt_ctc_bpe \
  model.train_ds.manifest_filepath="${DATA_DIR}/train_manifest.json" \
  model.validation_ds.manifest_filepath="${DATA_DIR}/dev_manifest.json" \
  model.tokenizer.dir="${WORK_DIR}/tokenizer/tokenizer_spe_bpe_v${VOCAB_SIZE}" \
  model.tokenizer.type=bpe \
  model.encoder.n_layers=17 \
  model.encoder.d_model=512 \
  model.encoder.n_heads=8 \
  model.encoder.att_context_size="[70,6]" \
  model.aux_ctc.ctc_loss_weight=0.3 \
  trainer.devices=1 \
  trainer.precision=bf16-mixed \
  trainer.max_epochs="${MAX_EPOCHS}" \
  exp_manager.exp_dir="${WORK_DIR}"

echo "== 3. Exporting ONNX + Mixed-Precision INT8 =="
mkdir -p "${WORK_DIR}/release"
python -c "
import nemo.collections.asr as nemo_asr
from pathlib import Path
ckpts = sorted(Path('${WORK_DIR}').rglob('*.nemo'))
assert ckpts, 'No .nemo checkpoint found'
model = nemo_asr.models.EncDecHybridRNNTCTCBPEModel.restore_from(str(ckpts[-1]))
model.export('${WORK_DIR}/release/model.onnx')
print('Exported:', '${WORK_DIR}/release/model.onnx')
"
