"""CPU Benchmark for Offline ASR Models (WER, CER, TER, CS-WER, RTF, Peak RAM).

Runs on CPU (pinned threads) to faithfully reflect clinic workstation performance.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import jiwer
import psutil
import soundfile as sf

from tone_asr.tone_utils import compute_cs_wer, compute_ter


def _load_manifest(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _build_sherpa_recognizer(model_dir: Path, num_threads: int) -> Any:
    import sherpa_onnx  # type: ignore[import-untyped]

    encoder = next(model_dir.glob("*encoder*.onnx"))
    decoder = next(model_dir.glob("*decoder*.onnx"))
    joiner = next(model_dir.glob("*joiner*.onnx"))
    tokens = next(model_dir.glob("*tokens*.txt"))
    return sherpa_onnx.OfflineRecognizer.from_transducer(
        encoder=str(encoder),
        decoder=str(decoder),
        joiner=str(joiner),
        tokens=str(tokens),
        num_threads=num_threads,
        provider="cpu",
    )


def evaluate_manifest(
    recognizer: Any,
    manifest_path: Path,
    *,
    en_vocab: set[str],
) -> dict[str, Any]:
    rows = _load_manifest(manifest_path)
    refs: list[str] = []
    hyps: list[str] = []
    total_audio_s = 0.0
    total_infer_s = 0.0

    proc = psutil.Process(os.getpid())
    peak_rss_mb = proc.memory_info().rss / (1024 * 1024)

    for row in rows:
        audio, sr = sf.read(row["audio_filepath"], dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        total_audio_s += len(audio) / float(sr)

        t0 = time.perf_counter()
        stream = recognizer.create_stream()
        stream.accept_waveform(sr, audio)
        recognizer.decode_stream(stream)
        total_infer_s += time.perf_counter() - t0

        refs.append(str(row["text"]).strip().lower())
        hyps.append(str(stream.result.text).strip().lower())
        rss_mb = proc.memory_info().rss / (1024 * 1024)
        if rss_mb > peak_rss_mb:
            peak_rss_mb = rss_mb

    wer = round(jiwer.wer(refs, hyps) * 100.0, 3) if refs else 0.0
    cer = round(jiwer.cer(refs, hyps) * 100.0, 3) if refs else 0.0
    ter = compute_ter(refs, hyps, english_vocab=en_vocab)
    cs_wer = compute_cs_wer(refs, hyps, en_vocab)
    rtf = round(total_infer_s / total_audio_s, 4) if total_audio_s else 0.0

    return {
        "dataset": manifest_path.stem,
        "utterances": len(rows),
        "audio_sec": round(total_audio_s, 2),
        "wer_pct": wer,
        "cer_pct": cer,
        "ter_pct": ter["ter_pct"],
        "ter_hoi_pct": ter["ter_hoi_pct"],
        "ter_nga_pct": ter["ter_nga_pct"],
        "cs_wer_pct": cs_wer["cs_wer_pct"],
        "rtf_cpu": rtf,
        "peak_ram_mb": round(peak_rss_mb, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate offline ONNX ASR on CPU")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--en-terms", type=Path, default=Path("./data/en_terms.txt"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out-json", type=Path, default=Path("./eval_results.json"))
    args = parser.parse_args()

    en_vocab: set[str] = set()
    if args.en_terms.exists():
        en_vocab = {line.strip().lower() for line in args.en_terms.read_text(encoding="utf-8").splitlines() if line.strip()}

    recognizer = _build_sherpa_recognizer(args.model_dir, args.threads)
    results = [evaluate_manifest(recognizer, m, en_vocab=en_vocab) for m in args.manifests]

    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print("| Dataset | WER (%) | TER (%) | Hỏi/Ngã TER | CS-WER (%) | RTF (CPU) | Peak RAM (MB) |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in results:
        hoi_nga = round((r["ter_hoi_pct"] + r["ter_nga_pct"]) / 2.0, 2)
        print(
            f"| {r['dataset']} | {r['wer_pct']} | {r['ter_pct']} | {hoi_nga} | {r['cs_wer_pct']} | {r['rtf_cpu']} | {r['peak_ram_mb']} |",
        )


if __name__ == "__main__":
    main()
