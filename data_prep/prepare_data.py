"""Prepare 3-track datasets for Vietnamese + Vi-En Meeting + Vi-En Medical ASR.

Tracks:
1. ``vi_general``   : ViMD (north/central/south) + VIVOS (Vietnamese multi-dialect).
2. ``vien_meeting`` : Bilingual Vietnamese-English tech/business meeting utterances.
3. ``vien_medical`` : Bilingual Vietnamese-English clinical consultation utterances.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

MEETING_EN_TERMS = [
    "api", "aws", "azure", "backend", "frontend", "deploy", "staging", "production",
    "database", "mongodb", "postgres", "redis", "docker", "kubernetes", "ci-cd",
    "deadline", "sprint", "backlog", "standup", "review", "merge", "branch", "commit",
    "latency", "throughput", "timeout", "webhook", "keycloak", "sso", "oauth", "jwt",
    "endpoint", "payload", "schema", "workflow", "agentic", "benchmark", "pipeline",
]

MEDICAL_EN_TERMS = [
    "metformin", "omeprazole", "paracetamol", "amoxicillin", "azithromycin", "ibuprofen",
    "insulin", "atorvastatin", "amlodipine", "losartan", "prednisolone", "cetirizine",
    "hypertension", "diabetes", "endometriosis", "menopause", "gastritis", "asthma",
    "ultrasound", "ecg", "ct-scan", "mri", "cbc", "hba1c", "ldl", "hdl", "alt", "ast",
    "soap", "dosage", "contraindication", "allergy", "prescription", "triage",
]

# Matches Dart map values / canonical identifiers while filtering out spaced phonetic typos.
_DART_TERM_RE = re.compile(r"['\"]([a-zA-Z][a-zA-Z0-9\-]{2,24})['\"]")
_PHONETIC_NOISE = {"double", "tion", "the", "and", "for", "with", "from", "that", "this"}


def _is_clean_en_term(word: str) -> bool:
    low = word.strip().lower()
    if not low.isascii() or " " in low or len(low) < 3 or len(low) > 24:
        return False
    if low in _PHONETIC_NOISE:
        return False
    return bool(re.match(r"^[a-z][a-z0-9\-]+$", low))


def extract_domain_terms(hearing_repo: Path | None) -> tuple[list[str], list[str]]:
    """Extract clean canonical English terms for (meeting, medical) tracks."""
    meeting = set(MEETING_EN_TERMS)
    medical = set(MEDICAL_EN_TERMS)
    if hearing_repo and hearing_repo.exists():
        tech_path = hearing_repo / "lib/tech_term_corrector.dart"
        if tech_path.exists():
            for m in _DART_TERM_RE.findall(tech_path.read_text(errors="ignore")):
                if _is_clean_en_term(m):
                    meeting.add(m.lower())
        med_path = hearing_repo / "lib/clinical_dictionary.dart"
        if med_path.exists():
            for m in _DART_TERM_RE.findall(med_path.read_text(errors="ignore")):
                if _is_clean_en_term(m):
                    medical.add(m.lower())
    return sorted(meeting), sorted(medical)


def write_manifest(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_vimd_and_vivos(out_dir: Path, max_samples_per_split: int | None = None) -> dict[str, int]:
    """Track 1: Stream & convert ViMD (multi-dialect) + VIVOS into 16 kHz mono FLAC.

    Uses ``streaming=True`` and lossless FLAC (~50% smaller than WAV) so large datasets
    do not exhaust disk space with Hugging Face Arrow cache tables.
    """
    import librosa
    import soundfile as sf
    from datasets import load_dataset  # type: ignore[import-untyped]

    audio_root = out_dir / "audio_vi"
    audio_root.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}

    def _export_split(ds: Any, tag: str, *, dialect: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(ds):
            if max_samples_per_split is not None and idx >= max_samples_per_split:
                break
            audio = item.get("audio")
            text = str(item.get("text") or item.get("sentence") or "").strip().lower()
            if not audio or not text:
                continue
            arr = audio["array"]
            sr = int(audio["sampling_rate"])
            if sr != 16000:
                arr = librosa.resample(arr, orig_sr=sr, target_sr=16000)
            audio_path = audio_root / f"{tag}_{idx:06d}.flac"
            sf.write(audio_path, arr, 16000, format="FLAC")
            rows.append(
                {
                    "audio_filepath": str(audio_path.resolve()),
                    "duration": round(len(arr) / 16000.0, 3),
                    "text": text,
                    "dialect": dialect,
                    "domain": "vi_general",
                },
            )
        counts[tag] = len(rows)
        return rows

    vivos = load_dataset("AILAB-VNUHCM/vivos", streaming=True, trust_remote_code=True)
    write_manifest(_export_split(vivos["train"], "vivos_train", dialect="general"), out_dir / "vi_vivos_train.json")
    write_manifest(_export_split(vivos["test"], "vivos_test", dialect="general"), out_dir / "test_vivos.json")

    vimd = load_dataset("nguyendv02/ViMD_Dataset", streaming=True, trust_remote_code=True)
    train_rows: list[dict[str, Any]] = []
    for split_name in vimd:
        dialect = "north" if "north" in split_name.lower() else ("central" if "central" in split_name.lower() else "south")
        rows = _export_split(vimd[split_name], f"vimd_{split_name}", dialect=dialect)
        if "test" in split_name.lower():
            write_manifest(rows, out_dir / f"test_vimd_{dialect}.json")
        else:
            train_rows.extend(rows)
    write_manifest(train_rows, out_dir / "vi_vimd_train.json")
    return counts


async def synthesize_track(
    out_dir: Path,
    terms: list[str],
    *,
    domain: str,
    templates: list[str],
    limit: int,
) -> Path:
    """Synthesize Vi-En code-switching audio locally for a specific domain track ($0)."""
    import edge_tts  # type: ignore[import-untyped]
    import librosa
    import soundfile as sf

    wav_dir = out_dir / f"wavs_{domain}"
    wav_dir.mkdir(parents=True, exist_ok=True)
    voices = ["vi-VN-HoaiMyNeural", "vi-VN-NamMinhNeural"]
    has_macos_say = shutil.which("say") is not None
    edge_failed = False
    rows: list[dict[str, Any]] = []

    total_combos = len(terms) * len(templates)
    target_count = total_combos if limit < 0 else min(limit, total_combos)
    for idx in range(target_count):
        term = terms[idx % len(terms)]
        text = templates[(idx // len(terms)) % len(templates)].format(term=term)
        mp3_tmp = wav_dir / f"{domain}_{idx:05d}.mp3"
        aiff_tmp = wav_dir / f"{domain}_{idx:05d}.aiff"
        wav_path = wav_dir / f"{domain}_{idx:05d}.wav"

        synthesized = False
        if not edge_failed:
            try:
                voice = voices[idx % len(voices)]
                await edge_tts.Communicate(text, voice).save(str(mp3_tmp))
                arr, _ = librosa.load(mp3_tmp, sr=16000, mono=True)
                sf.write(wav_path, arr, 16000)
                mp3_tmp.unlink(missing_ok=True)
                synthesized = True
            except Exception:
                edge_failed = True
                mp3_tmp.unlink(missing_ok=True)

        if not synthesized and has_macos_say:
            subprocess.run(["say", "-v", "Linh", "-o", str(aiff_tmp), text], check=True)
            arr, _ = librosa.load(aiff_tmp, sr=16000, mono=True)
            sf.write(wav_path, arr, 16000)
            aiff_tmp.unlink(missing_ok=True)
            synthesized = True

        if not synthesized:
            continue

        rows.append(
            {
                "audio_filepath": str(wav_path.resolve()),
                "duration": round(len(arr) / 16000.0, 3),
                "text": text,
                "dialect": "vien_cs",
                "domain": domain,
            },
        )

    manifest_path = out_dir / f"{domain}_train.json"
    write_manifest(rows, manifest_path)
    return manifest_path


async def _build_vien_tracks(
    out_dir: Path,
    meeting_terms: list[str],
    medical_terms: list[str],
    *,
    meeting_limit: int,
    medical_limit: int,
) -> tuple[Path | None, Path | None]:
    meeting_templates = [
        "anh kiểm tra lại giúp em phần {term} trước khi họp nhé",
        "hôm nay team mình cần cập nhật {term} ở môi trường staging",
        "em gửi anh tài liệu về {term} để review vào chiều nay",
        "sau buổi standup mình chốt lại {term} cho kịp deadline tuần này",
    ]
    medical_templates = [
        "bệnh nhân đang sử dụng {term} mỗi ngày theo chỉ định bác sĩ",
        "trường hợp này cần kiểm tra thêm {term} trước khi kê đơn thuốc",
        "hỏi kỹ bệnh nhân về tiền sử {term} và các triệu chứng đi kèm",
        "ghi nhận kết quả {term} vào mục đánh giá của hồ sơ khám bệnh",
    ]
    m_path = (
        await synthesize_track(out_dir, meeting_terms, domain="vien_meeting", templates=meeting_templates, limit=meeting_limit)
        if meeting_limit != 0
        else None
    )
    med_path = (
        await synthesize_track(out_dir, medical_terms, domain="vien_medical", templates=medical_templates, limit=medical_limit)
        if medical_limit != 0
        else None
    )
    return m_path, med_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare 3-track Vi + Vi-En Meeting + Vi-En Medical manifests")
    parser.add_argument("--out-dir", type=Path, default=Path("./data"))
    parser.add_argument("--hearing-repo", type=Path, default=Path("../ihp-ai-hearing-application"))
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--synth-meeting-limit", type=int, default=-1, help="-1 for all combinations, 0 to skip")
    parser.add_argument("--synth-medical-limit", type=int, default=-1, help="-1 for all combinations, 0 to skip")
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    meeting_terms, medical_terms = extract_domain_terms(args.hearing_repo)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "en_meeting_terms.txt").write_text("\n".join(meeting_terms) + "\n", encoding="utf-8")
    (args.out_dir / "en_medical_terms.txt").write_text("\n".join(medical_terms) + "\n", encoding="utf-8")
    (args.out_dir / "en_terms.txt").write_text("\n".join(sorted(set(meeting_terms) | set(medical_terms))) + "\n", encoding="utf-8")
    print(f"Terms: {len(meeting_terms)} meeting, {len(medical_terms)} medical -> {args.out_dir}")

    if not args.skip_download:
        counts = prepare_vimd_and_vivos(args.out_dir, max_samples_per_split=args.max_samples)
        print("Prepared Vi general datasets:", counts)

    m_path, med_path = asyncio.run(
        _build_vien_tracks(
            args.out_dir,
            meeting_terms,
            medical_terms,
            meeting_limit=args.synth_meeting_limit,
            medical_limit=args.synth_medical_limit,
        ),
    )
    print("Prepared Vi-En Meeting:", m_path)
    print("Prepared Vi-En Medical:", med_path)


if __name__ == "__main__":
    main()
