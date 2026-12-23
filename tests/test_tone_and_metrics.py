from tone_asr.qat_export import LayerSensitivity, select_fp16_protected_modules
from tone_asr.tone_utils import (
    compute_cs_wer,
    compute_ter,
    extract_word_tone,
    strip_tone_marks,
    text_to_tone_sequence,
)


def test_extract_word_tone_all_six_vietnamese_tones_and_english() -> None:
    en_vocab = {"deploy", "staging", "metformin", "api"}
    assert extract_word_tone("ba", english_vocab=en_vocab) == 1  # ngang
    assert extract_word_tone("bà", english_vocab=en_vocab) == 2  # huyen
    assert extract_word_tone("bá", english_vocab=en_vocab) == 3  # sac
    assert extract_word_tone("bả", english_vocab=en_vocab) == 4  # hoi
    assert extract_word_tone("bã", english_vocab=en_vocab) == 5  # nga
    assert extract_word_tone("bạ", english_vocab=en_vocab) == 6  # nang
    assert extract_word_tone("deploy", english_vocab=en_vocab) == 0
    assert extract_word_tone("metformin", english_vocab=en_vocab) == 0


def test_text_to_tone_sequence_code_switching() -> None:
    en = {"deploy", "staging"}
    seq = text_to_tone_sequence("hôm nay deploy lên staging nhé", english_vocab=en)
    # hôm(1) nay(1) deploy(0) lên(1) staging(0) nhé(3)
    assert seq == [1, 1, 0, 1, 0, 3]


def test_strip_tone_marks_preserves_vietnamese_vowels() -> None:
    assert strip_tone_marks("bệnh nhân đái tháo đường") == "bênh nhân đai thao đương"


def test_compute_ter_isolates_hoi_nga_degradation() -> None:
    refs = ["bệnh nhân hỏi bác sĩ về thuốc mỡ"]
    hyps = ["bênh nhân hõi bác sĩ về thuốc mở"]
    # Matched bases: bệnh/bênh (6->1 err), nhân/nhân (1==1), hỏi/hõi (4->5 err),
    # bác/bác (3==3), sĩ/sĩ (5==5), về/về (2==2), thuốc/thuốc (3==3), mỡ/mở (5->4 err)
    res = compute_ter(refs, hyps)
    assert res["matched_vi_syllables"] == 8.0
    assert res["tone_errors"] == 3.0
    assert res["ter_pct"] == 37.5
    assert res["ter_hoi_pct"] == 100.0
    assert res["ter_nga_pct"] == 50.0


def test_compute_cs_wer() -> None:
    en = {"deploy", "api", "staging"}
    refs = ["em deploy api lên staging rồi"]
    hyps = ["em đì ploi api lên staging rồi"]
    res = compute_cs_wer(refs, hyps, en)
    assert res["en_tokens"] == 3.0
    assert res["en_errors"] == 1.0
    assert res["cs_wer_pct"] == 33.333


def test_select_fp16_protected_modules_respects_budget() -> None:
    sens = [
        LayerSensitivity("encoder.layers.0", 2.0, 2.1, 6_000_000),
        LayerSensitivity("encoder.layers.15", 2.0, 3.8, 6_000_000),
        LayerSensitivity("encoder.layers.16", 2.0, 4.5, 6_000_000),
        LayerSensitivity("joint.net", 2.0, 5.2, 4_000_000),
        LayerSensitivity("encoder.layers.1", 2.0, 2.0, 78_000_000),
    ]
    # Total = 100M, budget = 15% = 15M -> joint (4M) + layer 16 (6M) = 10M (layer 15 would hit 16M > 15M)
    protected = select_fp16_protected_modules(sens, max_fp16_param_ratio=0.15)
    assert protected == ["joint.net", "encoder.layers.16"]
