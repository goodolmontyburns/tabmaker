import os
import zipfile
from backend.transcription.dna_aligner import align_tab_sequences_dna_v2
from backend.benchmark.corpus_eval import evaluate_solo, compute_rest_bleed_rate
from backend.benchmark.guitarset_loader import parse_guitarset_jams_bytes, assign_split


def test_dna_v2_scores_perfect_higher_than_wrong_box_and_bleed():
    gt = [
        {"s": 2, "f": 8, "p": 67, "t": 0.2, "d": 0.4, "bend": {"type": "full", "semitones": 2.0, "target_pitch": 69}},
        {"s": 1, "f": 8, "p": 72, "t": 0.7, "d": 0.4, "bend": None},
        {"s": 2, "f": 10, "p": 69, "t": 2.1, "d": 0.5, "bend": None},
    ]
    perfect = [dict(n) for n in gt]
    wrong_box = [
        {"s": 3, "f": 12, "p": 67, "t": 0.2, "d": 0.4, "bend": {"type": "full", "semitones": 2.0, "target_pitch": 69}},
        {"s": 2, "f": 13, "p": 72, "t": 0.7, "d": 0.4, "bend": None},
        {"s": 3, "f": 14, "p": 69, "t": 2.1, "d": 0.5, "bend": None},
    ]
    with_bleed = perfect + [
        {"s": 6, "f": 3, "p": 43, "t": 1.4, "d": 0.2, "bend": None},
        {"s": 5, "f": 5, "p": 50, "t": 1.65, "d": 0.2, "bend": None},
    ]

    r_perf = align_tab_sequences_dna_v2(gt, perfect, duration=3.0)
    r_box = align_tab_sequences_dna_v2(gt, wrong_box, duration=3.0)
    r_bleed = align_tab_sequences_dna_v2(gt, with_bleed, duration=3.0)

    assert r_perf["tab_dna_score"] == 100.0
    assert 35.0 < r_box["tab_dna_score"] < r_perf["tab_dna_score"]
    assert r_bleed["tab_dna_score"] < r_perf["tab_dna_score"]

    bleed_stats = compute_rest_bleed_rate(gt, with_bleed, duration=3.0)
    assert bleed_stats["rest_bleed_count"] == 2
    ev = evaluate_solo(gt, wrong_box, duration=3.0)
    assert ev["onset_pitch_f1"] == 100.0
    assert ev["neck_box_acc"] == 0.0
    assert ev["tuning_mismatches"] == 0


def test_guitarset_jams_parser_string_mapping():
    ann_zip = os.path.abspath("temp_uploads/guitarset_cache/annotation.zip")
    if os.path.exists(ann_zip):
        with zipfile.ZipFile(ann_zip) as zf:
            parsed = parse_guitarset_jams_bytes(zf.read("00_Rock1-130-A_solo.jams"), track_id="00_Rock1-130-A")
        assert len(parsed["notes"]) >= 50
        offsets = [64, 59, 55, 50, 45, 40]
        for n in parsed["notes"]:
            assert 1 <= n["s"] <= 6
            assert 0 <= n["f"] <= 24
            assert offsets[n["s"] - 1] + n["f"] == n["p"]
    assert assign_split("00_Rock1-130-A") == "dev"
    assert assign_split("03_Jazz2-110-Bb") == "val"
    assert assign_split("05_Funk1-97-C") == "test"


def test_lead_isolator_keeps_lead_and_filters_bleed():
    from backend.transcription.lead_isolator import isolate_lead_notes

    raw = [
        # Clear high lead note
        {
            "id": "lead_1",
            "p": 72,
            "t": 1.0,
            "d": 0.45,
            "velocity": 0.92,
            "crepe_match": 0.90,
            "crepe_median_conf": 0.88,
            "harmonic_ghost_ratio": 0.05,
            "onset_flux_ratio": 4.2,
            "mt3_supported": True,
            "source": "hybrid",
        },
        # Low accompaniment stab simultaneously with lead_1 (octave below, weak CREPE)
        {
            "id": "bleed_1",
            "p": 48,
            "t": 1.01,
            "d": 0.08,
            "velocity": 0.35,
            "crepe_match": 0.0,
            "crepe_median_conf": 0.45,
            "harmonic_ghost_ratio": 1.8,
            "onset_flux_ratio": 1.0,
            "mt3_supported": False,
            "source": "yourmt3",
        },
        # CREPE rescue ghost (known ~0-3% precision)
        {
            "id": "ghost_rescue",
            "p": 67,
            "t": 2.0,
            "d": 0.15,
            "velocity": 0.6,
            "crepe_match": 0.5,
            "source": "crepe_rescue",
        },
    ]
    kept = isolate_lead_notes(raw)
    kept_ids = [n["id"] for n in kept]
    assert "lead_1" in kept_ids
    assert "bleed_1" not in kept_ids
    assert "ghost_rescue" not in kept_ids
    assert all("lead_prob" in n for n in kept)


def test_multi_box_viterbi_prefers_mid_neck_for_d_minor_solo():
    from backend.transcription.fingering_optimizer import estimate_key_and_box, optimize_tab_fingerings

    # D minor / pentatonic blues lick in D4..C5 range (comfortably around frets 5..8, strings 1..4)
    pitches = [62, 65, 67, 69, 72, 69, 67, 65, 62, 60, 62]
    notes = [{"id": f"n_{i}", "p": p, "t": 0.25 * i, "d": 0.22, "velocity": 0.8} for i, p in enumerate(pitches)]
    key_info = estimate_key_and_box(notes)
    solved = optimize_tab_fingerings(notes, key_info=key_info, use_multi_box=True)
    assert len(solved) == len(notes)
    offsets = [64, 59, 55, 50, 45, 40]
    frets = [n["f"] for n in solved]
    strings = [n["s"] for n in solved]
    for n in solved:
        assert offsets[n["s"] - 1] + n["f"] == n["p"]
    # Should stay on mid-neck strings 1..4 around frets 5..8 instead of frets 10..13 on string 6
    assert sum(frets) / len(frets) <= 8.5
    assert all(s <= 4 for s in strings)
