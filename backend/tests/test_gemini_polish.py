from backend.copilot.gemini_client import GeminiClient
from backend.copilot.video_gatekeeper import analyze_video_feasibility
from backend.copilot.tab_polish import deterministic_tab_polish, polish_tab, infer_key_from_notes


def test_gemini_client_defaults_and_key_detection():
    client = GeminiClient(api_key="test_key_12345")
    assert client.has_valid_key() is True
    assert client.DEFAULT_FAST_MODEL == "gemini-4-argon"
    assert client.DEFAULT_PRO_MODEL == "gemini-4-carbon"

    empty_client = GeminiClient(api_key="")
    assert empty_client.api_key == ""


def test_infer_key_from_notes():
    notes = [
        {"p": 60, "t": 0.0, "d": 0.5},
        {"p": 63, "t": 0.5, "d": 0.5},
        {"p": 60, "t": 1.0, "d": 0.5},
        {"p": 67, "t": 1.5, "d": 0.5},
        {"p": 60, "t": 2.0, "d": 0.5},
    ]
    key_est = infer_key_from_notes(notes)
    assert "C" in key_est


def test_deterministic_tab_polish_respects_target_fret():
    notes = [
        {"id": "1", "p": 63, "t": 0.0, "d": 0.5, "s": 1, "f": 0},
        {"id": "2", "p": 67, "t": 0.5, "d": 0.5, "s": 1, "f": 0},
    ]
    polished = deterministic_tab_polish(notes, target_fret=8)
    assert len(polished) == 2
    assert polished[0]["s"] == 3 and polished[0]["f"] == 8
    assert polished[1]["s"] == 2 and polished[1]["f"] == 8


def test_analyze_video_feasibility_no_video():
    res = analyze_video_feasibility(video_path=None, duration=10.0)
    assert res["is_live_guitar"] is False
    assert res["mode"] == "theory_audio"
    assert res["neck_priors"] == []


def test_polish_tab_fallback_without_creds():
    notes = [
        {"id": "1", "p": 63, "t": 0.0, "d": 0.5, "s": 1, "f": 0},
        {"id": "2", "p": 67, "t": 0.5, "d": 0.5, "s": 1, "f": 0},
    ]
    client = GeminiClient(api_key="")
    client.get_auth_token = lambda: ""  # force deterministic fallback
    res = polish_tab(notes, video_path=None, duration=5.0, target_fret=8, gemini_client=client)
    assert res["success"] is True
    assert res["ai_applied"] is False
    assert len(res["notes"]) == 2
    assert res["notes"][0]["f"] == 8


def test_polish_tab_verifier_evidence_guards():
    import json

    notes = [
        {"id": "n1", "p": 62, "t": 0.2, "d": 0.4, "s": 3, "f": 7, "lead_prob": 0.88, "crepe_match": 0.90},
        {"id": "n2", "p": 65, "t": 0.7, "d": 0.4, "s": 2, "f": 6, "lead_prob": 0.75, "crepe_match": 0.80},
        {"id": "n3", "p": 45, "t": 1.2, "d": 0.1, "s": 5, "f": 0, "lead_prob": 0.35, "crepe_match": 0.10},
        {"id": "n4", "p": 67, "t": 1.6, "d": 0.4, "s": 2, "f": 8, "lead_prob": 0.82, "crepe_match": 0.85},
        {"id": "n5", "p": 69, "t": 2.0, "d": 0.4, "s": 1, "f": 5, "lead_prob": 0.80, "crepe_match": 0.75},
        {"id": "n6", "p": 72, "t": 2.4, "d": 0.4, "s": 1, "f": 8, "lead_prob": 0.78, "crepe_match": 0.70},
        {"id": "n7", "p": 67, "t": 2.8, "d": 0.4, "s": 2, "f": 8, "lead_prob": 0.84, "crepe_match": 0.82},
    ]

    class MockGemini(GeminiClient):
        def has_valid_key(self) -> bool:
            return True

        def generate_content(self, *args, **kwargs):
            payload = {
                "key_detected": "D Minor Blues",
                "tempo_bpm": 110.0,
                "phrase_boxes": [],
                # Attempt to prune strong lead note n1 AND weak bleed n3
                "prune_bleed_ids": ["n1", "n3"],
                "bend_adjustments": [{"id": "n7", "type": "full", "semitones": 2.0}],
            }
            return {"success": True, "raw_text": json.dumps(payload), "model_used": "mock", "provider": "mock"}

    res = polish_tab(notes, duration=3.5, gemini_client=MockGemini(api_key="x"), copilot_mode="verifier")
    assert res["success"] is True
    assert res["ai_applied"] is True
    ids = [n["id"] for n in res["notes"]]
    assert "n1" in ids      # Protected by lead_prob >= 0.62
    assert "n3" not in ids  # Weak bleed pruned
    n7 = next(n for n in res["notes"] if n["id"] == "n7")
    assert n7["bend"]["semitones"] == 2.0


def test_polish_tab_off_skips_ai():
    notes = [{"id": "n1", "p": 67, "t": 0.1, "d": 0.3, "s": 2, "f": 8}]
    res = polish_tab(notes, duration=1.0, copilot_mode="off")
    assert res["ai_applied"] is False
    assert res["notes"][0]["s"] == 2 and res["notes"][0]["f"] == 8
