"""
Multi-metric benchmark evaluator for the 60-solo GuitarSet corpus (and GP3 ground truth),
with raw GPU prediction caching, 95% bootstrap CIs, and append-only experiment ledger.
"""
import os
import json
import time
from typing import Dict, Any, List, Optional, Callable, Tuple
import numpy as np

from backend.transcription.dna_aligner import align_tab_sequences_dna_v2


CACHE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "temp_uploads"))
GPU_CACHE_DIR = os.path.join(CACHE_ROOT, "gpu_cache")
LEDGER_PATH = os.path.join(CACHE_ROOT, "experiments_ledger.jsonl")


def compute_onset_pitch_metrics(
    gt_notes: List[Dict[str, Any]],
    pred_notes: List[Dict[str, Any]],
    tol_sec: float = 0.065,
    search_offset: bool = True,
) -> Dict[str, Any]:
    """Computes onset+pitch F1 (with optional global offset alignment) and NeckBox accuracy."""
    offsets = [0.0]
    if search_offset:
        offsets = [round(x * 0.02, 3) for x in range(-6, 7)]  # [-0.12s, +0.12s]

    best_matched = -1
    best_offset = 0.0
    best_pairs: List[Tuple[int, int]] = []

    for off in offsets:
        used_gt = set()
        pairs: List[Tuple[int, int]] = []
        for pi, pn in enumerate(pred_notes):
            pt = float(pn.get("t", 0.0)) + off
            pp = int(round(float(pn.get("p", 60))))
            best_gi = -1
            best_dt = 999.0
            for gi, gn in enumerate(gt_notes):
                if gi in used_gt:
                    continue
                gp = int(round(float(gn.get("p", 60))))
                if gp != pp:
                    continue
                dt = abs(pt - float(gn.get("t", 0.0)))
                if dt <= tol_sec and dt < best_dt:
                    best_dt = dt
                    best_gi = gi
            if best_gi >= 0:
                used_gt.add(best_gi)
                pairs.append((best_gi, pi))
        if len(pairs) > best_matched:
            best_matched = len(pairs)
            best_offset = off
            best_pairs = pairs

    # Unaligned exact matches (off == 0)
    used0 = set()
    matched0 = 0
    for pn in pred_notes:
        pt = float(pn.get("t", 0.0))
        pp = int(round(float(pn.get("p", 60))))
        best_gi = -1
        best_dt = 999.0
        for gi, gn in enumerate(gt_notes):
            if gi in used0:
                continue
            if int(round(float(gn.get("p", 60)))) == pp:
                dt = abs(pt - float(gn.get("t", 0.0)))
                if dt <= tol_sec and dt < best_dt:
                    best_dt = dt
                    best_gi = gi
        if best_gi >= 0:
            used0.add(best_gi)
            matched0 += 1

    prec0 = matched0 / len(pred_notes) if pred_notes else 0.0
    rec0 = matched0 / len(gt_notes) if gt_notes else 0.0
    f1_0 = (2 * prec0 * rec0 / (prec0 + rec0) * 100.0) if (prec0 + rec0) > 0 else 0.0

    prec_a = best_matched / len(pred_notes) if pred_notes else 0.0
    rec_a = best_matched / len(gt_notes) if gt_notes else 0.0
    f1_a = (2 * prec_a * rec_a / (prec_a + rec_a) * 100.0) if (prec_a + rec_a) > 0 else 0.0

    # NeckBox accuracy & mean fret error conditioned on pitch-matched notes
    exact_sf = 0
    fret_errs: List[float] = []
    for gi, pi in best_pairs:
        gn, pn = gt_notes[gi], pred_notes[pi]
        if int(gn.get("s", 1)) == int(pn.get("s", 1)) and int(gn.get("f", 0)) == int(pn.get("f", 0)):
            exact_sf += 1
        fret_errs.append(abs(int(gn.get("f", 0)) - int(pn.get("f", 0))))

    neck_box_acc = (exact_sf / len(best_pairs) * 100.0) if best_pairs else 0.0
    mean_fret_err = float(np.mean(fret_errs)) if fret_errs else 0.0

    return {
        "onset_pitch_f1": round(f1_0, 2),
        "onset_pitch_prec": round(prec0 * 100.0, 2),
        "onset_pitch_rec": round(rec0 * 100.0, 2),
        "aligned_onset_f1": round(f1_a, 2),
        "aligned_offset_sec": best_offset,
        "matched_notes": len(best_pairs),
        "neck_box_acc": round(neck_box_acc, 2),
        "mean_fret_err": round(mean_fret_err, 2),
    }


def compute_rest_bleed_rate(
    gt_notes: List[Dict[str, Any]],
    pred_notes: List[Dict[str, Any]],
    duration: float,
    min_rest: float = 0.25,
    margin: float = 0.06,
) -> Dict[str, Any]:
    """Counts false notes predicted strictly inside ground-truth solo silences (>= 0.25s)."""
    sorted_gt = sorted(gt_notes, key=lambda n: float(n.get("t", 0.0)))
    rest_intervals: List[Tuple[float, float]] = []
    cursor = 0.0
    for gn in sorted_gt:
        gt_t = float(gn.get("t", 0.0))
        gt_d = max(0.04, float(gn.get("d", 0.1)))
        if gt_t - cursor >= min_rest:
            rest_intervals.append((cursor + margin, gt_t - margin))
        cursor = max(cursor, gt_t + gt_d)
    if duration - cursor >= min_rest:
        rest_intervals.append((cursor + margin, duration - margin))

    rest_sec = sum(max(0.0, b - a) for a, b in rest_intervals)
    bleed_count = 0
    for pn in pred_notes:
        pt = float(pn.get("t", 0.0))
        if any(a <= pt <= b for a, b in rest_intervals):
            bleed_count += 1

    bleed_per_min = (bleed_count / (rest_sec / 60.0)) if rest_sec > 0.2 else 0.0
    return {
        "rest_bleed_count": bleed_count,
        "rest_seconds": round(rest_sec, 2),
        "rest_bleed_per_min": round(bleed_per_min, 2),
    }


def compute_bend_metrics(
    gt_notes: List[Dict[str, Any]],
    pred_notes: List[Dict[str, Any]],
    tol_sec: float = 0.12,
) -> Dict[str, Any]:
    gt_bends = [n for n in gt_notes if n.get("bend")]
    pred_bends = [n for n in pred_notes if n.get("bend")]
    used = set()
    matched = 0
    for pb in pred_bends:
        pt = float(pb.get("t", 0.0))
        for idx, gb in enumerate(gt_bends):
            if idx in used:
                continue
            if abs(pt - float(gb.get("t", 0.0))) <= tol_sec and abs(int(pb.get("p", 0)) - int(gb.get("p", 0))) <= 2:
                used.add(idx)
                matched += 1
                break

    if not gt_bends and not pred_bends:
        return {"bend_f1": 100.0, "gt_bends": 0, "pred_bends": 0, "matched_bends": 0}
    prec = matched / len(pred_bends) if pred_bends else 0.0
    rec = matched / len(gt_bends) if gt_bends else 0.0
    f1 = (2 * prec * rec / (prec + rec) * 100.0) if (prec + rec) > 0 else 0.0
    return {
        "bend_f1": round(f1, 2),
        "gt_bends": len(gt_bends),
        "pred_bends": len(pred_bends),
        "matched_bends": matched,
    }


def compute_physical_audit(pred_notes: List[Dict[str, Any]]) -> Dict[str, int]:
    offsets = [64, 59, 55, 50, 45, 40]
    tuning_mismatches = 0
    impossible_bends = 0
    rapid_span_violations = 0
    sorted_n = sorted(pred_notes, key=lambda n: float(n.get("t", 0.0)))
    for i, n in enumerate(sorted_n):
        s = int(n.get("s", 1))
        f = int(n.get("f", 0))
        p = int(n.get("p", 60))
        if not (1 <= s <= 6 and 0 <= f <= 24) or (offsets[s - 1] + f != p):
            tuning_mismatches += 1
        b = n.get("bend")
        if isinstance(b, dict) and float(b.get("semitones", 0.0)) > 4.0:
            impossible_bends += 1
        if i > 0:
            dt = float(n.get("t", 0.0)) - float(sorted_n[i - 1].get("t", 0.0))
            fp = int(sorted_n[i - 1].get("f", 0))
            if dt < 0.20 and f > 0 and fp > 0 and abs(f - fp) > 4:
                rapid_span_violations += 1
    return {
        "tuning_mismatches": tuning_mismatches,
        "impossible_bends": impossible_bends,
        "rapid_span_violations": rapid_span_violations,
    }


def evaluate_solo(
    gt_notes: List[Dict[str, Any]],
    pred_notes: List[Dict[str, Any]],
    duration: float,
) -> Dict[str, Any]:
    dna = align_tab_sequences_dna_v2(gt_notes, pred_notes, duration=duration)
    onset = compute_onset_pitch_metrics(gt_notes, pred_notes)
    bleed = compute_rest_bleed_rate(gt_notes, pred_notes, duration=duration)
    bend = compute_bend_metrics(gt_notes, pred_notes)
    phys = compute_physical_audit(pred_notes)

    s56_gt = sum(1 for n in gt_notes if int(n.get("s", 1)) in (5, 6))
    s56_pred = sum(1 for n in pred_notes if int(n.get("s", 1)) in (5, 6))

    return {
        "tab_dna_score": dna["tab_dna_score"],
        "dna_exact_sf_pct": dna["exact_identity_pct"],
        "dna_pitch_pct": dna["pitch_identity_pct"],
        "rest_intercalations": dna["rest_intercalations"],
        **onset,
        **bleed,
        **bend,
        **phys,
        "gt_notes": len(gt_notes),
        "pred_notes": len(pred_notes),
        "gt_s56_notes": s56_gt,
        "pred_s56_notes": s56_pred,
    }


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float, float]:
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.asarray(values, dtype=np.float64)
    mean_v = float(np.mean(arr))
    if len(arr) == 1:
        return round(mean_v, 2), round(mean_v, 2), round(mean_v, 2)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return round(mean_v, 2), round(float(lo), 2), round(float(hi), 2)


def aggregate_metrics(solo_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not solo_results:
        return {}
    summary: Dict[str, Any] = {"n_solos": len(solo_results)}
    for key in (
        "tab_dna_score",
        "onset_pitch_f1",
        "aligned_onset_f1",
        "neck_box_acc",
        "mean_fret_err",
        "rest_bleed_per_min",
        "bend_f1",
        "dna_exact_sf_pct",
        "dna_pitch_pct",
    ):
        vals = [float(r[key]) for r in solo_results]
        m, lo, hi = bootstrap_ci(vals)
        summary[key] = m
        summary[f"{key}_ci95"] = [lo, hi]
    summary["total_impossible_bends"] = int(sum(r["impossible_bends"] for r in solo_results))
    summary["total_tuning_mismatches"] = int(sum(r["tuning_mismatches"] for r in solo_results))
    summary["total_rapid_span_violations"] = int(sum(r["rapid_span_violations"] for r in solo_results))
    return summary


def log_experiment(entry: Dict[str, Any], ledger_path: str = LEDGER_PATH) -> None:
    os.makedirs(os.path.dirname(ledger_path), exist_ok=True)
    record = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
    with open(ledger_path, "a") as f:
        f.write(json.dumps(record) + "\n")
