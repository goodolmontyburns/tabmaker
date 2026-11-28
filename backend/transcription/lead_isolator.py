"""
Lead-vs-Rhythm Guitar Melodic Stream Isolator.

Uses L2-regularized logistic regression weights fit strictly on the GuitarSet
`dev` split (never `val` or `test`) over GPU acoustic salience features
(`crepe_match`, `harmonic_ghost_ratio`, `onset_flux_ratio`, `mt3_supported`)
and local chord/cluster/register context to filter rhythm comping chords,
bass accompaniment bleed, and harmonic octave ghosts while retaining true lead notes.
"""
import math
from typing import List, Dict, Any
import numpy as np

# Dev-fitted standardization constants and L2-regularized logistic weights
_MU = [
    0.3643, 0.7605, 0.6311, -1.4145, 0.2438, 2.6481, 0.8863, 0.0968,
    2.6323, 0.8340, 4.4425, 0.1251, 0.2023, 0.5268, -5.0189, 1.9927,
]
_SD = [
    0.3998, 0.1928, 0.1426, 0.4674, 0.4523, 0.9453, 0.3174, 0.2957,
    1.4241, 1.1090, 6.1160, 0.3309, 0.4017, 0.2441, 6.8430, 3.1805,
]
_W = [
    0.4605, -0.0842, 0.7856, -0.0104, -0.4048, 0.4150, 0.8733, -0.7709,
    -0.3760, -0.1574, -0.3590, 0.0686, 0.0764, -0.3015, 0.2217, -0.0995,
]
_BIAS = -0.8158


def _sigmoid(z: float) -> float:
    clamped = max(-20.0, min(20.0, z))
    return 1.0 / (1.0 + math.exp(-clamped))


def isolate_lead_notes(
    raw_notes: List[Dict[str, Any]],
    threshold: float = 0.31,
) -> List[Dict[str, Any]]:
    """
    Filters candidate note dicts to retain the predominant lead guitar solo stream
    and suppress rhythm-guitar chord stabs, bass comping, and octave overtones.
    Falls back cleanly to passthrough when GPU salience features are absent.
    """
    if not raw_notes:
        return []

    has_salience = any("crepe_match" in n for n in raw_notes if isinstance(n, dict))
    if not has_salience:
        return list(raw_notes)

    notes = [dict(n) for n in raw_notes if n.get("source") != "crepe_rescue"]
    if not notes:
        return []

    pitches = np.array([int(n.get("p", 60)) for n in notes], dtype=np.float64)
    times = np.array([float(n.get("t", 0.0)) for n in notes], dtype=np.float64)
    p75 = float(np.percentile(pitches, 75))

    order = np.argsort(times)
    clusters = []
    used = set()
    for i in order:
        if i in used:
            continue
        grp = [int(i)]
        used.add(int(i))
        for j in order:
            jj = int(j)
            if jj not in used and abs(times[jj] - times[int(i)]) <= 0.055:
                grp.append(jj)
                used.add(jj)
        clusters.append(grp)

    clip_chord_frac = sum(1 for g in clusters if len(g) >= 2) / max(1, len(clusters))
    cluster_info: Dict[int, tuple] = {}
    for g in clusters:
        g_sorted = sorted(
            g,
            key=lambda idx: (-pitches[idx], -float(notes[idx].get("velocity", 0.7))),
        )
        top_p = pitches[g_sorted[0]]
        g_pitches = {int(pitches[idx]) for idx in g}
        for rank, idx in enumerate(g_sorted):
            p_i = int(pitches[idx])
            has_oct = 1.0 if ((p_i - 12) in g_pitches or (p_i - 19) in g_pitches) else 0.0
            cluster_info[idx] = (len(g), rank, float(top_p - p_i), has_oct)

    scored: List[tuple] = []
    for i, n in enumerate(notes):
        p = int(n.get("p", 60))
        t = float(n.get("t", 0.0))
        d = max(0.04, float(n.get("d", 0.1)))
        cs, rank, pgap, has_oct = cluster_info[i]
        near_mask = np.abs(times - t) <= 0.30
        has_upper = float(np.any(pitches[near_mask] >= 60)) if p < 55 else 0.0
        low_rep = float(np.sum((np.abs(times - t) <= 4.0) & (pitches == p)) - 1) if p <= 55 else 0.0

        feat = [
            float(n.get("crepe_match", 0.5)),
            float(n.get("crepe_median_conf", 0.5)),
            float(n.get("velocity", 0.7)),
            math.log(d + 0.05),
            min(3.0, float(n.get("harmonic_ghost_ratio", 0.0))),
            math.log(float(n.get("onset_flux_ratio", 1.0)) + 0.2),
            1.0 if n.get("mt3_supported") else 0.0,
            1.0 if n.get("source") == "yourmt3" else 0.0,
            min(5.0, float(cs)),
            min(4.0, float(rank)),
            min(24.0, pgap),
            has_oct,
            has_upper,
            clip_chord_frac,
            p - p75,
            min(8.0, low_rep),
        ]
        z = _BIAS + sum(_W[k] * ((feat[k] - _MU[k]) / _SD[k]) for k in range(len(_W)))
        prob = _sigmoid(z)
        n["lead_prob"] = round(prob, 3)
        scored.append((prob, rank, n))

    kept: List[Dict[str, Any]] = []
    for prob, rank, n in scored:
        # Suppress 3rd+ chord voicing notes unless extraordinarily high confidence
        if rank >= 2 and prob < 0.55:
            continue
        if prob >= threshold:
            kept.append(n)

    if not kept and scored:
        best = max(scored, key=lambda item: item[0])[2]
        kept = [best]

    kept.sort(key=lambda x: float(x.get("t", 0.0)))
    return kept
