import json
from typing import List, Dict, Any, Tuple, Optional

def event_token(n: Any) -> Tuple[Any, Any, int, str]:
    """
    Extracts (string_or_type, fret_or_dur, pitch, bend_flag) from event dict or object.
    Supports both Note events (string, fret, pitch, bend) and Rest events ('R', dur, 0, '').
    """
    if isinstance(n, dict):
        if n.get('is_rest') or n.get('type') == 'rest':
            dur = n.get('d', 0.25)
            return ('R', dur, 0, '')
        s = n.get('s', 1)
        f = n.get('f', 0)
        p = n.get('p', 60)
        b_val = n.get('bend')
        bend = 'b' if b_val else ''
        return (int(s), int(f), int(p), bend)
    else:
        if getattr(n, 'is_rest', False):
            dur = getattr(n, 'duration', 0.25)
            return ('R', dur, 0, '')
        s = getattr(n, 'string', 1)
        f = getattr(n, 'fret', 0)
        p = getattr(n, 'pitch', 60)
        b_val = getattr(n, 'bend', 0.0)
        bend = 'b' if b_val else ''
        return (int(s), int(f), int(p), bend)

def align_tab_sequences_dna(
    gt_events: List[Any], 
    pred_events: List[Any],
    match_reward: int = 2,
    pitch_match_reward: int = 1,
    gap_penalty: int = -1
) -> Dict[str, Any]:
    """
    Global sequence alignment (Needleman-Wunsch) treating guitar tab notes AND rests like DNA sequence.
    Penalizes intercalated notes during rest periods, missed notes, string errors, and pitch errors.
    """
    seqA = [event_token(n) for n in gt_events]
    seqB = [event_token(n) for n in pred_events]

    M, N = len(seqA), len(seqB)
    if M == 0 or N == 0:
        return {
            "gt_len": M,
            "pred_len": N,
            "exact_matches": 0,
            "exact_identity_pct": 0.0,
            "pitch_identity_pct": 0.0,
            "alignedA": [],
            "alignedB": []
        }

    dp = [[0] * (N + 1) for _ in range(M + 1)]
    backtrace = [[0] * (N + 1) for _ in range(M + 1)]

    for i in range(M + 1):
        dp[i][0] = i * gap_penalty
        backtrace[i][0] = 1 # up
    for j in range(N + 1):
        dp[0][j] = j * gap_penalty
        backtrace[0][j] = 2 # left
    backtrace[0][0] = 0

    for i in range(1, M + 1):
        for j in range(1, N + 1):
            tokA = seqA[i - 1]
            tokB = seqB[j - 1]

            # Case 1: Both are Rests
            if tokA[0] == 'R' and tokB[0] == 'R':
                score_match = match_reward
            # Case 2: One is Rest, other is Note (Intercalation / Omission)
            elif tokA[0] == 'R' or tokB[0] == 'R':
                score_match = gap_penalty * 2 # heavy penalty for intercalating note during rest
            # Case 3: Both are Notes - Exact match (String + Fret)
            elif tokA[0] == tokB[0] and tokA[1] == tokB[1]:
                score_match = match_reward
            # Case 4: Pitch match (Harmonic homology across strings)
            elif tokA[2] == tokB[2]:
                score_match = pitch_match_reward
            else:
                score_match = gap_penalty

            score_diag = dp[i - 1][j - 1] + score_match
            score_up   = dp[i - 1][j] + gap_penalty
            score_left = dp[i][j - 1] + gap_penalty

            best_score = max(score_diag, score_up, score_left)
            dp[i][j] = best_score

            if best_score == score_diag:
                backtrace[i][j] = 0
            elif best_score == score_up:
                backtrace[i][j] = 1
            else:
                backtrace[i][j] = 2

    # Traceback
    alignedA, alignedB = [], []
    i, j = M, N
    exact_matches = 0
    pitch_matches = 0

    while i > 0 or j > 0:
        if i > 0 and j > 0 and backtrace[i][j] == 0:
            tokA, tokB = seqA[i - 1], seqB[j - 1]
            alignedA.append(tokA)
            alignedB.append(tokB)
            if tokA[0] == tokB[0] and tokA[1] == tokB[1]:
                exact_matches += 1
                pitch_matches += 1
            elif tokA[0] != 'R' and tokB[0] != 'R' and tokA[2] == tokB[2]:
                pitch_matches += 1
            i -= 1
            j -= 1
        elif i > 0 and backtrace[i][j] == 1:
            alignedA.append(seqA[i - 1])
            alignedB.append(None)
            i -= 1
        else:
            alignedA.append(None)
            alignedB.append(seqB[j - 1])
            j -= 1

    alignedA.reverse()
    alignedB.reverse()

    exact_identity = (exact_matches / max(M, N)) * 100.0
    pitch_identity = (pitch_matches / max(M, N)) * 100.0

    return {
        "gt_len": M,
        "pred_len": N,
        "aligned_len": len(alignedA),
        "exact_matches": exact_matches,
        "pitch_matches": pitch_matches,
        "exact_identity_pct": round(exact_identity, 2),
        "pitch_identity_pct": round(pitch_identity, 2),
        "alignedA": alignedA,
        "alignedB": alignedB
    }


def build_events_with_rests(
    notes: List[Dict[str, Any]],
    duration: float,
    min_rest: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Converts a sorted list of note dicts into an alternating Note + Rest event stream
    so rest-bleed intercalations and omitted phrases are scored explicitly by TabDNA v2.
    """
    sorted_notes = sorted(notes, key=lambda n: (float(n.get("t", 0.0)), int(n.get("p", 60))))
    events: List[Dict[str, Any]] = []
    cursor = 0.0
    max_t = float(duration) if duration > 0 else (
        max((float(n.get("t", 0.0)) + float(n.get("d", 0.1)) for n in sorted_notes), default=0.0)
    )

    for n in sorted_notes:
        t = float(n.get("t", 0.0))
        d = max(0.04, float(n.get("d", 0.1)))
        if t - cursor >= min_rest:
            events.append({"is_rest": True, "t": round(cursor, 3), "d": round(t - cursor, 3)})
        events.append({
            "is_rest": False,
            "s": int(n.get("s", 1)),
            "f": int(n.get("f", 0)),
            "p": int(n.get("p", 60)),
            "t": round(t, 3),
            "d": round(d, 3),
            "bend": n.get("bend"),
        })
        cursor = max(cursor, t + d)

    if max_t - cursor >= min_rest:
        events.append({"is_rest": True, "t": round(cursor, 3), "d": round(max_t - cursor, 3)})
    return events


def _v2_token(n: Dict[str, Any]) -> Tuple[Any, int, int, str]:
    if n.get("is_rest") or n.get("type") == "rest":
        return ("R", 0, 0, "")
    s = int(n.get("s", 1))
    f = int(n.get("f", 0))
    p = int(n.get("p", 60))
    bend = n.get("bend")
    if isinstance(bend, dict) and float(bend.get("semitones", 0.0)) >= 0.4:
        b_tag = f"b{round(float(bend.get('semitones', 1.0)) * 2)}"
    elif bend:
        b_tag = "b"
    else:
        b_tag = ""
    return (s, f, p, b_tag)


def _v2_pair_score(tokA: Tuple[Any, int, int, str], tokB: Tuple[Any, int, int, str]) -> float:
    is_rA = tokA[0] == "R"
    is_rB = tokB[0] == "R"
    if is_rA and is_rB:
        return 2.0
    if is_rA or is_rB:
        return -2.2

    sA, fA, pA, bA = tokA
    sB, fB, pB, bB = tokB
    if sA == sB and fA == fB:
        if bool(bA) == bool(bB):
            return 3.0
        return 2.5

    if pA == pB:
        return 1.3

    dp = abs(pA - pB)
    if dp == 1 and (bA or bB):
        return 0.8
    if dp == 12:
        return -0.6
    if dp == 1:
        return -0.3
    return -1.2


def align_tab_sequences_dna_v2(
    gt_notes: List[Dict[str, Any]],
    pred_notes: List[Dict[str, Any]],
    duration: float = 0.0,
    min_rest: float = 0.25,
    gap_open: float = -2.0,
    gap_extend: float = -0.6,
) -> Dict[str, Any]:
    """
    Gotoh affine-gap Tab-DNA alignment over (Note + Rest) token streams.
    Returns normalized `tab_dna_score` in [0, 100], exact (s,f) % identity,
    pitch % identity, and gap/intercalation counts.
    """
    gt_ev = build_events_with_rests(gt_notes, duration, min_rest=min_rest)
    pred_ev = build_events_with_rests(pred_notes, duration, min_rest=min_rest)
    seqA = [_v2_token(n) for n in gt_ev]
    seqB = [_v2_token(n) for n in pred_ev]

    M, N = len(seqA), len(seqB)
    if M == 0 or N == 0:
        return {
            "tab_dna_score": 0.0,
            "gt_events": M,
            "pred_events": N,
            "exact_sf_matches": 0,
            "pitch_matches": 0,
            "exact_identity_pct": 0.0,
            "pitch_identity_pct": 0.0,
            "rest_intercalations": 0,
        }

    NEG_INF = -1e12
    dpM = [[NEG_INF] * (N + 1) for _ in range(M + 1)]
    dpIx = [[NEG_INF] * (N + 1) for _ in range(M + 1)]  # gap in B (GT consumed)
    dpIy = [[NEG_INF] * (N + 1) for _ in range(M + 1)]  # gap in A (Pred inserted)
    btM = [[0] * (N + 1) for _ in range(M + 1)]  # 0: from M, 1: from Ix, 2: from Iy
    btIx = [[1] * (N + 1) for _ in range(M + 1)]  # 0: open from M, 1: extend Ix
    btIy = [[2] * (N + 1) for _ in range(M + 1)]  # 0: open from M, 2: extend Iy

    dpM[0][0] = 0.0
    for i in range(1, M + 1):
        dpIx[i][0] = gap_open + (i - 1) * gap_extend
        btIx[i][0] = 0 if i == 1 else 1
    for j in range(1, N + 1):
        dpIy[0][j] = gap_open + (j - 1) * gap_extend
        btIy[0][j] = 0 if j == 1 else 2

    for i in range(1, M + 1):
        tokA = seqA[i - 1]
        rowM, prevRowM = dpM[i], dpM[i - 1]
        rowIx, prevRowIx = dpIx[i], dpIx[i - 1]
        rowIy, prevRowIy = dpIy[i], dpIy[i - 1]
        for j in range(1, N + 1):
            # Ix: delete seqA[i-1]
            openA = prevRowM[j] + gap_open
            extA = prevRowIx[j] + gap_extend
            if openA >= extA:
                rowIx[j] = openA
                btIx[i][j] = 0
            else:
                rowIx[j] = extA
                btIx[i][j] = 1

            # Iy: insert seqB[j-1]
            openB = rowM[j - 1] + gap_open
            extB = rowIy[j - 1] + gap_extend
            if openB >= extB:
                rowIy[j] = openB
                btIy[i][j] = 0
            else:
                rowIy[j] = extB
                btIy[i][j] = 2

            # M: align seqA[i-1] vs seqB[j-1]
            pair_sc = _v2_pair_score(tokA, seqB[j - 1])
            m0, m1, m2 = prevRowM[j - 1], prevRowIx[j - 1], prevRowIy[j - 1]
            if m0 >= m1 and m0 >= m2:
                rowM[j] = m0 + pair_sc
                btM[i][j] = 0
            elif m1 >= m2:
                rowM[j] = m1 + pair_sc
                btM[i][j] = 1
            else:
                rowM[j] = m2 + pair_sc
                btM[i][j] = 2

    end_scores = (dpM[M][N], dpIx[M][N], dpIy[M][N])
    best_end = max(end_scores)
    state = end_scores.index(best_end)

    i, j = M, N
    exact_sf = 0
    pitch_m = 0
    rest_intercal = 0
    gt_note_cnt = sum(1 for t in seqA if t[0] != "R")
    pred_note_cnt = sum(1 for t in seqB if t[0] != "R")

    while i > 0 or j > 0:
        if state == 0:
            prev_state = btM[i][j]
            tokA, tokB = seqA[i - 1], seqB[j - 1]
            if tokA[0] != "R" and tokB[0] != "R":
                if tokA[0] == tokB[0] and tokA[1] == tokB[1]:
                    exact_sf += 1
                    pitch_m += 1
                elif tokA[2] == tokB[2]:
                    pitch_m += 1
            elif tokA[0] == "R" and tokB[0] != "R":
                rest_intercal += 1
            i -= 1
            j -= 1
            state = prev_state
        elif state == 1:
            state = btIx[i][j]
            i -= 1
        else:
            if seqB[j - 1][0] != "R":
                # Check if previous/surrounding GT context was rest
                if i > 0 and seqA[i - 1][0] == "R":
                    rest_intercal += 1
            state = btIy[i][j]
            j -= 1

    self_score = sum(_v2_pair_score(t, t) for t in seqA)
    norm_score = max(0.0, min(100.0, (best_end / max(1.0, self_score)) * 100.0))
    denom = max(1, max(gt_note_cnt, pred_note_cnt))

    return {
        "tab_dna_score": round(norm_score, 2),
        "raw_score": round(best_end, 2),
        "self_score": round(self_score, 2),
        "gt_notes": gt_note_cnt,
        "pred_notes": pred_note_cnt,
        "exact_sf_matches": exact_sf,
        "pitch_matches": pitch_m,
        "exact_identity_pct": round((exact_sf / denom) * 100.0, 2),
        "pitch_identity_pct": round((pitch_m / denom) * 100.0, 2),
        "rest_intercalations": rest_intercal,
    }
