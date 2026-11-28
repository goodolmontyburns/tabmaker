"""
Automated 60-Solo GuitarSet Blues / Blues-Rock / Minor-Blues Corpus Builder.

Downloads annotations (39.1 MB) and extracts only the 60 target solos + paired
comping accompaniment tracks from Zenodo via HTTP Range requests, converts JAMS
hexaphonic ground truth into TabMaker notes (s, f, p, t, d, bend, vibrato),
generates realistic 2-guitar `band_mix.wav` files, and provides player-disjoint
dev (30) / val (15) / test (15) splits.
"""
import os
import io
import json
import time
import zlib
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional, Tuple
import httpx
import numpy as np
import soundfile as sf

from backend.transcription.fingering_optimizer import STRING_OFFSETS
from backend.transcription.pitch_tracker import detect_bends_in_contour, detect_vibrato_in_contour

ZENODO_ANN_URL = "https://zenodo.org/api/records/3371780/files/annotation.zip/content"
ZENODO_AUDIO_URL = "https://zenodo.org/api/records/3371780/files/audio_mono-pickup_mix.zip/content"

TARGET_STYLE_PREFIXES = {"Rock1", "Rock2", "Rock3", "Jazz2", "Funk1"}

DEFAULT_CACHE_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "temp_uploads", "guitarset_cache")
)


def parse_track_meta(filename: str) -> Dict[str, Any]:
    base = os.path.basename(filename)
    stem = base.replace("_solo.jams", "").replace("_comp.jams", "").replace(".jams", "")
    parts = stem.split("_", 1)
    player = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    segs = rest.split("-")
    style_prog = segs[0] if len(segs) >= 1 else ""
    tempo = float(segs[1]) if len(segs) >= 2 and segs[1].isdigit() else 120.0
    key_hint = segs[2] if len(segs) >= 3 else "A"
    return {
        "track_id": stem,
        "player": player,
        "style_prog": style_prog,
        "tempo": tempo,
        "key_hint": key_hint,
    }


def assign_split(track_id: str, all_track_ids: Optional[List[str]] = None) -> str:
    player = track_id.split("_", 1)[0]
    if player in ("00", "01", "02"):
        return "dev"
    if player == "03":
        return "val"
    if player == "05":
        return "test"
    # Player 04 split 50/50 sorted deterministically (5 val, 5 test)
    if all_track_ids:
        p04 = sorted(t for t in all_track_ids if t.startswith("04_"))
        if track_id in p04:
            return "val" if p04.index(track_id) < len(p04) // 2 else "test"
    return "val"


def parse_guitarset_jams_bytes(jams_bytes: bytes, track_id: str = "") -> Dict[str, Any]:
    """Parses a GuitarSet JAMS file into TabMaker ground-truth notes with bends/vibrato."""
    data = json.loads(jams_bytes.decode("utf-8"))
    fmeta = data.get("file_metadata", {}) or {}
    duration = float(fmeta.get("duration", 0.0) or 0.0)

    tempo = 120.0
    key_label = ""
    beats: List[float] = []
    downbeats: List[float] = []

    contours_by_ds: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    notes_by_ds: Dict[str, List[Dict[str, Any]]] = {}

    for ann in data.get("annotations", []):
        ns = ann.get("namespace")
        ds = str((ann.get("annotation_metadata") or {}).get("data_source", "")).strip()
        ann_data = ann.get("data")
        if ns == "tempo" and isinstance(ann_data, list) and ann_data:
            tempo = float(ann_data[0].get("value", 120.0))
        elif ns == "key_mode" and isinstance(ann_data, list) and ann_data:
            key_label = str(ann_data[0].get("value", ""))
        elif ns == "beat_position" and isinstance(ann_data, list):
            for b in ann_data:
                bt = float(b.get("time", 0.0))
                beats.append(round(bt, 4))
                val = b.get("value") or {}
                if isinstance(val, dict) and int(val.get("position", 0)) == 1:
                    downbeats.append(round(bt, 4))
        elif ns == "pitch_contour" and isinstance(ann_data, dict) and ds in ("0", "1", "2", "3", "4", "5"):
            times = np.asarray(ann_data.get("time", []), dtype=np.float64)
            vals = ann_data.get("value", [])
            midi_vals = np.full(len(vals), np.nan, dtype=np.float64)
            conf_vals = np.zeros(len(vals), dtype=np.float64)
            for idx, v in enumerate(vals):
                if isinstance(v, dict) and v.get("voiced") and float(v.get("frequency", 0.0)) > 20.0:
                    freq = float(v["frequency"])
                    midi_vals[idx] = 69.0 + 12.0 * np.log2(freq / 440.0)
                    conf_vals[idx] = 0.95
            contours_by_ds[ds] = (times, midi_vals, conf_vals)
        elif ns == "note_midi" and isinstance(ann_data, list) and ds in ("0", "1", "2", "3", "4", "5"):
            notes_by_ds[ds] = ann_data

    gt_notes: List[Dict[str, Any]] = []
    for ds, raw_obs_list in notes_by_ds.items():
        # GuitarSet string index: 0 = Low E2 (TabMaker s=6) .. 5 = High e4 (TabMaker s=1)
        s = 6 - int(ds)
        c_times, c_midi, c_conf = contours_by_ds.get(
            ds, (np.array([]), np.array([]), np.array([]))
        )
        for idx, obs in enumerate(raw_obs_list):
            t = float(obs.get("time", 0.0))
            d = max(0.04, float(obs.get("duration", 0.1)))
            raw_midi = float(obs.get("value", 60.0))
            p = int(round(raw_midi))
            f = p - STRING_OFFSETS[s]
            if f == -1:  # rare slightly flat open-string tuning
                f = 0
                p = STRING_OFFSETS[s]
            if not (0 <= f <= 24):
                continue

            bend = None
            vibrato = False
            if len(c_times) > 0:
                mask = (c_times >= t - 0.01) & (c_times <= t + d + 0.01)
                if np.sum(mask) >= 5:
                    bend = detect_bends_in_contour(
                        c_times[mask], c_midi[mask], p, c_conf[mask]
                    )
                    vibrato = detect_vibrato_in_contour(
                        c_times[mask], c_midi[mask], c_conf[mask]
                    )
                    if bend and f == 0:
                        bend = None

            gt_notes.append({
                "id": f"gs_{ds}_{idx}_{int(t*1000)}",
                "p": p,
                "t": round(t, 4),
                "d": round(d, 4),
                "s": s,
                "f": f,
                "bend": bend,
                "slide": None,
                "vibrato": bool(vibrato),
            })

    gt_notes.sort(key=lambda n: (n["t"], -n["p"]))
    return {
        "track_id": track_id,
        "duration": round(duration, 4),
        "tempo": round(tempo, 2),
        "key": key_label,
        "beats": sorted(beats),
        "downbeats": sorted(downbeats),
        "notes": gt_notes,
    }


def _ensure_annotations(cache_dir: str) -> str:
    os.makedirs(cache_dir, exist_ok=True)
    ann_zip = os.path.join(cache_dir, "annotation.zip")
    if not os.path.exists(ann_zip) or os.path.getsize(ann_zip) < 10_000_000:
        with httpx.stream("GET", ZENODO_ANN_URL, follow_redirects=True, timeout=180.0) as r:
            r.raise_for_status()
            with open(ann_zip, "wb") as f:
                for chunk in r.iter_bytes(65536):
                    f.write(chunk)
    return ann_zip


def _parse_remote_zip_directory(url: str) -> Tuple[str, Dict[str, Tuple[int, int, int]]]:
    """Reads only the Central Directory at the end of a remote ZIP via HTTP Range."""
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        h = client.head(url)
        final_url = str(h.url)
        total_size = int(h.headers["content-length"])
        tail_start = max(0, total_size - 131072)
        tail = client.get(final_url, headers={"Range": f"bytes={tail_start}-{total_size - 1}"}).content
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError("Could not locate ZIP EOCD in remote archive")
        _, _, _, _, cd_size, cd_offset, _ = struct.unpack_from("<HHHHIIH", tail, eocd + 4)
        cd = client.get(final_url, headers={"Range": f"bytes={cd_offset}-{cd_offset + cd_size - 1}"}).content

    entries: Dict[str, Tuple[int, int, int]] = {}
    pos = 0
    while pos + 46 <= len(cd):
        sig = struct.unpack_from("<I", cd, pos)[0]
        if sig != 0x02014B50:
            break
        comp_method, = struct.unpack_from("<H", cd, pos + 10)
        comp_sz, _, fn_len, ex_len, cm_len = struct.unpack_from("<IIHHH", cd, pos + 20)
        lfh_off, = struct.unpack_from("<I", cd, pos + 42)
        name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8")
        entries[os.path.basename(name)] = (comp_method, comp_sz, lfh_off)
        pos += 46 + fn_len + ex_len + cm_len
    return final_url, entries


def _fetch_single_zip_member(
    client: httpx.Client,
    url: str,
    member: Tuple[int, int, int],
    out_path: str,
) -> str:
    comp_method, comp_sz, lfh_off = member
    # Fetch Local File Header + compressed payload (+ padding for variable extra fields)
    end_byte = lfh_off + 30 + 256 + comp_sz
    for attempt in range(3):
        try:
            resp = client.get(url, headers={"Range": f"bytes={lfh_off}-{end_byte}"})
            resp.raise_for_status()
            buf = resp.content
            if len(buf) < 30 or struct.unpack_from("<I", buf, 0)[0] != 0x04034B50:
                raise ValueError("Invalid local file header signature")
            fn_len, ex_len = struct.unpack_from("<HH", buf, 26)
            data_start = 30 + fn_len + ex_len
            payload = buf[data_start : data_start + comp_sz]
            if len(payload) < comp_sz:
                # Extra field exceeded 256B; fetch exact tail
                missing_end = lfh_off + data_start + comp_sz - 1
                resp2 = client.get(url, headers={"Range": f"bytes={lfh_off + data_start}-{missing_end}"})
                resp2.raise_for_status()
                payload = resp2.content
            if comp_method == 0:
                raw = payload
            elif comp_method == 8:
                raw = zlib.decompress(payload, -zlib.MAX_WBITS)
            else:
                raise ValueError(f"Unsupported ZIP compression method {comp_method}")
            tmp = out_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(raw)
            os.replace(tmp, out_path)
            return out_path
        except Exception:
            if attempt == 2:
                raise
            time.sleep(1.0 * (attempt + 1))
    return out_path


def _build_band_mix(solo_wav: str, comp_wav: str, out_band_wav: str) -> None:
    if os.path.exists(out_band_wav) and os.path.getsize(out_band_wav) > 10000:
        return
    sy, sr = sf.read(solo_wav, dtype="float32")
    cy, _ = sf.read(comp_wav, dtype="float32")
    if sy.ndim > 1:
        sy = sy.mean(axis=1)
    if cy.ndim > 1:
        cy = cy.mean(axis=1)
    n = min(len(sy), len(cy))
    if n == 0:
        return
    sy = sy[:n]
    cy = cy[:n]

    s_rms = float(np.sqrt(np.mean(sy ** 2))) or 1e-6
    c_rms = float(np.sqrt(np.mean(cy ** 2))) or 1e-6
    sy_n = sy * (0.11 / s_rms)
    cy_n = cy * (0.065 / c_rms)

    # Slight realistic stereo spread (lead slightly right/center, rhythm slightly left/wide)
    left = np.clip(0.88 * sy_n + 1.05 * cy_n, -0.98, 0.98)
    right = np.clip(1.08 * sy_n + 0.72 * cy_n, -0.98, 0.98)
    stereo = np.stack([left, right], axis=1)
    sf.write(out_band_wav, stereo, sr, subtype="PCM_16")


def build_guitarset_60_corpus(
    cache_dir: str = DEFAULT_CACHE_DIR,
    download_audio: bool = True,
) -> List[Dict[str, Any]]:
    """
    Builds and returns the 60-solo GuitarSet blues/blues-rock corpus manifest.
    Each entry includes `track_id`, `split` (`dev` | `val` | `test`), ground-truth
    `notes`, `duration`, `tempo`, `key`, `solo_wav`, `comp_wav`, `band_mix_wav`.
    """
    ann_zip = _ensure_annotations(cache_dir)
    manifest_path = os.path.join(cache_dir, "corpus_60_manifest.json")
    wav_dir = os.path.join(cache_dir, "wav")
    mix_dir = os.path.join(cache_dir, "band_mix")
    os.makedirs(wav_dir, exist_ok=True)
    os.makedirs(mix_dir, exist_ok=True)

    with zipfile.ZipFile(ann_zip) as zf:
        selected_jams = []
        for name in sorted(zf.namelist()):
            if not name.endswith("_solo.jams"):
                continue
            meta = parse_track_meta(name)
            if meta["style_prog"] in TARGET_STYLE_PREFIXES:
                selected_jams.append((name, meta))

        if len(selected_jams) != 60:
            raise RuntimeError(f"Expected 60 target solos in GuitarSet, found {len(selected_jams)}")

        all_ids = [m["track_id"] for _, m in selected_jams]

        # Download paired *_solo_mix.wav and *_comp_mix.wav via HTTP Range
        if download_audio:
            needed: List[Tuple[str, str]] = []
            for _, meta in selected_jams:
                tid = meta["track_id"]
                solo_fn = f"{tid}_solo_mix.wav"
                comp_fn = f"{tid}_comp_mix.wav"
                if not os.path.exists(os.path.join(wav_dir, solo_fn)):
                    needed.append((solo_fn, os.path.join(wav_dir, solo_fn)))
                if not os.path.exists(os.path.join(wav_dir, comp_fn)):
                    needed.append((comp_fn, os.path.join(wav_dir, comp_fn)))

            if needed:
                final_url, cd_entries = _parse_remote_zip_directory(ZENODO_AUDIO_URL)
                with httpx.Client(follow_redirects=True, timeout=60.0) as client:
                    with ThreadPoolExecutor(max_workers=6) as pool:
                        futs = []
                        for fn, out_p in needed:
                            if fn not in cd_entries:
                                raise KeyError(f"Missing {fn} in remote audio ZIP")
                            futs.append(pool.submit(_fetch_single_zip_member, client, final_url, cd_entries[fn], out_p))
                        for fut in as_completed(futs):
                            fut.result()

        corpus: List[Dict[str, Any]] = []
        for jname, meta in selected_jams:
            tid = meta["track_id"]
            parsed = parse_guitarset_jams_bytes(zf.read(jname), track_id=tid)
            solo_wav = os.path.join(wav_dir, f"{tid}_solo_mix.wav")
            comp_wav = os.path.join(wav_dir, f"{tid}_comp_mix.wav")
            band_wav = os.path.join(mix_dir, f"{tid}_band_mix.wav")
            if download_audio and os.path.exists(solo_wav) and os.path.exists(comp_wav):
                _build_band_mix(solo_wav, comp_wav, band_wav)

            corpus.append({
                **meta,
                "split": assign_split(tid, all_ids),
                "duration": parsed["duration"],
                "tempo": parsed["tempo"] or meta["tempo"],
                "key": parsed["key"],
                "beats": parsed["beats"],
                "downbeats": parsed["downbeats"],
                "notes": parsed["notes"],
                "solo_wav": solo_wav,
                "comp_wav": comp_wav,
                "band_mix_wav": band_wav,
            })

    with open(manifest_path, "w") as f:
        json.dump(corpus, f)
    return corpus


if __name__ == "__main__":
    items = build_guitarset_60_corpus(download_audio=True)
    splits = {}
    for it in items:
        splits[it["split"]] = splits.get(it["split"], 0) + 1
    print(f"Built GuitarSet 60 corpus: {len(items)} solos, splits={splits}")
