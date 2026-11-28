"""
Autonomous Corpus Experiment Runner for TabMaker.

Runs GPU worker inference (with slim JSON caching in temp_uploads/gpu_cache/),
applies configurable post-processing / lead isolation / Multi-Box Viterbi / Gemini 4
refinement, evaluates across dev/val/test splits (`solo` & `band_mix`), and logs
structured results + 95% bootstrap CIs to `temp_uploads/experiments_ledger.jsonl`.
"""
import os
import json
import time
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Dict, Any, List, Optional
import certifi
import httpx

from backend.cloud_client import _get_identity_token
from backend.benchmark.guitarset_loader import DEFAULT_CACHE_DIR
from backend.benchmark.corpus_eval import (
    GPU_CACHE_DIR,
    evaluate_solo,
    aggregate_metrics,
    log_experiment,
)
from backend.transcription.pitch_tracker import postprocess_note_events
from backend.copilot.tab_polish import polish_tab


def _load_dotenv_if_present() -> None:
    env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k and k not in os.environ:
                os.environ[k] = v


_load_dotenv_if_present()


def load_manifest(cache_dir: str = DEFAULT_CACHE_DIR) -> List[Dict[str, Any]]:
    path = os.path.join(cache_dir, "corpus_60_manifest.json")
    with open(path) as f:
        return json.load(f)


def fetch_or_load_gpu_raw(
    track: Dict[str, Any],
    mode: str,
    cache_tag: str,
    worker_url: str,
    client: httpx.Client,
    token_box: Dict[str, Any],
    transcriber: str = "hybrid",
) -> Dict[str, Any]:
    out_dir = os.path.join(GPU_CACHE_DIR, cache_tag)
    os.makedirs(out_dir, exist_ok=True)
    cache_file = os.path.join(out_dir, f"{track['track_id']}_{mode}.json")
    if os.path.exists(cache_file):
        with open(cache_file) as f:
            return json.load(f)

    wav_path = track["solo_wav"] if mode == "solo" else track["band_mix_wav"]
    base_url = worker_url.rstrip("/")
    endpoint = f"{base_url}/analyze"

    for attempt in range(3):
        now = time.time()
        if not token_box.get("token") or (now - token_box.get("ts", 0.0)) > 1800:
            token_box["token"] = _get_identity_token(base_url)
            token_box["ts"] = now
        headers = {"Authorization": f"Bearer {token_box['token']}"} if token_box.get("token") else {}
        try:
            with open(wav_path, "rb") as af:
                resp = client.post(
                    endpoint,
                    headers=headers,
                    data={"solo_mode": "true", "transcriber": transcriber, "include_stems": "false"},
                    files={"file": ("cropped.wav", af, "audio/wav")},
                )
            if resp.status_code == 401 and attempt < 2:
                token_box["token"] = ""
                continue
            resp.raise_for_status()
            payload = resp.json()
            slim = {
                "track_id": track["track_id"],
                "mode": mode,
                "device": payload.get("device"),
                "mt3_model": payload.get("mt3_model"),
                "bpm": payload.get("bpm"),
                "beats": payload.get("beats", []),
                "downbeats": payload.get("downbeats", []),
                "has_isolated_stem": payload.get("has_isolated_stem", False),
                "stem_metrics": payload.get("stem_metrics", {}),
                "raw_notes": payload.get("raw_notes", []),
            }
            with open(cache_file, "w") as f:
                json.dump(slim, f)
            return slim
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"GPU fetch failed for {track['track_id']} ({mode}): {e}")
            time.sleep(2.0 * (attempt + 1))
    raise RuntimeError("Unreachable")


def run_experiment(
    exp_name: str,
    cache_tag: str,
    splits: List[str],
    modes: List[str],
    worker_url: str,
    use_lead_isolator: bool = False,
    use_multi_box: bool = False,
    copilot_mode: str = "off",
    transcriber: str = "hybrid",
    workers: int = 1,
) -> Dict[str, Any]:
    manifest = load_manifest()
    subset = [t for t in manifest if t["split"] in splits]
    eff_workers = max(1, workers if copilot_mode in ("verifier", "full") else 1)
    print(f"=== Running {exp_name} | cache_tag={cache_tag} | splits={splits} ({len(subset)} solos) | modes={modes} | isolator={use_lead_isolator} | multibox={use_multi_box} | copilot={copilot_mode} | workers={eff_workers} ===", flush=True)

    token_box: Dict[str, Any] = {}
    results_by_split_mode: Dict[str, List[Dict[str, Any]]] = {}

    t0 = time.time()
    prepared_items: List[tuple] = []
    with httpx.Client(verify=certifi.where(), timeout=300.0) as client:
        for idx, track in enumerate(subset):
            for mode in modes:
                gpu_data = fetch_or_load_gpu_raw(
                    track=track,
                    mode=mode,
                    cache_tag=cache_tag,
                    worker_url=worker_url,
                    client=client,
                    token_box=token_box,
                    transcriber=transcriber,
                )
                raw_notes = gpu_data.get("raw_notes", [])
                bpm = float(gpu_data.get("bpm") or track.get("tempo") or 120.0)

                kwargs: Dict[str, Any] = {
                    "bpm": bpm,
                    "use_lead_isolator": bool(use_lead_isolator),
                    "use_multi_box": bool(use_multi_box),
                }
                solved_notes, key_info = postprocess_note_events(raw_notes, **kwargs)
                prepared_items.append((idx, track, mode, bpm, solved_notes, key_info))

    def _finish_item(item: tuple) -> tuple:
        idx, track, mode, bpm, solved_notes, key_info = item
        pred_notes = solved_notes
        if copilot_mode in ("verifier", "full"):
            wav_path = track["solo_wav"] if mode == "solo" else track["band_mix_wav"]
            polished = polish_tab(
                notes=solved_notes,
                audio_path=wav_path,
                video_path=None,
                duration=float(track["duration"]),
                key_hint=key_info.get("key"),
                bpm=bpm,
                deep_polish=False,
                copilot_mode=copilot_mode,
            )
            pred_notes = polished.get("notes", solved_notes)

        metrics = evaluate_solo(track["notes"], pred_notes, duration=float(track["duration"]))
        metrics["track_id"] = track["track_id"]
        metrics["style_prog"] = track["style_prog"]
        return idx, f"{track['split']}_{mode}", metrics

    if eff_workers > 1:
        ordered_outputs: List[Optional[tuple]] = [None] * len(prepared_items)
        completed = 0
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = {pool.submit(_finish_item, item): pos for pos, item in enumerate(prepared_items)}
            for fut in as_completed(futs):
                pos = futs[fut]
                ordered_outputs[pos] = fut.result()
                completed += 1
                if completed % 6 == 0 or completed == len(prepared_items):
                    print(f"  Processed {completed}/{len(prepared_items)} tracks ({round(time.time() - t0, 1)}s)...", flush=True)
        for out in ordered_outputs:
            assert out is not None
            _, key, metrics = out
            results_by_split_mode.setdefault(key, []).append(metrics)
    else:
        for pos, item in enumerate(prepared_items):
            _, key, metrics = _finish_item(item)
            results_by_split_mode.setdefault(key, []).append(metrics)
            if (pos + 1) % 10 == 0 or (pos + 1) == len(prepared_items):
                print(f"  Processed {pos + 1}/{len(prepared_items)} tracks ({round(time.time() - t0, 1)}s)...", flush=True)

    summary_table: Dict[str, Any] = {}
    for k in sorted(results_by_split_mode):
        agg = aggregate_metrics(results_by_split_mode[k])
        summary_table[k] = agg
        print(
            f"  [{k}] n={agg['n_solos']} | TabDNA={agg['tab_dna_score']} {agg['tab_dna_score_ci95']} "
            f"| OnsetF1={agg['onset_pitch_f1']} | NeckBox={agg['neck_box_acc']}% "
            f"| RestBleed={agg['rest_bleed_per_min']}/m | BendF1={agg['bend_f1']} "
            f"| Violations=(imp:{agg['total_impossible_bends']}, tune:{agg['total_tuning_mismatches']}, span:{agg['total_rapid_span_violations']})",
            flush=True,
        )

    composite_val = None
    if "val_solo" in summary_table and "val_band_mix" in summary_table:
        composite_val = round(
            0.45 * summary_table["val_solo"]["tab_dna_score"]
            + 0.55 * summary_table["val_band_mix"]["tab_dna_score"],
            2,
        )
        print(f"  ==> Composite VAL TabDNA Score (0.45*solo + 0.55*band_mix): {composite_val}", flush=True)

    entry = {
        "exp_name": exp_name,
        "cache_tag": cache_tag,
        "splits": splits,
        "modes": modes,
        "use_lead_isolator": use_lead_isolator,
        "use_multi_box": use_multi_box,
        "copilot_mode": copilot_mode,
        "composite_val_tab_dna": composite_val,
        "summary": summary_table,
    }
    log_experiment(entry)

    out_detail = os.path.join(GPU_CACHE_DIR, f"{exp_name}_detail.json")
    with open(out_detail, "w") as f:
        json.dump({"entry": entry, "per_solo": results_by_split_mode}, f, indent=2)
    return entry


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-name", required=True)
    parser.add_argument("--cache-tag", required=True)
    parser.add_argument("--splits", nargs="+", default=["dev", "val"])
    parser.add_argument("--modes", nargs="+", default=["solo", "band_mix"])
    parser.add_argument("--use-lead-isolator", action="store_true")
    parser.add_argument("--use-multi-box", action="store_true")
    parser.add_argument("--copilot-mode", default="off", choices=["off", "verifier", "full"])
    parser.add_argument("--transcriber", default="hybrid")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    worker_url = os.environ.get("CLOUD_WORKER_URL", "https://tabmaker-gpu-worker-qjwzib6zyq-uk.a.run.app")
    run_experiment(
        exp_name=args.exp_name,
        cache_tag=args.cache_tag,
        splits=args.splits,
        modes=args.modes,
        worker_url=worker_url,
        use_lead_isolator=args.use_lead_isolator,
        use_multi_box=args.use_multi_box,
        copilot_mode=args.copilot_mode,
        transcriber=args.transcriber,
        workers=args.workers,
    )


if __name__ == "__main__":
    main()
