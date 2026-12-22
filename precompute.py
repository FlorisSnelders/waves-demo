"""Full pipeline (transcript -> profile -> top 3 + explanation) and the result cache used by demo mode.

    python precompute.py            # all example transcripts, reuses the LLM cache where possible
    python precompute.py --fresh    # force fresh API calls (re-measures latency and cost)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Callable

import config
from extract import extract_profile
from match import candidate_niveau, explain_matches, score_vacancies, team_for

RESULTS_CACHE = config.CACHE_DIR / "results"


def normalize_transcript(text: str) -> str:
    return text.replace("\r\n", "\n").strip()


def transcript_hash(text: str) -> str:
    return hashlib.sha256(normalize_transcript(text).encode("utf-8")).hexdigest()[:16]


def load_result(text: str) -> dict | None:
    path = RESULTS_CACHE / f"{transcript_hash(text)}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def save_result(result: dict) -> None:
    RESULTS_CACHE.mkdir(parents=True, exist_ok=True)
    path = RESULTS_CACHE / f"{result['transcript_hash']}.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")


def process_transcript(text: str, use_cache: bool = True, bron: str = "geplakt",
                       progress: Callable[[str], None] | None = None) -> dict:
    """Runs extraction -> matching -> explanation and returns a JSON-serialisable result."""
    text = normalize_transcript(text)
    say = progress or (lambda _msg: None)

    say("Gesprek analyseren…")
    profile, ext_meta = extract_profile(text, use_cache=use_cache)

    say("Vacatures matchen…")
    t0 = time.perf_counter()
    ranked, emb_meta = score_vacancies(profile, use_cache=use_cache)
    matching_s = time.perf_counter() - t0
    top = ranked[: config.TOP_K]

    say("Uitleg schrijven…")
    t1 = time.perf_counter()
    exp_meta = explain_matches(profile, top, use_cache=use_cache)
    uitleg_s = exp_meta.get("latency_s") or (time.perf_counter() - t1)

    cost = (ext_meta.get("cost_usd") or 0) + (emb_meta.get("cost_usd") or 0) + (exp_meta.get("cost_usd") or 0)
    return {
        "bron": bron,
        "transcript_hash": transcript_hash(text),
        "verwerkt_op": datetime.now().isoformat(timespec="seconds"),
        "model": config.LLM_MODEL,
        "embed_model": config.EMBED_MODEL,
        "profiel": profile.model_dump() | {"niveau": candidate_niveau(profile)},
        "team": team_for(profile.vakgebied),
        "matches": [m.model_dump() for m in top],
        "alle_scores": {m.vacature_id: m.score for m in ranked},
        "geen_sterke_match": (top[0].score < config.NO_MATCH_THRESHOLD) if top else True,
        "timings": {
            "extractie_s": round(ext_meta["api_latency_s"], 2),
            "matching_s": round(matching_s, 2),
            "uitleg_s": round(uitleg_s, 2),
        },
        "usage": {"extractie": ext_meta, "embedding": emb_meta, "uitleg": exp_meta},
        "kosten_usd": round(cost, 6),
        "uit_cache": bool(ext_meta.get("cached")) and bool(exp_meta.get("cached")),
    }


def crm_payload(result: dict) -> dict:
    """What would be written to the CRM: the note plus the suggested matches."""
    return {
        "kandidaat": result["profiel"],
        "team_suggestie": result["team"],
        "geen_sterke_match": result["geen_sterke_match"],
        "matches": [{
            "vacature_id": m["vacature_id"], "titel": m["titel"], "werkgever": m["werkgever"],
            "plaats": m["plaats"], "score": m["score"],
            "waarschuwingen": [f["waarschuwing"] for f in m["factoren"].values() if f.get("waarschuwing")],
            "uitleg": m["uitleg"], "oordeel": m["oordeel"],
        } for m in result["matches"]],
        "meta": {"transcript_hash": result["transcript_hash"], "verwerkt_op": result["verwerkt_op"],
                 "model": result["model"], "embed_model": result["embed_model"]},
    }


def example_transcripts() -> list:
    """Development set (the prompts were tuned on these)."""
    return sorted(config.TRANSCRIPTS_DIR.glob("*.txt"))


def test_transcripts() -> list:
    """Hold-out test set (written after the prompts were frozen)."""
    return sorted(config.TEST_TRANSCRIPTS_DIR.glob("*.txt")) if config.TEST_TRANSCRIPTS_DIR.exists() else []


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true", help="negeer de LLM-cache en roep de API opnieuw aan")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    files = example_transcripts() + test_transcripts()
    print(f"Verwerk {len(files)} transcripts met {config.LLM_MODEL} / {config.EMBED_MODEL}"
          f"{' (fresh)' if args.fresh else ''}…\n")

    def run(path):
        result = process_transcript(path.read_text(encoding="utf-8"), use_cache=not args.fresh, bron=path.stem)
        save_result(result)
        return path.stem, result

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, files))

    header = f"{'transcript':<13} {'naam':<18} {'vakgebied':<26} {'top 1':<24} {'extr s':>6} {'uitleg s':>8} {'kosten $':>9}"
    print(header)
    print("-" * len(header))
    for stem, r in rows:
        top = r["matches"][0]
        top_s = f"{top['vacature_id']} {top['score']:.0f}" + (" (geen match)" if r["geen_sterke_match"] else "")
        print(f"{stem:<13} {str(r['profiel']['naam'])[:18]:<18} {r['profiel']['vakgebied']:<26} {top_s:<24} "
              f"{r['timings']['extractie_s']:>6.1f} {r['timings']['uitleg_s']:>8.1f} {r['kosten_usd']:>9.5f}")
    print(f"\n{len(rows)} resultaten opgeslagen in {RESULTS_CACHE.relative_to(config.ROOT)} "
          f"({time.perf_counter() - t0:.1f}s). Demo-modus werkt nu zonder internet.")


if __name__ == "__main__":
    main()
