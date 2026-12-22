"""Evaluates the pipeline on the development set and the hold-out test set; writes results/eval.json.

    python eval.py      # uses the results from precompute.py (computes any that are missing)

Ontwikkelset (15): the prompts and weights were tuned on these, so their scores are optimistic.
Testset (10): written after the prompts were frozen; nothing was tuned on them. Those are the honest numbers.
"""
from __future__ import annotations

import json
import re
import sys
from datetime import datetime
from statistics import mean

import config
import geo
from precompute import example_transcripts, load_result, process_transcript, save_result, test_transcripts
from schema import CERT_CANONICAL, normalize_certs

CANONICAL = set(CERT_CANONICAL)

SETS = [
    ("dev", "Ontwikkelset", example_transcripts, config.GROUND_TRUTH_PATH),
    ("test", "Testset", test_transcripts, config.GROUND_TRUTH_TEST_PATH),
]
NOTE = "De testset is geschreven na het bevriezen van de prompts; dat zijn de eerlijke cijfers."

# (key, label, kind) in display order
METRICS = [
    ("woonplaats_acc", "Woonplaats", "pct"),
    ("rijbewijs_acc", "Rijbewijs", "pct"),
    ("vakgebied_acc", "Vakgebied", "pct"),
    ("cert_precision", "Certificaten: precisie", "pct"),
    ("cert_recall", "Certificaten: recall", "pct"),
    ("salaris_besproken_acc", "Salaris besproken", "pct"),
    ("max_km_acc", "Max. reisafstand", "pct"),
    ("opzegtermijn_acc", "Opzegtermijn", "pct"),
    ("ervaring_acc", "Ervaring (± 1 jaar)", "pct"),
    ("niveau_acc", "Niveau", "pct"),
    ("top1", "Top-1 hit rate", "pct"),
    ("top3", "Top-3 hit rate", "pct"),
    ("gem_latency_totaal_s", "Gem. latency per gesprek", "s"),
    ("gem_kosten_usd", "Gem. kosten per gesprek", "usd"),
]
FIELD_KEYS = ["woonplaats", "rijbewijs", "vakgebied", "salaris", "max_km", "opzegtermijn", "ervaring", "niveau",
              "top1", "top3"]

_NUM = {"een": 1, "één": 1, "twee": 2, "drie": 3, "vier": 4, "vijf": 5, "zes": 6, "acht": 8, "half": 0.5,
        "anderhalf": 1.5, "anderhalve": 1.5}
_UNIT_WEEKS = {"dag": 1 / 7, "week": 1, "maand": 52 / 12, "jaar": 52}


def _town(name) -> str:
    return geo.resolve_town(name) or str(name or "").strip().lower()


def _mark(ok: bool) -> str:
    return "✓" if ok else "✗"


def notice_weeks(text) -> float | None:
    """'1 maand' -> 4.3, 'twee maanden' -> 8.7, 'geen' / 'per direct' -> 0, unknown -> None."""
    if text is None:
        return None
    t = str(text).lower().strip()
    if not t or t in {"onbekend", "null"}:
        return None
    if re.search(r"\b(geen|direct|n\.?v\.?t\.?)\b", t) or t == "0":
        return 0.0
    m = re.search(r"(\d+(?:[.,]\d+)?|" + "|".join(_NUM) + r")\s*(dag|dagen|week|weken|maand|maanden|jaar)", t)
    if not m:
        return float("nan")  # said something we cannot parse: never equal to the truth
    n = _NUM.get(m.group(1)) or float(m.group(1).replace(",", "."))
    unit = {"dagen": "dag", "weken": "week", "maanden": "maand"}.get(m.group(2), m.group(2))
    return n * _UNIT_WEEKS[unit]


def _same_notice(pred, exp) -> bool:
    a, b = notice_weeks(pred), notice_weeks(exp)
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= 1.0  # within a week


def _same_number(pred, exp, tol: float) -> bool:
    if pred is None or exp is None:
        return pred is None and exp is None
    return abs(float(pred) - float(exp)) <= tol


def evaluate_set(files: list, gt_all: dict) -> dict:
    rows, errors = [], []
    tp = fp = fn = 0
    acc = {k: [] for k in FIELD_KEYS}
    lat = {"extractie": [], "uitleg": [], "totaal": []}
    cost = {"extractie": [], "uitleg": [], "embedding": [], "totaal": []}

    for path in files:
        stem = path.stem
        gt = gt_all[stem]
        text = path.read_text(encoding="utf-8")
        result = load_result(text)
        if result is None:  # not precomputed yet: compute (uses the LLM cache when possible)
            result = process_transcript(text, bron=stem)
            save_result(result)
        p = result["profiel"]
        top = result["matches"]

        ok = {}
        ok["woonplaats"] = _town(p["woonplaats"]) == _town(gt["woonplaats"])
        ok["rijbewijs"] = p["rijbewijs"] == gt["rijbewijs"]
        gt_vak = gt["vakgebied"] if isinstance(gt["vakgebied"], list) else [gt["vakgebied"]]
        ok["vakgebied"] = p["vakgebied"] in gt_vak
        # Only the canonical certificates count (the ones matching uses); e.g. a forklift licence is not scored.
        pred_c = set(normalize_certs(p["certificaten"])) & CANONICAL
        gt_c = set(normalize_certs(gt["certificaten"])) & CANONICAL
        tp += len(pred_c & gt_c); fp += len(pred_c - gt_c); fn += len(gt_c - pred_c)
        ok["salaris"] = (p["salariswens_bruto_maand"] is not None) == gt["salaris_besproken"]
        ok["max_km"] = _same_number(p.get("max_reisafstand_km"), gt["max_reisafstand_km"], 1)
        ok["opzegtermijn"] = _same_notice(p.get("opzegtermijn"), gt["opzegtermijn"])
        ok["ervaring"] = _same_number(p.get("ervaring_jaren"), gt["ervaring_jaren"], 1)
        ok["niveau"] = p.get("niveau") == gt["niveau"]

        best = gt["beste_vacature_id"]
        best_ids = best if isinstance(best, list) else [best] if best else []
        ids = [m["vacature_id"] for m in top]
        if not best_ids:  # no-match case: correct if nothing scores above the threshold
            ok["top1"] = ok["top3"] = top[0]["score"] < config.NO_MATCH_THRESHOLD
        else:
            ok["top1"] = bool(ids) and ids[0] in best_ids
            ok["top3"] = any(i in ids for i in best_ids)
        for k in FIELD_KEYS:
            acc[k].append(ok[k])

        t = result["timings"]
        u = result["usage"]
        lat["extractie"].append(t["extractie_s"])
        lat["uitleg"].append(t["uitleg_s"])
        lat["totaal"].append(t["extractie_s"] + t["matching_s"] + t["uitleg_s"])
        cost["extractie"].append(u["extractie"].get("cost_usd") or 0)
        cost["uitleg"].append(u["uitleg"].get("cost_usd") or 0)
        cost["embedding"].append(u["embedding"].get("cost_usd") or 0)
        cost["totaal"].append(result["kosten_usd"])

        rows.append({
            "transcript": stem,
            "woonplaats": _mark(ok["woonplaats"]), "rijbewijs": _mark(ok["rijbewijs"]),
            "vakgebied": _mark(ok["vakgebied"]),
            "certificaten": "✓" if pred_c == gt_c else f"{len(pred_c & gt_c)}/{len(gt_c)} (+{len(pred_c - gt_c)})",
            "salaris": _mark(ok["salaris"]), "max km": _mark(ok["max_km"]),
            "opzegtermijn": _mark(ok["opzegtermijn"]), "ervaring": _mark(ok["ervaring"]),
            "niveau": _mark(ok["niveau"]),
            "beste (gt)": " / ".join(best_ids) or "geen match",
            "top 3": ", ".join(f"{m['vacature_id']} {m['score']:.0f}" for m in top),
            "top-1": _mark(ok["top1"]), "top-3": _mark(ok["top3"]),
            "latency s": round(lat["totaal"][-1], 1), "kosten $": round(result["kosten_usd"], 5),
        })
        checks = [("woonplaats", ok["woonplaats"], p["woonplaats"], gt["woonplaats"]),
                  ("rijbewijs", ok["rijbewijs"], p["rijbewijs"], gt["rijbewijs"]),
                  ("vakgebied", ok["vakgebied"], p["vakgebied"], gt["vakgebied"]),
                  ("certificaten", pred_c == gt_c, sorted(pred_c), sorted(gt_c)),
                  ("salaris besproken", ok["salaris"], p["salariswens_bruto_maand"], gt["salaris_besproken"]),
                  ("max reisafstand", ok["max_km"], p.get("max_reisafstand_km"), gt["max_reisafstand_km"]),
                  ("opzegtermijn", ok["opzegtermijn"], p.get("opzegtermijn"), gt["opzegtermijn"]),
                  ("ervaring", ok["ervaring"], p.get("ervaring_jaren"), gt["ervaring_jaren"]),
                  ("niveau", ok["niveau"], p.get("niveau"), gt["niveau"]),
                  ("top-1", ok["top1"], f"{ids[0]} ({top[0]['score']:.0f})" if ids else None,
                   " / ".join(best_ids) or f"geen match (< {config.NO_MATCH_THRESHOLD})")]
        errors += [{"transcript": stem, "veld": name, "voorspeld": str(pred), "verwacht": str(exp)}
                   for name, good, pred, exp in checks if not good]

    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    summary = {(k if k in ("top1", "top3") else f"{k}_acc"): mean(v) for k, v in acc.items()}
    summary["salaris_besproken_acc"] = summary.pop("salaris_acc")
    summary.update({
        "cert_precision": precision, "cert_recall": recall,
        "gem_latency_extractie_call_s": mean(lat["extractie"]), "gem_latency_uitleg_call_s": mean(lat["uitleg"]),
        "gem_latency_totaal_s": mean(lat["totaal"]),
        "gem_kosten_extractie_call_usd": mean(cost["extractie"]), "gem_kosten_uitleg_call_usd": mean(cost["uitleg"]),
        "gem_kosten_embedding_usd": mean(cost["embedding"]), "gem_kosten_usd": mean(cost["totaal"]),
    })
    return {"n": len(rows), "samenvatting": summary, "per_transcript": rows, "fouten": errors}


def evaluate() -> dict:
    sets = {}
    for key, label, files_fn, gt_path in SETS:
        files = files_fn()
        if not files or not gt_path.exists():
            continue
        gt_all = json.loads(gt_path.read_text(encoding="utf-8"))
        sets[key] = {"label": label, **evaluate_set(files, gt_all)}
    return {
        "gegenereerd_op": datetime.now().isoformat(timespec="seconds"),
        "model": config.LLM_MODEL, "embed_model": config.EMBED_MODEL,
        "drempel_geen_match": config.NO_MATCH_THRESHOLD,
        "metrics": METRICS, "noot": NOTE, "sets": sets,
    }


def fmt_metric(value, kind: str) -> str:
    if value is None:
        return "—"
    if kind == "pct":
        return f"{value:.0%}"
    if kind == "s":
        return f"{value:.1f} s"
    return f"$ {value:.5f}"


def summary_table(ev: dict) -> tuple[list[str], list[list[str]]]:
    """Header + rows: metric | Ontwikkelset (n) | Testset (n)."""
    header = ["Metric"]
    for key, label, _, _ in SETS:
        s = ev["sets"].get(key)
        header.append(f"{label} ({s['n']})" if s else f"{label} (—)")
    rows = []
    for mkey, mlabel, kind in ev["metrics"]:
        row = [mlabel]
        for key, *_ in SETS:
            s = ev["sets"].get(key)
            row.append(fmt_metric(s["samenvatting"].get(mkey), kind) if s else "—")
        rows.append(row)
    return header, rows


def print_report(ev: dict) -> None:
    print(f"\nEvaluatie ({ev['model']} / {ev['embed_model']}; geen-match telt als goed bij topscore "
          f"< {ev['drempel_geen_match']})\n")
    header, rows = summary_table(ev)
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    print("  ".join(h.ljust(w) if i == 0 else h.rjust(w) for i, (h, w) in enumerate(zip(header, widths))))
    print("  ".join("-" * w for w in widths))
    for r in rows:
        print("  ".join(c.ljust(w) if i == 0 else c.rjust(w) for i, (c, w) in enumerate(zip(r, widths))))
    print(f"\n{ev['noot']}")

    cols = ["transcript", "woonplaats", "rijbewijs", "vakgebied", "certificaten", "salaris", "max km",
            "opzegtermijn", "ervaring", "niveau", "beste (gt)", "top 3", "top-1", "top-3"]
    for s in ev["sets"].values():
        print(f"\n{s['label']} ({s['n']})")
        widths = {c: max(len(c), *(len(str(r[c])) for r in s["per_transcript"])) for c in cols}
        print("  ".join(c.ljust(widths[c]) for c in cols))
        print("  ".join("-" * widths[c] for c in cols))
        for r in s["per_transcript"]:
            print("  ".join(str(r[c]).ljust(widths[c]) for c in cols))
        if s["fouten"]:
            print("Afwijkingen:")
            for e in s["fouten"]:
                print(f"  {e['transcript']:<16} {e['veld']:<18} voorspeld={e['voorspeld']}  verwacht={e['verwacht']}")
        else:
            print("Geen afwijkingen t.o.v. de ground truth.")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ev = evaluate()
    config.RESULTS_DIR.mkdir(exist_ok=True)
    config.EVAL_PATH.write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")
    print_report(ev)
    print(f"\nOpgeslagen in {config.EVAL_PATH.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
