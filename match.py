"""CandidateProfile -> top 3 vacancies.

score (0-100) = 100 * (0.4 * semantic + 0.6 * weighted filter fit)
- semantic: cosine(profile text, vacancy text), min-max rescaled across the vacancy set to 0-1,
  damped when the absolute cosine is weak (so the best of a bad set is not 1.0)
- filters: soft checks (never exclude), each 0-1 with an optional Dutch warning; the candidate's
  level (junior/medior/senior) is derived in code from years of experience and job title
Then one LLM call explains the top 3 per factor. Weights live in config.py.
"""
from __future__ import annotations

import json
import time
from functools import lru_cache

import numpy as np

import config
import geo
import llm
from schema import CandidateProfile, FactorScore, Match, expand_certs, normalize_certs

RIJBEWIJS_ORDER = {"none": 0, "B": 1, "C": 2, "CE": 3}

# Missing certificate -> (score factor, how hard it is to obtain)
CERT_GAP = {
    "VCA basis": (0.7, "binnen 1 dag te halen"),
    "VOL-VCA": (0.6, "cursus van 2 dagen"),
    "VIL-VCU": (0.6, "cursus van 2 dagen"),
    "BHV": (0.8, "cursus van 1-2 dagen"),
    "EHBO": (0.8, "cursus van 1-2 dagen"),
    "NEN 3140": (0.5, "training + aanwijzing nodig"),
    "BEI-LS": (0.5, "training + aanwijzing nodig"),
    "BEI-MS": (0.4, "training + aanwijzing nodig"),
    "MVK": (0.3, "opleiding van enkele maanden"),
    "HVK": (0.2, "opleiding van ruim een jaar"),
}

FACTOR_LABELS = {
    "vakgebied": "Vakgebied",
    "niveau": "Niveau",
    "certificaten": "Certificaten",
    "ervaring": "Ervaring",
    "afstand": "Afstand",
    "rijbewijs": "Rijbewijs",
    "semantisch": "Inhoudelijke match",
}


@lru_cache(maxsize=1)
def load_vacancies() -> tuple[dict, ...]:
    with open(config.VACANCIES_PATH, encoding="utf-8") as f:
        return tuple(json.load(f))


def team_for(vakgebied: str) -> str:
    if vakgebied == "onbekend":
        return "Geen team: vakgebied onbekend, handmatig toewijzen"
    return f"Team {config.VAKGEBIED_LABELS.get(vakgebied, vakgebied)}"


# ------------------------------------------------------------------ texts for embeddings
def vacancy_text(v: dict) -> str:
    return (
        f"Functie: {v['titel']}. Vakgebied: {config.VAKGEBIED_LABELS[v['vakgebied']]}. "
        f"Minimaal {v['min_ervaring_jaren']} jaar ervaring. Opleiding: {v['opleiding']}. "
        f"Certificaten: {', '.join(v['vereiste_certificaten'])}. "
        f"Machines en tools: {', '.join(v['machines_tools'])}. {v['omschrijving']}"
    )


def profile_text(p: CandidateProfile) -> str:
    parts = [
        f"Functie: {p.huidige_functie or 'onbekend'}.",
        f"Vakgebied: {config.VAKGEBIED_LABELS.get(p.vakgebied, p.vakgebied)}.",
    ]
    if p.ervaring_jaren is not None:
        parts.append(f"{p.ervaring_jaren:g} jaar ervaring.")
    if p.opleiding:
        parts.append(f"Opleiding: {p.opleiding}.")
    if p.certificaten:
        parts.append(f"Certificaten: {', '.join(p.certificaten)}.")
    if p.machines_tools:
        parts.append(f"Machines en tools: {', '.join(p.machines_tools)}.")
    parts.append(p.samenvatting)
    return " ".join(parts)


# ------------------------------------------------------------------ soft filters
def _field_kind(cand: str, vac: str) -> str:
    if cand == "onbekend":
        return "onbekend"
    if cand == vac:
        return "exact"
    if (cand, vac) in config.RELATED_VAKGEBIEDEN or (vac, cand) in config.RELATED_VAKGEBIEDEN:
        return "verwant"
    return "anders"


def check_vakgebied(p: CandidateProfile, v: dict) -> tuple[FactorScore, str]:
    kind = _field_kind(p.vakgebied, v["vakgebied"])
    score = config.FIELD_SCORE[kind]
    cand_l = config.VAKGEBIED_LABELS.get(p.vakgebied, p.vakgebied)
    vac_l = config.VAKGEBIED_LABELS[v["vakgebied"]]
    if kind == "exact":
        return FactorScore(score=score, detail=f"Zelfde vakgebied ({vac_l})"), kind
    if kind == "verwant":
        return FactorScore(score=score, waarschuwing=f"⚠ Verwant vakgebied: {cand_l} vs {vac_l}",
                           detail=f"Kandidaat {cand_l}, vacature {vac_l} (verwant)"), kind
    if kind == "onbekend":
        return FactorScore(score=score, waarschuwing="⚠ Vakgebied kandidaat onbekend",
                           detail=f"Vakgebied kandidaat onbekend, vacature {vac_l}"), kind
    return FactorScore(score=score, waarschuwing=f"⚠ Ander vakgebied: {cand_l} vs {vac_l}",
                       detail=f"Kandidaat {cand_l}, vacature {vac_l}"), kind


def check_certificaten(p: CandidateProfile, v: dict) -> FactorScore:
    required = normalize_certs(v["vereiste_certificaten"])
    have = expand_certs(p.certificaten)
    missing = [c for c in required if c not in have]
    detail = f"Vereist: {', '.join(required) or 'geen'}; kandidaat: {', '.join(p.certificaten) or 'geen'}"
    if not missing:
        return FactorScore(score=1.0, detail=detail)
    score = 1.0
    notes = []
    for c in missing:
        factor, how = CERT_GAP.get(c, (0.5, "opleiding nodig"))
        score *= factor
        notes.append(f"{c} ({how})")
    return FactorScore(score=round(score, 3), waarschuwing=f"⚠ Mist {', '.join(notes)}", detail=detail)


def check_rijbewijs(p: CandidateProfile, v: dict) -> FactorScore:
    req = v.get("rijbewijs_vereist") or "none"
    cand = p.rijbewijs
    if req == "none":
        return FactorScore(score=1.0, detail="Geen rijbewijs vereist")
    if cand == "onbekend":
        return FactorScore(score=0.6, waarschuwing=f"⚠ Rijbewijs niet besproken (vereist: {req})",
                           detail=f"Vereist {req}, kandidaat onbekend")
    if RIJBEWIJS_ORDER[cand] >= RIJBEWIJS_ORDER[req]:
        return FactorScore(score=1.0, detail=f"Vereist {req}, kandidaat heeft {cand}")
    if cand == "none":
        score = 0.1
    elif req == "CE" and cand == "C":
        score = 0.5
    else:
        score = 0.3
    cand_l = "geen rijbewijs" if cand == "none" else cand
    return FactorScore(score=score, waarschuwing=f"⚠ Rijbewijs {req} vereist, kandidaat heeft {cand_l}",
                       detail=f"Vereist {req}, kandidaat heeft {cand_l}")


def check_afstand(p: CandidateProfile, v: dict) -> tuple[FactorScore, float | None]:
    max_km = p.max_reisafstand_km or config.DEFAULT_MAX_KM
    max_note = "" if p.max_reisafstand_km else " (standaard)"
    km = geo.road_km(p.woonplaats, v["plaats"])
    if km is None:
        reason = "woonplaats niet besproken" if not p.woonplaats else f"'{p.woonplaats}' niet herkend"
        return FactorScore(score=0.5, waarschuwing=f"⚠ Afstand onbekend ({reason})",
                           detail=f"Afstand naar {v['plaats']} onbekend"), None
    detail = f"{p.woonplaats} → {v['plaats']}: ca. {km:.0f} km over de weg (max {max_km}{max_note})"
    if km <= max_km:
        return FactorScore(score=1.0, detail=detail), km
    score = max(0.0, 1 - (km - max_km) / (config.DISTANCE_ZERO_AT * max_km))
    return FactorScore(score=round(score, 3), waarschuwing=f"⚠ {km:.0f} km, max {max_km}{max_note}",
                       detail=detail), km


def check_ervaring(p: CandidateProfile, v: dict, field_kind: str) -> FactorScore:
    minimum = v["min_ervaring_jaren"]
    if p.ervaring_jaren is None:
        return FactorScore(score=0.5, waarschuwing=f"⚠ Ervaring onbekend (min. {minimum} jaar)",
                           detail=f"Minimaal {minimum} jaar vereist, ervaring kandidaat onbekend")
    if field_kind in ("anders", "onbekend"):
        return FactorScore(score=0.0, waarschuwing="⚠ Geen ervaring in dit vakgebied",
                           detail=f"{p.ervaring_jaren:g} jaar ervaring, maar in een ander vakgebied")
    years = p.ervaring_jaren * (1.0 if field_kind == "exact" else 0.5)
    kind = "relevante" if field_kind == "exact" else "verwante (telt half)"
    detail = f"{p.ervaring_jaren:g} jaar {kind} ervaring, minimaal {minimum} vereist"
    if minimum <= 0 or years >= minimum:
        return FactorScore(score=1.0, detail=detail)
    return FactorScore(score=round(years / minimum, 3),
                       waarschuwing=f"⚠ {years:g} jaar ervaring, min. {minimum}", detail=detail)


def candidate_niveau(p: CandidateProfile) -> str | None:
    """junior / medior / senior from years + title; None when the years are unknown (never guessed)."""
    if p.ervaring_jaren is None:
        return None
    years = p.ervaring_jaren
    if years < config.NIVEAU_JUNIOR_BELOW:
        level = "junior"
    elif years <= config.NIVEAU_SENIOR_ABOVE:
        level = "medior"
    else:
        level = "senior"
    title = (p.huidige_functie or "").lower()
    for word, cap in config.NIVEAU_TITLE_CAPS.items():
        if word in title and config.NIVEAUS.index(level) > config.NIVEAUS.index(cap):
            level = cap
    return level


def _years_nl(years: float) -> str:
    return f"{years:g}".replace(".", ",")


def check_niveau(p: CandidateProfile, v: dict) -> FactorScore:
    vac = v["niveau"]
    cand = candidate_niveau(p)
    if cand is None:
        return FactorScore(score=0.5, waarschuwing=f"⚠ Niveau onbekend: ervaring niet besproken (vacature {vac})",
                           detail=f"Vacature {vac}; niveau kandidaat onbekend")
    gap = config.NIVEAUS.index(cand) - config.NIVEAUS.index(vac)
    score = config.NIVEAU_SCORE[abs(gap)]
    years = _years_nl(p.ervaring_jaren)
    detail = f"Kandidaat {cand} ({years} jaar ervaring), vacature {vac}"
    if gap == 0:
        return FactorScore(score=score, detail=detail)
    role = "assistent-functie" if "assistent" in v["titel"].lower() else f"{vac}-functie"
    if gap > 0:
        warning = f"⚠ Overgekwalificeerd: {years} jaar ervaring voor {role}"
    else:
        warning = f"⚠ Ondergekwalificeerd: {years} jaar ervaring voor {role}"
    return FactorScore(score=score, waarschuwing=warning, detail=detail)


def semantic_label(cos: float) -> str:
    if cos >= config.SEMANTIC_STRONG:
        return "sterk"
    return "redelijk" if cos >= config.SEMANTIC_OK else "zwak"


def semantic_score(cos: float, rescaled: float) -> float:
    """Relative score (best of the set = 1) times a damping factor for weak absolute similarity."""
    span = config.SEMANTIC_OK - config.SEMANTIC_FLOOR
    damp = min(1.0, max(0.0, (cos - config.SEMANTIC_FLOOR) / span))
    return rescaled * damp


def semantic_factor(cos: float, rescaled: float, score: float) -> FactorScore:
    label = semantic_label(cos)
    detail = (f"Inhoudelijke aansluiting {label} (cosine {cos:.2f}; relatief binnen de vacatureset "
              f"{rescaled:.2f}; na correctie {score:.2f})")
    warning = "⚠ Zwakke inhoudelijke aansluiting op de vacaturetekst" if label == "zwak" else None
    return FactorScore(score=round(score, 3), waarschuwing=warning, detail=detail)


# ------------------------------------------------------------------ scoring
def score_vacancies(p: CandidateProfile, use_cache: bool = True) -> tuple[list[Match], dict]:
    vacancies = load_vacancies()
    texts = [vacancy_text(v) for v in vacancies] + [profile_text(p)]
    # Embeddings are deterministic, so they are always cached (vacancy vectors are computed once).
    vecs, emb_meta = llm.embed(texts, use_cache=True)
    sims = vecs[:-1] @ vecs[-1]
    lo, hi = float(sims.min()), float(sims.max())
    rel = (sims - lo) / (hi - lo) if hi > lo else np.ones_like(sims)

    matches = []
    for v, cos, r in zip(vacancies, sims, rel):
        s = semantic_score(float(cos), float(r))
        f_vak, kind = check_vakgebied(p, v)
        f_afstand, km = check_afstand(p, v)
        factoren = {
            "vakgebied": f_vak,
            "niveau": check_niveau(p, v),
            "certificaten": check_certificaten(p, v),
            "ervaring": check_ervaring(p, v, kind),
            "afstand": f_afstand,
            "rijbewijs": check_rijbewijs(p, v),
        }
        fit = sum(config.FILTER_WEIGHTS[k] * f.score for k, f in factoren.items())
        score = 100 * (config.SEMANTIC_WEIGHT * float(s) + config.FILTER_WEIGHT * fit)
        factoren["semantisch"] = semantic_factor(float(cos), float(r), s)
        matches.append(Match(
            vacature_id=v["id"], titel=v["titel"], werkgever=v["werkgever"], plaats=v["plaats"],
            vakgebied=v["vakgebied"], score=round(score, 1), semantisch=round(float(s), 3),
            filter_fit=round(fit, 3), factoren=factoren, afstand_km=km,
            salaris_indicatie=v.get("salaris_indicatie"),
        ))
    matches.sort(key=lambda m: m.score, reverse=True)
    return matches, emb_meta


# ------------------------------------------------------------------ explanation (1 LLM call)
EXPLAIN_PROMPT = """Je bent een assistent voor recruiters van Waves. Je krijgt een kandidaatprofiel en de top 3 \
vacatures met berekende scores per factor (0-1) en waarschuwingen. Leg per vacature uit waarom de score zo is.

Antwoord met ALLEEN dit JSON-object:
{"matches": [{"vacature_id": string,
              "uitleg": {"vakgebied": string, "niveau": string, "certificaten": string, "ervaring": string,
                         "afstand": string, "rijbewijs": string, "semantisch": string},
              "oordeel": string}]}

Regels:
- Per factor precies één korte regel in het Nederlands (max ~15 woorden), gebaseerd op de gegeven data en scores.
  Schrijf in je eigen woorden voor een recruiter; kopieer de detail-tekst niet letterlijk en noem geen cosine-getallen.
- De semantische score is relatief en gecorrigeerd voor zwakke aansluiting. Gebruik het label in de
  detail-tekst (sterk / redelijk / zwak) om te zeggen of werkervaring en functie-inhoud echt aansluiten.
- "niveau" gaat over junior / medior / senior; noem over- of ondergekwalificatie expliciet.
- Noem waarschuwingen concreet en, waar het kan, hoe het op te lossen is (bijv. VCA in 1 dag te halen).
- "semantisch" gaat over hoe goed werkervaring en functie-inhoud aansluiten op de vacaturetekst.
- "oordeel": één zin met een eerlijk advies aan de recruiter (voorstellen / eerst X checken / niet voorstellen).
- Verander geen scores en verzin geen feiten die niet in de data staan."""


def _fallback_explanation(m: Match) -> None:
    m.uitleg = {k: f.detail for k, f in m.factoren.items()}
    m.oordeel = None


def explain_matches(p: CandidateProfile, matches: list[Match], use_cache: bool = True) -> dict:
    vac_by_id = {v["id"]: v for v in load_vacancies()}
    payload = {
        "kandidaat": p.model_dump(include={
            "naam", "woonplaats", "max_reisafstand_km", "vakgebied", "huidige_functie", "ervaring_jaren",
            "opleiding", "certificaten", "rijbewijs", "salariswens_bruto_maand", "samenvatting", "red_flags"})
        | {"niveau_afgeleid": candidate_niveau(p) or "onbekend"},
        "top_vacatures": [{
            "vacature_id": m.vacature_id, "titel": m.titel, "plaats": m.plaats,
            "salaris_indicatie": m.salaris_indicatie,
            "vereisten": {k: vac_by_id[m.vacature_id][k] for k in
                          ("vakgebied", "niveau", "vereiste_certificaten", "rijbewijs_vereist",
                           "min_ervaring_jaren")},
            "totaalscore": m.score,
            "factoren": {k: {"score": f.score, "detail": f.detail, "waarschuwing": f.waarschuwing}
                         for k, f in m.factoren.items()},
        } for m in matches],
    }
    messages = [
        {"role": "system", "content": EXPLAIN_PROMPT},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        content, meta = llm.chat_json(messages, temperature=0.0, use_cache=use_cache)
        by_id = {item.get("vacature_id"): item for item in json.loads(content).get("matches", [])}
        for m in matches:
            item = by_id.get(m.vacature_id)
            if not item:
                _fallback_explanation(m)
                continue
            uitleg = item.get("uitleg") or {}
            m.uitleg = {k: str(uitleg.get(k) or m.factoren[k].detail) for k in FACTOR_LABELS}
            m.oordeel = item.get("oordeel")
        return meta
    except Exception as e:  # never let the explanation break the demo
        for m in matches:
            _fallback_explanation(m)
        return {"error": str(e), "latency_s": 0.0, "input_tokens": 0, "output_tokens": 0,
                "cost_usd": 0.0, "cached": False}


def match_profile(p: CandidateProfile, use_cache: bool = True, explain: bool = True) -> tuple[list[Match], dict]:
    t0 = time.perf_counter()
    ranked, emb_meta = score_vacancies(p, use_cache=use_cache)
    t_match = time.perf_counter() - t0
    top = ranked[: config.TOP_K]
    exp_meta = {}
    t1 = time.perf_counter()
    if explain:
        exp_meta = explain_matches(p, top, use_cache=use_cache)
    t_explain = time.perf_counter() - t1
    meta = {
        "matching_s": round(t_match, 3),
        "explanation_s": round(t_explain, 3),
        "embedding": emb_meta,
        "explanation": exp_meta,
        "no_match": (top[0].score < config.NO_MATCH_THRESHOLD) if top else True,
        "all_scores": {m.vacature_id: m.score for m in ranked},
    }
    return top, meta
