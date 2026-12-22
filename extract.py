"""Transcript -> CandidateProfile (JSON mode + pydantic validation, one retry with the error)."""
from __future__ import annotations

import json
import sys
import time

from pydantic import ValidationError

import config
import llm
from schema import CandidateProfile

SYSTEM_PROMPT = """Je bent een assistent voor recruiters van Waves, een recruitmentbureau voor technisch personeel \
(infra, installatietechniek, energie, engineering, werkvoorbereiding, KAM & omgevingsmanagement, uitvoering). \
Je krijgt het transcript van een telefoongesprek tussen een recruiter en een kandidaat. Het transcript komt uit \
spraak-naar-tekst en kan verhaspelde woorden bevatten (bijv. "Fermeer" = Vermeer, "Gorkum" = Gorinchem, \
"Den Bosch" = 's-Hertogenbosch).

Maak een gestructureerde gespreksnotitie. Antwoord met ALLEEN één JSON-object met precies deze velden:

{
  "naam": string|null,
  "woonplaats": string|null,                 // officiële plaatsnaam, bijv. "'s-Hertogenbosch", "Gorinchem"
  "max_reisafstand_km": integer|null,        // ALLEEN als de kandidaat zelf een afstand of reistijd noemt; reistijd: ~1 km per minuut
  "vakgebied": "infra"|"installatietechniek"|"energie"|"engineering"|"werkvoorbereiding"|"KAM & omgevingsmanagement"|"uitvoering"|"onbekend",
  "huidige_functie": string|null,
  "huidige_werkgever": string|null,          // alleen als de naam genoemd wordt
  "ervaring_jaren": number|null,             // jaren ervaring in het eigen vakgebied / soortgelijke rol
  "opleiding": string|null,
  "certificaten": [string],                  // zie regels
  "rijbewijs": "none"|"B"|"C"|"CE"|"onbekend",
  "eigen_vervoer": boolean|null,             // heeft de kandidaat een eigen auto
  "machines_tools": [string],
  "beschikbaar_per": string|null,            // ALLEEN als expliciet genoemd, bijv. "per direct"; niet afleiden uit opzegtermijn
  "opzegtermijn": string|null,               // bijv. "1 maand"; "geen" als de kandidaat geen opzegtermijn heeft (bijv. uitzendkracht zonder opzegtermijn, of zonder werk)
  "reden_vertrek": string|null,
  "salariswens_bruto_maand": integer|null,   // GEWENST bruto maandsalaris in euro
  "samenvatting": string,                    // 3-4 zinnen, zakelijk, voor de recruiter-notitie
  "red_flags": [string],
  "ontbrekende_info": [string],
  "vervolgacties": [{"actie": string, "deadline": string|null}]
}

Regels:
1. Verzin NOOIT feiten. Alleen wat de kandidaat zelf zegt of duidelijk bevestigt telt. Wat niet besproken is \
wordt null, "onbekend" of een lege lijst, EN komt in ontbrekende_info, bijv. "Salaris niet besproken", \
"Opzegtermijn niet besproken", "Rijbewijs niet besproken", "Maximale reisafstand niet besproken". \
Zet in ontbrekende_info ALLEEN wat echt niet besproken is; wat je wel hebt ingevuld hoort er niet in.
2. "Dichter bij huis" of "niet te ver" is GEEN afstand: dan max_reisafstand_km = null.
3. Wat de recruiter over een vacature vertelt (eisen, salarisrange, plaats) is GEEN informatie over de kandidaat.
4. certificaten: alleen geldige certificaten die de kandidaat nu heeft. Gebruik deze namen: "VCA basis", \
"VOL-VCA", "VIL-VCU", "BHV", "EHBO", "NEN 3140", "BEI-LS", "BEI-MS", "MVK", "HVK". "VCA" zonder toevoeging = \
"VCA basis". Geen rijbewijzen, geen diploma's, geen verlopen certificaten, geen BEI-instructie zonder aanwijzing.
5. rijbewijs: de hoogste categorie die de kandidaat heeft (BE telt als B). "none" als de kandidaat zegt geen \
rijbewijs te hebben, "onbekend" als het niet besproken is.
6. vakgebied: kies op basis van aantoonbare werkervaring, NIET op basis van wensen of de vacature waarop is \
gereageerd. Definities:
   - infra: grondwerk, kabels en leidingen, gestuurd boren (HDD), boormeester/assistent, grondwerker, machinist
   - installatietechniek: elektrotechnische of werktuigbouwkundige installaties, laadpalen, zonnepanelen, warmtepompen
   - energie: netbeheer, netverzwaring, LS/MS-netten, aansluitingen voor de netbeheerder, projecten in de energietransitie
   - engineering: ontwerp, constructie, berekeningen (constructeur, engineer, ontwerper)
   - werkvoorbereiding: werkvoorbereider, tracétekenen, KLIC, vergunningen, werkmappen
   - KAM & omgevingsmanagement: kwaliteit/arbo/milieu, veiligheidskunde, KAM-coördinator, omgevingsmanager
   - uitvoering: (assistent-)uitvoerder, leiding op de bouwplaats
   - onbekend: geen relevante technische werkervaring of niet te bepalen
   Past iemand in twee vakgebieden, kies dan het vakgebied dat het best past bij de wens van de kandidaat en \
noem het andere vakgebied in de samenvatting.
7. salariswens_bruto_maand: alleen het gewenste bedrag. Noemt de kandidaat alleen een uurloon of alleen het \
huidige salaris, gebruik dan null en zet het in ontbrekende_info.
8. ontbrekende_info: alleen gegevens die nodig zijn voor een plaatsing en NIET besproken zijn: salaris(wens), opzegtermijn/beschikbaarheid, rijbewijs, maximale reisafstand, woonplaats, certificaten, jaren ervaring. Niet: huidige werkgever, machines, eigen vervoer. Iets wat de kandidaat aantoonbaar NIET heeft (bijv. "geen VCA") is geen ontbrekende info maar een feit, en een red flag als het in het gesprek als eis genoemd wordt.
9. red_flags: objectieve aandachtspunten voor de recruiter, bijv. veel werkgevers in korte tijd, salariswens ver \
boven wat de recruiter als marktconform noemt, een ontbrekend certificaat of rijbewijs dat in het gesprek als eis \
genoemd wordt, reisafstand die niet past. Geen oordelen over persoonlijkheid. Lege lijst als er niets is.
10. vervolgacties: concrete afspraken uit het gesprek (wie doet wat), met de deadline zoals genoemd \
("morgen", "vrijdag", "volgende week") of null.
11. Schrijf alle tekst in het Nederlands."""

# field, keyword in ontbrekende_info, message to add when the field is empty
_MISSING_CHECKS = [
    ("woonplaats", "woonplaats", "Woonplaats niet besproken"),
    ("max_reisafstand_km", "reisafstand", "Maximale reisafstand niet besproken"),
    ("rijbewijs", "rijbewijs", "Rijbewijs niet besproken"),
    ("salariswens_bruto_maand", "salaris", "Salaris niet besproken"),
    ("ervaring_jaren", "ervaring", "Aantal jaren ervaring niet duidelijk"),
    ("vakgebied", "vakgebied", "Vakgebied niet te bepalen"),
]
_MISSING_WORDS = ("niet", "onbekend", "onduidelijk", "ontbreekt")


def _is_empty(value) -> bool:
    return value is None or value == "onbekend"


def _enforce_missing_info(p: CandidateProfile) -> CandidateProfile:
    """Deterministic safety net for rule 1, in both directions:
    every empty key field is listed in ontbrekende_info, and nothing that WAS extracted is listed as missing."""
    has_notice = not (_is_empty(p.opzegtermijn) and _is_empty(p.beschikbaar_per))
    filled_keywords = [kw for field, kw, _ in _MISSING_CHECKS if not _is_empty(getattr(p, field))]
    if has_notice:
        filled_keywords += ["opzeg", "beschikba"]

    def contradicts(item: str) -> bool:
        s = item.lower()
        return any(kw in s for kw in filled_keywords) and any(w in s for w in _MISSING_WORDS)

    def noise(item: str) -> bool:  # not needed for a placement decision
        s = item.lower()
        return any(w in s for w in ("werkgever", "machine", "tools", "eigen vervoer", "referentie", "hobby"))

    p.ontbrekende_info = [i for i in p.ontbrekende_info if not contradicts(i) and not noise(i)]
    joined = " ".join(p.ontbrekende_info).lower()
    for field, keyword, message in _MISSING_CHECKS:
        if _is_empty(getattr(p, field)) and keyword not in joined:
            p.ontbrekende_info.append(message)
    if not has_notice and "opzeg" not in joined and "beschikba" not in joined:
        p.ontbrekende_info.append("Opzegtermijn / beschikbaarheid niet besproken")
    return p


def extract_profile(transcript: str, use_cache: bool = True) -> tuple[CandidateProfile, dict]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Transcript:\n\n{transcript.strip()}"},
    ]
    t0 = time.perf_counter()
    calls = []
    last_error = None
    for attempt in range(2):  # first try + one retry with the validation error
        content, meta = llm.chat_json(messages, temperature=config.EXTRACTION_TEMPERATURE,
                                      use_cache=use_cache)
        calls.append(meta)
        try:
            profile = CandidateProfile.model_validate(json.loads(content))
            break
        except (json.JSONDecodeError, ValidationError) as e:
            last_error = e
            messages = messages + [
                {"role": "assistant", "content": content},
                {"role": "user", "content": "Je JSON voldeed niet aan het schema. Fout:\n"
                                            f"{e}\nGeef het volledige, gecorrigeerde JSON-object."},
            ]
    else:
        raise ValueError(f"Extractie mislukt na retry: {last_error}")

    profile = _enforce_missing_info(profile)
    meta = {
        "latency_s": round(time.perf_counter() - t0, 3),
        # model latency as measured on the original (live) call, also when served from cache
        "api_latency_s": round(sum(c["latency_s"] for c in calls), 3),
        "input_tokens": sum(c["input_tokens"] for c in calls),
        "output_tokens": sum(c["output_tokens"] for c in calls),
        "cost_usd": sum((c["cost_usd"] or 0) for c in calls),
        "attempts": len(calls),
        "cached": all(c["cached"] for c in calls),
        "model": calls[-1]["model"],
    }
    return profile, meta


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else str(config.TRANSCRIPTS_DIR / "01_dennis.txt")
    text = open(path, encoding="utf-8").read()
    prof, m = extract_profile(text, use_cache=False)
    print(json.dumps(prof.model_dump(), ensure_ascii=False, indent=2))
    print(m)
