"""Pydantic models + normalisation helpers shared by extraction, matching and evaluation."""
from __future__ import annotations

import re
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

Vakgebied = Literal[
    "infra", "installatietechniek", "energie", "engineering",
    "werkvoorbereiding", "KAM & omgevingsmanagement", "uitvoering", "onbekend",
]
Rijbewijs = Literal["none", "B", "C", "CE", "onbekend"]

# ---------------------------------------------------------------- normalisation
CERT_CANONICAL = ["VCA basis", "VOL-VCA", "VIL-VCU", "BHV", "EHBO", "NEN 3140",
                  "BEI-LS", "BEI-MS", "MVK", "HVK"]

# A certificate on the left also satisfies the requirements on the right.
CERT_IMPLIES = {
    "VIL-VCU": {"VOL-VCA", "VCA basis"},
    "VOL-VCA": {"VCA basis"},
    "HVK": {"MVK"},
}


def normalize_cert(raw: str) -> str:
    s = raw.lower().replace("-", " ").replace("_", " ")
    s = re.sub(r"[^a-z0-9* ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    if "vil" in s or "vcu" in s:
        return "VIL-VCU"
    if "vca" in s:
        return "VOL-VCA" if "vol" in s else "VCA basis"
    if "3140" in s:
        return "NEN 3140"
    if "bei" in s:
        return "BEI-MS" if "ms" in s.split() or "midden" in s else "BEI-LS"
    if "hvk" in s or "hogere veiligheid" in s or "hoger veiligheid" in s:
        return "HVK"
    if "mvk" in s or "middelbare veiligheid" in s or "middelbaar veiligheid" in s:
        return "MVK"
    if "bhv" in s or "bedrijfshulp" in s:
        return "BHV"
    if "ehbo" in s:
        return "EHBO"
    return raw.strip()


def normalize_certs(certs: list[str]) -> list[str]:
    out: list[str] = []
    for c in certs or []:
        if not c or not str(c).strip():
            continue
        n = normalize_cert(str(c))
        if n not in out:
            out.append(n)
    return out


def expand_certs(certs: list[str]) -> set[str]:
    """Normalised certs plus everything they imply (VOL-VCA -> VCA basis, HVK -> MVK)."""
    have = set(normalize_certs(certs))
    for c in list(have):
        have |= CERT_IMPLIES.get(c, set())
    return have


def normalize_rijbewijs(raw) -> str:
    if raw is None:
        return "onbekend"
    s = str(raw).strip().upper().replace("RIJBEWIJS", "").strip()
    if s in {"", "ONBEKEND", "UNKNOWN", "NULL", "?"}:
        return "onbekend"
    if s in {"NONE", "GEEN", "NEE", "NO"}:
        return "none"
    if "CE" in s or "C+E" in s:
        return "CE"
    if s.startswith("C"):
        return "C"
    if s.startswith("B"):  # B, BE
        return "B"
    return "onbekend"


def normalize_vakgebied(raw) -> str:
    if not raw:
        return "onbekend"
    s = str(raw).strip().lower()
    if "kam" in s or "omgeving" in s or "veiligheid" in s:
        return "KAM & omgevingsmanagement"
    for key in ["installatietechniek", "energie", "engineering", "werkvoorbereiding", "uitvoering"]:
        if key in s:
            return key
    if "infra" in s:
        return "infra"
    return "onbekend"


# ---------------------------------------------------------------- models
_PLACEHOLDERS = {"", "onbekend", "niet besproken", "niet genoemd", "n.v.t.", "nvt", "unknown", "null", "none", "-"}


class Vervolgactie(BaseModel):
    actie: str
    deadline: Optional[str] = None


class CandidateProfile(BaseModel):
    naam: Optional[str] = None
    woonplaats: Optional[str] = None
    max_reisafstand_km: Optional[int] = None
    vakgebied: Vakgebied = "onbekend"
    huidige_functie: Optional[str] = None
    huidige_werkgever: Optional[str] = None
    ervaring_jaren: Optional[float] = None
    opleiding: Optional[str] = None
    certificaten: list[str] = Field(default_factory=list)
    rijbewijs: Rijbewijs = "onbekend"
    eigen_vervoer: Optional[bool] = None
    machines_tools: list[str] = Field(default_factory=list)
    beschikbaar_per: Optional[str] = None
    opzegtermijn: Optional[str] = None
    reden_vertrek: Optional[str] = None
    salariswens_bruto_maand: Optional[int] = None
    samenvatting: str
    red_flags: list[str] = Field(default_factory=list)
    ontbrekende_info: list[str] = Field(default_factory=list)
    vervolgacties: list[Vervolgactie] = Field(default_factory=list)

    @field_validator("naam", "woonplaats", "huidige_functie", "huidige_werkgever", "opleiding",
                     "beschikbaar_per", "opzegtermijn", "reden_vertrek", mode="before")
    @classmethod
    def _placeholder_to_none(cls, v):
        if isinstance(v, str) and v.strip().lower() in _PLACEHOLDERS:
            return None
        return v

    @field_validator("max_reisafstand_km", "ervaring_jaren", "salariswens_bruto_maand", "eigen_vervoer",
                     mode="before")
    @classmethod
    def _placeholder_number_to_none(cls, v):
        if isinstance(v, str) and v.strip().lower() in _PLACEHOLDERS:
            return None
        return v

    @field_validator("vakgebied", mode="before")
    @classmethod
    def _vakgebied(cls, v):
        return normalize_vakgebied(v)

    @field_validator("rijbewijs", mode="before")
    @classmethod
    def _rijbewijs(cls, v):
        return normalize_rijbewijs(v)

    @field_validator("certificaten", mode="before")
    @classmethod
    def _certs(cls, v):
        return normalize_certs(v or [])

    @field_validator("certificaten", "machines_tools", "red_flags", "ontbrekende_info",
                     "vervolgacties", mode="before")
    @classmethod
    def _none_to_list(cls, v):
        return [] if v is None else v

    @field_validator("samenvatting")
    @classmethod
    def _samenvatting(cls, v: str):
        if not v or len(v.strip()) < 20:
            raise ValueError("samenvatting moet 3-4 volledige zinnen bevatten")
        return v.strip()


class FactorScore(BaseModel):
    score: float  # 0-1
    waarschuwing: Optional[str] = None
    detail: str = ""


class Match(BaseModel):
    vacature_id: str
    titel: str
    werkgever: str
    plaats: str
    vakgebied: str
    score: float  # 0-100
    semantisch: float  # 0-1 (rescaled)
    filter_fit: float  # 0-1 (weighted)
    factoren: dict[str, FactorScore]
    afstand_km: Optional[float] = None
    salaris_indicatie: Optional[str] = None
    uitleg: dict[str, str] = Field(default_factory=dict)  # factor -> one-line reason (LLM)
    oordeel: Optional[str] = None  # 1-sentence verdict (LLM)

    @property
    def waarschuwingen(self) -> list[str]:
        return [f.waarschuwing for f in self.factoren.values() if f.waarschuwing]
