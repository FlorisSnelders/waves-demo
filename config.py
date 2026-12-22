"""Central configuration. Everything tunable lives here, so the demo can be explained in one file."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

# --- Provider (swap to Azure OpenAI EU / OpenAI EU project / local Ollama via config only) ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_BASE_URL = (os.getenv("OPENAI_BASE_URL") or "").strip() or None
LLM_MODEL = (os.getenv("LLM_MODEL") or "").strip() or "gpt-4o-mini"
EMBED_MODEL = (os.getenv("EMBED_MODEL") or "").strip() or "text-embedding-3-small"
EXTRACTION_TEMPERATURE = 0.0

# --- Paths ---
DATA_DIR = ROOT / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
VACANCIES_PATH = DATA_DIR / "vacancies.json"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"
# Hold-out set: written after the prompts were frozen; never used to tune anything.
TEST_TRANSCRIPTS_DIR = DATA_DIR / "transcripts_test"
GROUND_TRUTH_TEST_PATH = DATA_DIR / "ground_truth_test.json"
CACHE_DIR = ROOT / "cache"
RESULTS_DIR = ROOT / "results"
EVAL_PATH = RESULTS_DIR / "eval.json"

# --- Domain ---
# "infra" = infra / ondergrondse infra.
VAKGEBIEDEN = [
    "infra",
    "installatietechniek",
    "energie",
    "engineering",
    "werkvoorbereiding",
    "KAM & omgevingsmanagement",
    "uitvoering",
]
VAKGEBIED_LABELS = {
    "infra": "Infra / ondergrondse infra",
    "installatietechniek": "Installatietechniek",
    "energie": "Energie",
    "engineering": "Engineering",
    "werkvoorbereiding": "Werkvoorbereiding",
    "KAM & omgevingsmanagement": "KAM & omgevingsmanagement",
    "uitvoering": "Uitvoering",
    "onbekend": "Onbekend",
}
# Pairs of fields that are close enough to count as a partial match.
RELATED_VAKGEBIEDEN = [
    ("infra", "uitvoering"),
    ("infra", "werkvoorbereiding"),
    ("uitvoering", "werkvoorbereiding"),
    ("energie", "installatietechniek"),
]

# --- Matching ---
SEMANTIC_WEIGHT = 0.4
FILTER_WEIGHT = 0.6
FILTER_WEIGHTS = {  # must sum to 1.0
    "vakgebied": 0.30,
    "niveau": 0.10,
    "certificaten": 0.20,
    "ervaring": 0.10,
    "afstand": 0.20,
    "rijbewijs": 0.10,
}
assert abs(sum(FILTER_WEIGHTS.values()) - 1.0) < 1e-9

# Seniority, derived in code (not by the LLM) from ervaring_jaren and huidige_functie:
# < 3 years junior, 3-8 medior, > 8 senior; a title word caps the level.
NIVEAUS = ["junior", "medior", "senior"]
NIVEAU_JUNIOR_BELOW = 3
NIVEAU_SENIOR_ABOVE = 8
NIVEAU_TITLE_CAPS = {"leerling": "junior", "assistent": "medior"}
NIVEAU_SCORE = {0: 1.0, 1: 0.5, 2: 0.1}  # levels apart -> score
FIELD_SCORE = {"exact": 1.0, "verwant": 0.5, "anders": 0.0, "onbekend": 0.0}
DEFAULT_MAX_KM = 50
DISTANCE_ZERO_AT = 0.5  # beyond the max, the distance score drops linearly to 0 at max + 50%
ROAD_FACTOR = 1.3  # haversine x 1.3 ~ road distance
TOP_K = 3
NO_MATCH_THRESHOLD = 60  # top score below this = "geen sterke match"
# The semantic score is relative (min-max over the vacancy set), so the best of a bad set is 1.0.
# The absolute cosine gets a label so the explanation/UI can still say "zwak". Calibrated on the demo data:
# true best matches 0.72-0.88, no-match candidates' best 0.58-0.60.
SEMANTIC_STRONG = 0.75
SEMANTIC_OK = 0.68
# The relative score is damped only when the absolute fit is weak ("zwak"): x 0 at cosine <= FLOOR,
# x 1 from SEMANTIC_OK up. So "best of a bad set" no longer shows as 100, while decent fits keep plain min-max
# (damping in the 0.68-0.75 band amplified embedding noise between near-duplicate vacancies).
SEMANTIC_FLOOR = 0.55

# --- Cost estimate (USD per 1M tokens: input, output). Unknown models -> no estimate. ---
PRICES_PER_1M = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1-nano": (0.10, 0.40),
    "text-embedding-3-small": (0.02, 0.0),
    "text-embedding-3-large": (0.13, 0.0),
}
