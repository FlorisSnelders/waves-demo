"""Waves Network: belgesprek -> gespreksnotitie -> top 3 vacatures met uitleg.  Start: streamlit run app.py"""
from __future__ import annotations

import html
import json

import streamlit as st

import config
from brand import logo_path
from match import FACTOR_LABELS
from eval import summary_table
from precompute import (crm_payload, example_transcripts, load_result, normalize_transcript, process_transcript,
                        save_result, test_transcripts, transcript_hash)

LOGO = logo_path()
# Without a model connection (the online version) only the precomputed example calls are offered.
LIVE = bool(config.OPENAI_API_KEY or config.OPENAI_BASE_URL)
st.set_page_config(page_title="Waves Network", page_icon=str(LOGO) if LOGO else "🌊", layout="wide")
# Product look: no developer chrome (toolbarMode = "minimal" in .streamlit/config.toml does most of this).
st.markdown("""<style>
#MainMenu, [data-testid="stMainMenu"], [data-testid="stAppDeployButton"], .stDeployButton,
[data-testid="stStatusWidget"] {display: none !important;}
[data-testid="stSidebar"] .credit {color: #8A94A6; font-size: 0.75rem; margin-top: 1.5rem;}
table.factors {width: 100%; border-collapse: collapse; font-size: 0.9rem; table-layout: auto;}
table.factors th {text-align: left; font-weight: 600; color: #5B6577; border-bottom: 1px solid #DDE3EC;
                  padding: 6px 8px;}
table.factors td {border-bottom: 1px solid #EEF1F6; padding: 6px 8px; vertical-align: top;}
table.factors td.f-name {white-space: nowrap; font-weight: 500;}
table.factors td.f-score {white-space: nowrap; text-align: center; width: 4.5rem;}
table.factors td.f-score span {display: inline-block; min-width: 2.6rem; padding: 1px 8px; border-radius: 10px;
                               font-weight: 700;}
table.factors td.f-text {white-space: normal; overflow-wrap: anywhere; line-height: 1.35;}
</style>""", unsafe_allow_html=True)

FIELD_ROWS = [
    ("naam", "Naam"), ("woonplaats", "Woonplaats"), ("max_reisafstand_km", "Max. reisafstand (km)"),
    ("vakgebied", "Vakgebied"), ("huidige_functie", "Huidige functie"), ("huidige_werkgever", "Huidige werkgever"),
    ("ervaring_jaren", "Ervaring (jaren)"), ("niveau", "Niveau (afgeleid)"), ("opleiding", "Opleiding"),
    ("certificaten", "Certificaten"),
    ("rijbewijs", "Rijbewijs"), ("eigen_vervoer", "Eigen vervoer"), ("machines_tools", "Machines / tools"),
    ("beschikbaar_per", "Beschikbaar per"), ("opzegtermijn", "Opzegtermijn"), ("reden_vertrek", "Reden vertrek"),
    ("salariswens_bruto_maand", "Salariswens (bruto/mnd)"),
]


def fmt(key: str, value) -> str:
    if value is None or value == [] or value == "onbekend":
        return "—"
    if key == "rijbewijs" and value == "none":
        return "Geen rijbewijs"
    if key == "vakgebied":
        return config.VAKGEBIED_LABELS.get(value, value)
    if key == "niveau":
        return value.capitalize()
    if isinstance(value, bool):
        return "Ja" if value else "Nee"
    if isinstance(value, list):
        return ", ".join(map(str, value))
    if key == "salariswens_bruto_maand":
        return f"€ {value:,.0f}".replace(",", ".")
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def score_color(score100: float) -> tuple[str, str]:
    """(text colour, background) for a 0-100 factor score: green >= 70, orange 40-69, red < 40."""
    if score100 >= 70:
        return "#146C2E", "#E3F4E8"
    if score100 >= 40:
        return "#8A4B00", "#FFF1DC"
    return "#A61B1B", "#FDE5E5"


def factor_table(m: dict) -> str:
    """Factor | Score (0-100, coloured) | Uitleg (full text, wrapped)."""
    rows = []
    for key, label in FACTOR_LABELS.items():
        f = m["factoren"][key]
        score100 = round(f["score"] * 100)
        fg, bg = score_color(score100)
        uitleg = html.escape(m["uitleg"].get(key) or f["detail"])
        rows.append(
            f'<tr><td class="f-name">{label}</td>'
            f'<td class="f-score"><span style="color:{fg};background:{bg}">{score100}</span></td>'
            f'<td class="f-text">{uitleg}</td></tr>')
    return ('<table class="factors"><thead><tr><th>Factor</th><th>Score</th><th>Uitleg</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def example_label(path) -> str:
    num, _, name = path.stem.partition("_")
    label = "-".join(part.capitalize() for part in name.split("-"))
    if num.startswith("t"):  # hold-out test set
        return f"Test {num[1:]} · {label}"
    return f"{num} · {label}"


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    if LOGO:
        st.logo(str(LOGO), size="large")
        st.title("Waves Network")
    else:
        st.title("🌊 Waves Network")
    st.caption("Belgesprek → gespreksnotitie → top 3 vacatures")

    bron = (st.radio("Transcript", ["Voorbeeldgesprek", "Eigen transcript plakken"], horizontal=False)
            if LIVE else "Voorbeeldgesprek")
    if bron == "Voorbeeldgesprek":
        files = example_transcripts() + test_transcripts()
        default = next((i for i, f in enumerate(files) if f.stem.startswith("10_")), 0)  # Tim: the near-miss
        choice = st.selectbox("Kies een gesprek", files, index=default, format_func=example_label)
        transcript = choice.read_text(encoding="utf-8")
        bron_label = choice.stem
    else:
        transcript = st.text_area("Plak hier het transcript", height=260,
                                  placeholder="Recruiter: Goedemiddag, met Waves...\nKandidaat: ...")
        bron_label = "geplakt"

    go = st.button("Verwerk gesprek", type="primary", width="stretch")

    with st.expander("Instellingen", expanded=False):
        fast_mode = st.toggle("Snelle modus (vooraf verwerkt)", value=True,
                              help="Aan: toont het vooraf verwerkte resultaat als dat er is (werkt ook zonder "
                                   "internet); anders wordt het gesprek live verwerkt. Uit: altijd live verwerken."
                              ) if LIVE else True
        st.markdown(f"**Taalmodel:** `{config.LLM_MODEL}`  \n**Embeddings:** `{config.EMBED_MODEL}`")
        weights = " · ".join(f"{FACTOR_LABELS[k].lower()} {w:.0%}" for k, w in config.FILTER_WEIGHTS.items())
        st.markdown(
            f"**Zo werkt de score (0–100)**  \n"
            f"{config.SEMANTIC_WEIGHT:.0%} komt uit hoe goed werkervaring en functie inhoudelijk aansluiten op de "
            f"vacaturetekst. {config.FILTER_WEIGHT:.0%} komt uit de harde punten: {weights}. "
            f"Niets sluit een kandidaat uit: een tekort kost punten en geeft een waarschuwing. "
            f"Onder {config.NO_MATCH_THRESHOLD} is er geen sterke match.")

    st.markdown('<div class="credit">Prototype · Floris Snelders</div>', unsafe_allow_html=True)

transcript = normalize_transcript(transcript or "")
current_hash = transcript_hash(transcript) if transcript else None

# ---------------------------------------------------------------- processing
if go:
    if not transcript:
        st.sidebar.error("Geen transcript om te verwerken.")
    else:
        # Fast mode: show the precomputed result instantly (no fake delay). Otherwise process live, step by step.
        result = load_result(transcript) if fast_mode else None
        if result is None:
            progress_box = st.empty()
            try:
                with progress_box.status("Gesprek analyseren…", expanded=True) as status:
                    def step(msg: str) -> None:
                        status.update(label=msg)
                        st.write(msg)
                    result = process_transcript(transcript, use_cache=fast_mode, bron=bron_label, progress=step)
                    save_result(result)
                progress_box.empty()  # the result view looks the same in both modes
            except Exception as e:  # a readable message instead of a stack trace during the demo
                progress_box.empty()
                result = None
                st.session_state.pop("result", None)
                st.error("Dit gesprek kon niet live verwerkt worden: er is geen verbinding met het taalmodel. "
                         "Kies een voorbeeldgesprek (die staan klaar) of probeer het zo opnieuw.")
                st.caption(f"Details: {type(e).__name__}: {e}")
        if result is not None:
            st.session_state["result"] = {"hash": current_hash, "data": result}

state = st.session_state.get("result")
result = state["data"] if state and state["hash"] == current_hash else None

st.caption("Prototype van Floris Snelders, geen officiële tool van Waves. "
           "Alle gesprekken, kandidaten, werkgevers en vacatures zijn fictief."
           + ("" if LIVE else " De voorbeeldgesprekken zijn vooraf door het taalmodel verwerkt."))
tab_main, tab_eval = st.tabs(["Gesprek → match", "Evaluatie"])

# ---------------------------------------------------------------- main tab
with tab_main:
    with st.expander("Transcript", expanded=False):
        if transcript:
            with st.container(height=380):
                for line in transcript.splitlines():
                    speaker, sep, rest = line.partition(":")
                    st.markdown(f"**{speaker}:**{rest}" if sep and len(speaker) < 20 else line)
        else:
            st.caption("Nog geen transcript.")

    if result is None:
        st.info("Kies links een gesprek en klik op **Verwerk gesprek**.")
    else:
        p = result["profiel"]
        top = result["matches"]

        head1, head2, head3 = st.columns([2, 2, 1])
        head1.subheader(p.get("naam") or "Onbekende kandidaat")
        head1.caption(f"{fmt('huidige_functie', p.get('huidige_functie'))} · "
                      f"{fmt('woonplaats', p.get('woonplaats'))}")
        head2.info(f"👥 Voorgesteld team: **{result['team']}**")
        head3.metric("Beste score", f"{top[0]['score']:.0f}" if top else "—")

        left, right = st.columns([1, 1.25], gap="large")

        # ---- left: note
        with left:
            st.markdown("### Gespreksnotitie")
            st.write(p["samenvatting"])
            st.dataframe(
                [{"Veld": label, "Waarde": fmt(key, p.get(key))} for key, label in FIELD_ROWS],
                hide_index=True, width="stretch", height=(len(FIELD_ROWS) + 1) * 35 + 3,
            )
            if p["red_flags"]:
                st.markdown("**Red flags**")
                for flag in p["red_flags"]:
                    st.error(flag, icon="🚩")
            if p["ontbrekende_info"]:
                st.markdown("**Ontbrekende info** (nog uitvragen)")
                for item in p["ontbrekende_info"]:
                    st.warning(item, icon="❔")
            if p["vervolgacties"]:
                st.markdown("**Vervolgacties**")
                st.markdown("\n".join(
                    f"- ☐ {a['actie']}" + (f" — *{a['deadline']}*" if a.get("deadline") else "")
                    for a in p["vervolgacties"]))

        # ---- right: matches
        with right:
            st.markdown("### Top 3 vacatures")
            if result["geen_sterke_match"]:
                st.warning(f"Geen sterke match: de hoogste score is {top[0]['score']:.0f} "
                           f"(drempel {config.NO_MATCH_THRESHOLD}). Advies: kandidaat in de pool houden.", icon="ℹ️")
            for i, m in enumerate(top, start=1):
                with st.container(border=True):
                    st.markdown(f"**{i}. {m['titel']}**  \n{m['werkgever']} · {m['plaats']}"
                                + (f" · {m['salaris_indicatie']}" if m.get("salaris_indicatie") else ""))
                    st.progress(min(m["score"] / 100, 1.0), text=f"Score {m['score']:.0f} / 100")
                    for f in m["factoren"].values():
                        if f.get("waarschuwing"):
                            st.markdown(f":orange[{f['waarschuwing']}]")
                    if m.get("oordeel"):
                        st.markdown(f"**Oordeel:** {m['oordeel']}")
                    st.markdown(factor_table(m), unsafe_allow_html=True)

        # ---- bottom: export
        st.divider()
        payload = crm_payload(result)
        with st.expander("Ruwe JSON"):
            st.json(payload, expanded=False)
        st.download_button("CRM-ready JSON", data=json.dumps(payload, ensure_ascii=False, indent=2),
                           file_name=f"waves_{(p.get('naam') or 'kandidaat').replace(' ', '_').lower()}.json",
                           mime="application/json")

# ---------------------------------------------------------------- evaluation tab
with tab_eval:
    st.markdown("### Evaluatie: ontwikkelset vs testset")
    if not config.EVAL_PATH.exists():
        st.info("Nog geen evaluatie. Draai eerst `python precompute.py` en daarna `python eval.py`.")
    else:
        ev = json.loads(config.EVAL_PATH.read_text(encoding="utf-8"))
        if "sets" not in ev:
            st.info("Verouderd evaluatiebestand. Draai `python eval.py` opnieuw.")
        else:
            header, rows = summary_table(ev)
            table = ["| " + " | ".join(header) + " |", "|---|" + "---:|" * (len(header) - 1)]
            table += ["| " + " | ".join(r) + " |" for r in rows]
            st.markdown("\n".join(table))
            st.markdown(f"_{ev['noot']}_")
            st.caption(f"Ontwikkelset: hierop zijn prompts en gewichten afgestemd, dus deze cijfers zijn optimistisch. "
                       f"Geen-match telt als goed bij een topscore onder {ev['drempel_geen_match']}. "
                       f"Gegenereerd op {ev['gegenereerd_op']}.")
            for key, data in ev["sets"].items():
                with st.expander(f"Per gesprek: {data['label']} ({data['n']})", expanded=(key == "test")):
                    st.dataframe(data["per_transcript"], hide_index=True, width="stretch")
                    if data["fouten"]:
                        st.markdown("**Afwijkingen t.o.v. ground truth**")
                        st.dataframe(data["fouten"], hide_index=True, width="stretch")
                    else:
                        st.caption("Geen afwijkingen t.o.v. de ground truth.")
