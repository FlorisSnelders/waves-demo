"""Brand assets: optional Waves logo + its blue.

The app shows waves.svg (or waves.png) at the top of the sidebar when the file is in this folder.
After adding waves.svg, run `python brand.py` once: it reads the logo's blue fill and writes it to
.streamlit/config.toml as the theme's primaryColor (default #1E6FD9).
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CONFIG_TOML = ROOT / ".streamlit" / "config.toml"
DEFAULT_BLUE = "#1E6FD9"


def logo_path() -> Path | None:
    for name in ("waves.svg", "waves.png"):
        if (ROOT / name).exists():
            return ROOT / name
    return None


def svg_blue(path: Path) -> str | None:
    """The most saturated blue-ish fill colour in the SVG, or None."""
    text = path.read_text(encoding="utf-8", errors="ignore")
    best, best_sat = None, 0.0
    for hexcol in re.findall(r"fill\s*[:=]\s*[\"']?\s*(#[0-9a-fA-F]{6}|#[0-9a-fA-F]{3})\b", text):
        h = hexcol.lstrip("#")
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        sat = (max(r, g, b) - min(r, g, b)) / 255
        if b >= max(r, g) and b > 60 and sat > best_sat:
            best, best_sat = f"#{h.upper()}", sat
    return best


def main() -> None:
    logo = logo_path()
    if logo is None or logo.suffix != ".svg":
        print(f"Geen waves.svg gevonden; primaryColor blijft {DEFAULT_BLUE} (of wat er nu staat).")
        return
    blue = svg_blue(logo)
    if not blue:
        print("Geen blauwe fill-kleur gevonden in waves.svg; config ongewijzigd.")
        return
    toml = CONFIG_TOML.read_text(encoding="utf-8")
    toml = re.sub(r'^primaryColor\s*=.*$', f'primaryColor = "{blue}"          # uit waves.svg', toml, flags=re.M)
    CONFIG_TOML.write_text(toml, encoding="utf-8")
    print(f"primaryColor = {blue} (uit waves.svg). Herstart streamlit om het toe te passen.")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
