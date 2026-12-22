"""Hardcoded town coordinates + estimated road distance (haversine x 1.3). No network needed."""
from __future__ import annotations

import math
import re
import unicodedata

import config

TOWNS: dict[str, tuple[float, float]] = {
    # vacancy locations
    "Rotterdam": (51.9244, 4.4777), "Gorinchem": (51.8306, 4.9747), "Almere": (52.3508, 5.2647),
    "Amsterdam": (52.3676, 4.9041), "Breda": (51.5719, 4.7683), "Tilburg": (51.5555, 5.0913),
    "Heesch": (51.7325, 5.5250), "Elst": (51.9192, 5.8486), "Utrecht": (52.0907, 5.1214),
    "Eindhoven": (51.4416, 5.4697),
    # candidate locations in the demo data
    "Dordrecht": (51.8133, 4.6901), "Hardinxveld-Giessendam": (51.8236, 4.8389),
    "Oss": (51.7650, 5.5180), "Lelystad": (52.5185, 5.4714), "Etten-Leur": (51.5706, 4.6356),
    "'s-Hertogenbosch": (51.6978, 5.3037), "Nieuwegein": (52.0291, 5.0807),
    "Arnhem": (51.9851, 5.8987), "Groningen": (53.2194, 6.5665), "Helmond": (51.4793, 5.6570),
    "Veldhoven": (51.4183, 5.4043), "Zwolle": (52.5168, 6.0830), "Den Helder": (52.9563, 4.7601),
    "Schiedam": (51.9192, 4.3988),
    # other towns, so pasted transcripts usually resolve too
    "Den Haag": (52.0705, 4.3007), "Haarlem": (52.3874, 4.6462), "Leiden": (52.1601, 4.4970),
    "Delft": (52.0116, 4.3571), "Zoetermeer": (52.0607, 4.4940), "Gouda": (52.0115, 4.7105),
    "Alphen aan den Rijn": (52.1291, 4.6553), "Woerden": (52.0852, 4.8834),
    "Vlaardingen": (51.9122, 4.3419), "Maassluis": (51.9233, 4.2500),
    "Spijkenisse": (51.8450, 4.3291), "Capelle aan den IJssel": (51.9293, 4.5778),
    "Barendrecht": (51.8567, 4.5344), "Ridderkerk": (51.8700, 4.6042),
    "Zwijndrecht": (51.8150, 4.6390), "Papendrecht": (51.8317, 4.6875),
    "Sliedrecht": (51.8213, 4.7737), "Leerdam": (51.8933, 5.0920), "Rijswijk": (52.0363, 4.3250),
    "Naaldwijk": (51.9944, 4.2097), "Zaandam": (52.4381, 4.8264), "Hoofddorp": (52.3061, 4.6907),
    "Amstelveen": (52.3114, 4.8701), "Purmerend": (52.5050, 4.9592), "Hoorn": (52.6425, 5.0597),
    "Alkmaar": (52.6324, 4.7534), "Heerhugowaard": (52.6650, 4.8417), "Hilversum": (52.2292, 5.1669),
    "Huizen": (52.2994, 5.2450), "Amersfoort": (52.1561, 5.3878), "Soest": (52.1733, 5.2917),
    "Zeist": (52.0894, 5.2329), "Houten": (52.0286, 5.1681), "Culemborg": (51.9558, 5.2270),
    "Veenendaal": (52.0283, 5.5589), "Ede": (52.0402, 5.6649), "Wageningen": (51.9692, 5.6654),
    "Barneveld": (52.1400, 5.5847), "Nijkerk": (52.2200, 5.4861), "Harderwijk": (52.3420, 5.6200),
    "Apeldoorn": (52.2112, 5.9699), "Deventer": (52.2661, 6.1552), "Zutphen": (52.1383, 6.2014),
    "Doetinchem": (51.9654, 6.2886), "Winterswijk": (51.9722, 6.7194), "Nijmegen": (51.8126, 5.8372),
    "Tiel": (51.8862, 5.4290), "Zaltbommel": (51.8100, 5.2486), "Enschede": (52.2215, 6.8937),
    "Hengelo": (52.2658, 6.7931), "Almelo": (52.3567, 6.6625), "Kampen": (52.5550, 5.9114),
    "Meppel": (52.6956, 6.1944), "Steenwijk": (52.7875, 6.1194), "Dronten": (52.5250, 5.7181),
    "Emmen": (52.7792, 6.9069), "Assen": (52.9925, 6.5649), "Hoogeveen": (52.7225, 6.4764),
    "Leeuwarden": (53.2012, 5.7999), "Drachten": (53.1050, 6.0983), "Sneek": (53.0328, 5.6583),
    "Heerenveen": (52.9597, 5.9206), "Maastricht": (50.8514, 5.6910), "Heerlen": (50.8882, 5.9795),
    "Sittard": (51.0016, 5.8695), "Roermond": (51.1942, 5.9870), "Venlo": (51.3704, 6.1724),
    "Weert": (51.2517, 5.7069), "Uden": (51.6600, 5.6194), "Veghel": (51.6167, 5.5486),
    "Boxtel": (51.5908, 5.3292), "Vught": (51.6530, 5.2870), "Rosmalen": (51.7167, 5.3650),
    "Oisterwijk": (51.5792, 5.1889), "Waalwijk": (51.6826, 5.0703), "Oosterhout": (51.6450, 4.8597),
    "Roosendaal": (51.5308, 4.4653), "Bergen op Zoom": (51.4949, 4.2911),
    "Middelburg": (51.4988, 3.6136), "Vlissingen": (51.4426, 3.5736), "Goes": (51.5047, 3.8886),
    "Berghem": (51.7700, 5.5700), "Werkendam": (51.8100, 4.8940),
}

ALIASES = {
    "den bosch": "'s-Hertogenbosch", "s hertogenbosch": "'s-Hertogenbosch",
    "hertogenbosch": "'s-Hertogenbosch", "gorkum": "Gorinchem", "hardinxveld": "Hardinxveld-Giessendam",
    "giessendam": "Hardinxveld-Giessendam", "s gravenhage": "Den Haag", "the hague": "Den Haag",
    "dordt": "Dordrecht", "capelle": "Capelle aan den IJssel", "alphen": "Alphen aan den Rijn",
}


def _key(name: str) -> str:
    s = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    s = re.sub(r"\(.*?\)", " ", s)          # "Elst (Gld)" -> "Elst"
    s = s.split(",")[0]                       # "Arnhem, Arnhem-Zuid" -> "Arnhem"
    s = re.sub(r"[^a-z ]", " ", s.replace("-", " "))
    return re.sub(r"\s+", " ", s).strip()


_INDEX = {_key(name): name for name in TOWNS}
_INDEX.update({_key(alias): name for alias, name in ALIASES.items()})


def resolve_town(name: str | None) -> str | None:
    """Return the canonical town name, or None if unknown."""
    if not name:
        return None
    k = _key(name)
    if k in _INDEX:
        return _INDEX[k]
    # "Arnhem-Zuid", "Rotterdam Zuid", "Helmond Brandevoort": try the leading words
    words = k.split()
    for n in range(len(words) - 1, 0, -1):
        if " ".join(words[:n]) in _INDEX:
            return _INDEX[" ".join(words[:n])]
    return None


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def road_km(town_a: str | None, town_b: str | None) -> float | None:
    """Estimated road distance in km, or None if either town is unknown."""
    a, b = resolve_town(town_a), resolve_town(town_b)
    if not a or not b:
        return None
    return round(haversine_km(TOWNS[a], TOWNS[b]) * config.ROAD_FACTOR, 1)
