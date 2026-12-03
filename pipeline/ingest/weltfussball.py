"""Scrape Bundesliga head coaches (Trainer) per match from weltfussball.de.

Caches per-season parsed coach records under
``data/raw/weltfussball/coaches_{season_year}.json`` so repeated runs are instant.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

from pipeline.paths import RAW, SEASONS
from pipeline.team_map import OL_TO_SLUG, slug_from_ol

WF_BASE = "https://www.weltfussball.de"
WF_DIR = RAW / "weltfussball"
WF_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
    "Accept-Language": "de-DE,de;q=0.9,en;q=0.8",
}

WF_TO_SLUG: dict[str, str] = {
    "Bayern München": "bayern",
    "FC Bayern München": "bayern",
    "Borussia Dortmund": "dortmund",
    "RB Leipzig": "leipzig",
    "Bayer Leverkusen": "leverkusen",
    "Bayer 04 Leverkusen": "leverkusen",
    "Eintracht Frankfurt": "frankfurt",
    "VfL Wolfsburg": "wolfsburg",
    "TSG Hoffenheim": "hoffenheim",
    "TSG 1899 Hoffenheim": "hoffenheim",
    "VfB Stuttgart": "stuttgart",
    "Bor. Mönchengladbach": "gladbach",
    "Borussia Mönchengladbach": "gladbach",
    "Werder Bremen": "bremen",
    "SV Werder Bremen": "bremen",
    "SC Freiburg": "freiburg",
    "FC Augsburg": "augsburg",
    "1. FSV Mainz 05": "mainz",
    "Mainz 05": "mainz",
    "1. FC Union Berlin": "union",
    "Union Berlin": "union",
    "VfL Bochum": "bochum",
    "VfL Bochum 1848": "bochum",
    "1. FC Köln": "koeln",
    "1. FC Heidenheim 1846": "heidenheim",
    "1. FC Heidenheim": "heidenheim",
    "SV Darmstadt 98": "darmstadt",
    "FC Schalke 04": "schalke",
    "Hertha BSC": "hertha",
    "Arminia Bielefeld": "bielefeld",
    "SpVgg Greuther Fürth": "fuerth",
    "SC Paderborn 07": "paderborn",
    "Fortuna Düsseldorf": "duesseldorf",
    "Hamburger SV": "hamburg",
    "Hannover 96": "hannover",
    "1. FC Nürnberg": "nuernberg",
    "FC St. Pauli": "stpauli",
    "Holstein Kiel": "kiel",
    "SV Elversberg": "elversberg",
}


def slug_from_wf(name: str | None) -> str | None:
    if not name:
        return None
    n = name.strip()
    if n in WF_TO_SLUG:
        return WF_TO_SLUG[n]
    if n in OL_TO_SLUG:
        return OL_TO_SLUG[n]
    low = n.lower()
    for k, v in WF_TO_SLUG.items():
        if k.lower() == low or k.lower() in low or low in k.lower():
            return v
    return slug_from_ol(n)


def _get_html(session: requests.Session, url: str, retries: int = 3) -> str | None:
    for attempt in range(retries):
        try:
            r = session.get(url, headers=HEADERS, timeout=15)
            if r.status_code == 404:
                return None
            if r.status_code == 429:
                time.sleep(2.0 * (attempt + 1))
                continue
            r.raise_for_status()
            return r.text
        except Exception:
            if attempt == retries - 1:
                return None
            time.sleep(1.0 * (attempt + 1))
    return None


def _season_match_links(season_year: int, max_workers: int = 6) -> list[str]:
    """Collect all /spielbericht/... match report URLs across matchdays 1..34."""
    links: set[str] = set()

    def _fetch_md(md: int) -> list[str]:
        s = requests.Session()
        url = f"{WF_BASE}/spielplan/bundesliga-{season_year}-{season_year + 1}-spieltag/{md}/"
        html = _get_html(s, url)
        if not html:
            return []
        return re.findall(r"/spielbericht/[^\"'<>]+", html)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_md, md) for md in range(1, 35)]
        for fut in as_completed(futs):
            try:
                for lnk in fut.result():
                    links.add(lnk)
            except Exception:
                continue

    return sorted(links)


def _parse_match_coaches(html: str, path: str, season_year: int) -> dict[str, Any] | None:
    soup = BeautifulSoup(html, "lxml")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    # Pattern: "Bor. Mönchengladbach - Bayer Leverkusen, 23.08.2024: ..."
    m = re.match(r"^(.+?)\s+-\s+(.+?),\s+(\d{2}\.\d{2}\.\d{4})", title)
    if not m:
        return None
    home_raw, away_raw, date_str = m.group(1).strip(), m.group(2).strip(), m.group(3)
    home_slug = slug_from_wf(home_raw)
    away_slug = slug_from_wf(away_raw)
    if not home_slug or not away_slug:
        return None

    # Extract Trainer (head coach) for home (1st) and away (2nd)
    coaches: list[tuple[str | None, str | None]] = []
    for role_div in soup.select("div.role"):
        if role_div.get_text(strip=True) == "Trainer":
            parent = role_div.parent
            # The first person link right after the "Trainer" role label is the head coach
            a = parent.find("a", href=re.compile(r"/person/")) if parent else None
            if a is None and parent and parent.parent:
                a = parent.parent.find("a", href=re.compile(r"/person/"))
            if a is not None:
                cname = a.get_text(strip=True)
                href = a.get("href", "")
                cid_m = re.search(r"/person/(pe\d+)/", href)
                cid = cid_m.group(1) if cid_m else href.strip("/")
                coaches.append((cid, cname))
            else:
                coaches.append((None, None))

    home_coach_id, home_coach = coaches[0] if len(coaches) >= 1 else (None, None)
    away_coach_id, away_coach = coaches[1] if len(coaches) >= 2 else (None, None)

    match_id_m = re.search(r"/(ma\d+)/", path)
    wf_match_id = match_id_m.group(1) if match_id_m else path

    return {
        "wf_match_id": wf_match_id,
        "season_year": season_year,
        "match_date": pd.to_datetime(date_str, format="%d.%m.%Y").strftime("%Y-%m-%d"),
        "home_slug": home_slug,
        "away_slug": away_slug,
        "home_coach_id": home_coach_id,
        "home_coach": home_coach,
        "away_coach_id": away_coach_id,
        "away_coach": away_coach,
    }


def download_season_coaches(
    season_year: int,
    max_workers: int = 8,
    force: bool = False,
) -> list[dict[str, Any]]:
    """Scrape and cache head coaches for every match in a Bundesliga season."""
    out = WF_DIR / f"coaches_{season_year}.json"
    if out.exists() and not force:
        return json.loads(out.read_text(encoding="utf-8"))

    links = _season_match_links(season_year, max_workers=min(max_workers, 6))
    if not links:
        return []

    records: list[dict[str, Any]] = []

    def _fetch_report(path: str) -> dict[str, Any] | None:
        s = requests.Session()
        html = _get_html(s, f"{WF_BASE}{path}")
        if not html:
            return None
        return _parse_match_coaches(html, path, season_year)

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(_fetch_report, lnk) for lnk in links]
        for fut in as_completed(futs):
            try:
                rec = fut.result()
                if rec is not None:
                    records.append(rec)
            except Exception:
                continue

    records = sorted(records, key=lambda r: (r["match_date"], r["home_slug"]))
    out.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records


def load_coaches_seasons(
    years: list[int] | None = None,
    download: bool = True,
    max_workers: int = 8,
) -> pd.DataFrame:
    years = years or sorted({s["openliga"] for s in SEASONS.values()})
    all_rows: list[dict[str, Any]] = []
    for y in years:
        if download:
            rows = download_season_coaches(y, max_workers=max_workers)
        else:
            p = WF_DIR / f"coaches_{y}.json"
            rows = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    if len(df):
        df["match_date"] = pd.to_datetime(df["match_date"])
        df = df.drop_duplicates(subset=["match_date", "home_slug", "away_slug"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    import sys

    yrs = [int(x) for x in sys.argv[1:]] if len(sys.argv) > 1 else [2024]
    df = load_coaches_seasons(yrs)
    print(f"Weltfussball coaches {yrs}: {len(df)} matches")
    if len(df):
        print(df.head(5))
