from datetime import datetime
import pandas as pd

import csv
import re
import time
from typing import List, Tuple

import requests
from bs4 import BeautifulSoup

BASE_URL = "https://www.spacelaunchschedule.com"

def extract_location_country(card):
    """
    card  ← one <div class="launch‑list‑thumbnail"> … </div>

    Returns (location, country).  If the country isn’t present,
    country == "" and the whole string is returned as location.
    """
    # ①  find the map‑marker icon inside this card
    svg = card.select_one("svg[data-icon='map-marker-alt']")
    if not svg:
        return "", ""

    # ②  the launch‑site text is in the *next* <div> sibling
    text_div = svg.find_parent("div").find_next_sibling("div")
    if not text_div:
        return "", ""

    full = text_div.get_text(" ", strip=True)          # → "Taiyuan Satellite Launch Center, People's Republic of China"
    parts = [p.strip() for p in full.split(",")]

    if len(parts) > 1:                                 # keep everything before the *last* comma as the site
        country  = parts[-1]
        location = ", ".join(parts[:-1]).strip()
    else:                                              # no country found
        location = full
        country  = ""

    return location, country

# ────────────────────────────── scraper ──────────────────────────────
def scrape() -> pd.DataFrame:
    results = []
    page = 1
    count_on_page = 0

    while True:
        url = BASE_URL if page == 1 else f"{BASE_URL}/page/{page}/"
        r = requests.get(url, timeout=10)
        if r.status_code != 200:
            print(f"Page {page}: HTTP {r.status_code} — stopping.")
            break

        html = r.text

        soup = BeautifulSoup(html, "html.parser")

        divs = soup.select(
            "div.launch-list-thumbnail"
        )

        for div in divs:
            h2 = div.select_one("h2.entry-title")
            if not h2:
                continue  # safety guard

            # rocket is always inside the <span>
            rocket = h2.find("span").get_text(strip=True)
            # the mission name is the text node **before** the <span>
            mission = h2.find(text=True, recursive=False).strip()
            # status
            status_div = div.select_one("div.text-uppercase")
            status = status_div.get_text(strip=True) if status_div else ""
            # launch window
            time_tag = div.select_one("time.launchDateTime")
            if time_tag:
                start_iso = time_tag["launch-time-utc"]  # e.g. 2025‑04‑18T22:55:00Z
                end_iso = time_tag["launch-window-end-utc"]

                # change trailing ‘Z’ ➜ ‘+00:00’ so datetime can parse it
                launch_time_utc = datetime.fromisoformat(start_iso.replace("Z", "+00:00"))
                window_end_utc = datetime.fromisoformat(end_iso.replace("Z", "+00:00"))
            else:
                launch_time_utc = window_end_utc = None

            if launch_time_utc is None:
                print(f"Page {page}: collected {count_on_page} launches")
                return pd.DataFrame(results)

            location, country = extract_location_country(div)

            if country == "People's Republic of China":
                country = "China"
            if country == "Russian Federation":
                country = "Russia"
            if country == "Republic of Kazakhstan":
                country = "Russia"

            if location == "Vandenberg SFB, CA":
                location = "Vandenberg Space Force Base"
            if location == "Cape Canaveral SFS, FL":
                location = "Vandenberg Space Force Base"

            results.append({
                "Mission": mission,
                "Rocket": rocket,
                "Status": status,
                "Launch Time UTC": launch_time_utc,
                "Window End UTC": window_end_utc,
                "Location": location,
                "Country": country,
            })
            count_on_page += 1

            print(f"Mission: {mission}\nRocket : {rocket}")
            print(
                "Status :", status,
                "\nStart  :", launch_time_utc,
                "\nEnd    :", window_end_utc,
                "\nLocation:    ", location,
                "\nCountry: ", country, "\n",
            )


        print(f"Page {page}: collected {len(count_on_page)} launches")
        count_on_page = 0
        page += 1
        time.sleep(1)

    return pd.DataFrame(results)


# ─────────────────────────────── main ────────────────────────────────
if __name__ == "__main__":
    launches = scrape()

    if launches.empty:
        print("No launches gathered!")
    else:
        out_file = "upcoming_launches.csv"
        launches.to_csv(out_file, index=False, encoding="utf-8")
        print(f"Done — saved {len(launches)} rows to {out_file}")