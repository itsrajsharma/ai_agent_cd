"""LangGraph workflow for C4 Step 1 (College Information) with human-in-the-loop."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypedDict
from urllib.parse import urljoin, urlparse

import httpx
import trafilatura
from bs4 import BeautifulSoup
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.c4_client import C4Client
from src.schemas import Step1CollegeInfo


class CollegeUpdateState(TypedDict, total=False):
    college_id: int
    official_urls: list[str]
    current_c4_fields: dict[str, Any]
    scraped_text: str
    extracted: dict[str, Any]
    diff: dict[str, dict[str, Any]]
    approved_updates: dict[str, Any]
    location_enriched: bool
    verified: bool


def fetch_c4_node(state: CollegeUpdateState) -> CollegeUpdateState:
    print(f"Step 1/5: Loading current details from Collegedunia C4 (College #{state['college_id']})...")
    client = C4Client()
    try:
        fields = client.fetch_edit_form(state["college_id"])
        name = fields.get("college_name") or f"College #{state['college_id']}"
        print(f"          Loaded current profile for: {name}")
        return {"current_c4_fields": fields}
    finally:
        client.close()


DISCOVERY_KEYWORDS = ("about", "contact", "reach", "history", "overview", "campus")


def _discover_subpages(base_url: str, html: str, max_extra: int = 4) -> list[str]:
    """Find relevant same-domain internal links (about, contact, etc.) from homepage HTML."""
    base_domain = urlparse(base_url).netloc
    soup = BeautifulSoup(html, "lxml")
    found: list[str] = []
    seen = {base_url.rstrip("/")}

    for a in soup.find_all("a", href=True):
        href = urljoin(base_url, a["href"]).split("#")[0].rstrip("/")
        parsed = urlparse(href)
        if parsed.netloc != base_domain or href in seen:
            continue
        haystack = f"{href.lower()} {a.get_text(' ', strip=True).lower()}"
        if any(kw in haystack for kw in DISCOVERY_KEYWORDS):
            seen.add(href)
            found.append(href)
            if len(found) >= max_extra:
                break
    return found


def scrape_official_node(state: CollegeUpdateState) -> CollegeUpdateState:
    seed_urls = list(state["official_urls"])
    print(f"Step 2/5: Reading the university's official website ({seed_urls[0] if seed_urls else ''})...")
    chunks: list[str] = []
    visited: set[str] = set()

    with httpx.Client(follow_redirects=True, timeout=20.0) as http:
        queue = list(seed_urls)
        # Discover key internal pages from the first seed URL
        if seed_urls:
            try:
                first_resp = http.get(seed_urls[0])
                first_resp.raise_for_status()
                visited.add(seed_urls[0])
                text = trafilatura.extract(first_resp.text) or ""
                if text:
                    chunks.append(f"--- SOURCE: {seed_urls[0]} ---\n{text[:6000]}")
                extra = _discover_subpages(seed_urls[0], first_resp.text)
                if extra:
                    print(f"          Found {len(extra)} additional info pages (About, Contact, etc.)")
                queue = [u for u in seed_urls[1:] + extra if u not in visited]
            except Exception as exc:
                print(f"          Could not open {seed_urls[0]}: {exc}")
                queue = seed_urls[1:]

        for url in queue:
            if url in visited:
                continue
            visited.add(url)
            try:
                resp = http.get(url)
                resp.raise_for_status()
                text = trafilatura.extract(resp.text) or ""
                if text:
                    chunks.append(f"--- SOURCE: {url} ---\n{text[:6000]}")
            except Exception as exc:
                print(f"          Could not open {url}: {exc}")

    scraped_text = "\n\n".join(chunks)
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"scraped_{state['college_id']}.txt"
    out_path.write_text(scraped_text, encoding="utf-8")

    print(f"          Finished reading {len(chunks)} page(s) (saved to {out_path}).")
    return {"scraped_text": scraped_text}


def extract_node(state: CollegeUpdateState) -> CollegeUpdateState:
    print("Step 3/5: Extracting university details using AI...")
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    structured_llm = llm.with_structured_output(Step1CollegeInfo)

    prompt = (
        "Extract the university information from the official pages below. "
        "Only include facts explicitly present in the text. "
        "Leave fields as null/empty if not found.\n\n"
        f"{state['scraped_text']}"
    )
    result: Step1CollegeInfo = structured_llm.invoke(prompt)
    return {"extracted": result.model_dump()}


def diff_validate_node(state: CollegeUpdateState) -> CollegeUpdateState:
    current = state["current_c4_fields"]
    extracted = state["extracted"]

    field_map = {
        "college_name": "college_name",
        "short_form": "short_form",
        "former_college_name": "former_college_name",
        "university_type": "university_type",
        "year_founded": "year_founded",
        "website": "website",
        "gender_accepted": "gender_accepted",
        "address": "address",
        "pincode": "pincode",
        "latitude": "latitude",
        "longitude": "longitude",
        "location_ll": "location_ll",
        "college_map_location_name": "college_map_location_name",
        "state_name": "state_name",
        "city_name": "city_name",
        "college_strength": "college_strength",
        "boy_ratio": "boy_ratio",
        "girl_ratio": "girl_ratio",
        "total_faculty": "total_faculty",
        "faculty_with_phd": "faculty_with_phd",
        "faculty_student_ratio": "faculty_student_ratio",
        "designation": "designation",
        "fac_name": "fac_name",
    }

    diff: dict[str, dict[str, Any]] = {}
    for ext_key, c4_key in field_map.items():
        new_val = extracted.get(ext_key)
        if new_val is None or new_val == "":
            continue
        old_val = str(current.get(c4_key, "")).strip()
        if str(new_val).strip() != old_val:
            diff[c4_key] = {"old": old_val, "new": str(new_val).strip()}

    # Array fields: emails -> email[], landlines -> landlineNum[], mobiles -> mobileNum[]
    for ext_key, c4_key in (
        ("emails", "email[]"),
        ("landlines", "landlineNum[]"),
        ("mobiles", "mobileNum[]"),
    ):
        new_list = [str(x).strip() for x in (extracted.get(ext_key) or []) if str(x).strip()]
        if not new_list:
            continue
        old_list = [str(x).strip() for x in (current.get(c4_key) or []) if str(x).strip()]
        if set(new_list) != set(old_list):
            diff[c4_key] = {"old": old_list, "new": new_list}

    print(f"Step 4/5: Comparing with C4 — found {len(diff)} possible update(s).")
    return {"diff": diff}


def _needs_location_enrichment(state: CollegeUpdateState) -> str:
    """Conditional edge: run location enrichment if coordinates/pincode are missing."""
    if state.get("location_enriched"):
        return "human_review"
    ext = state.get("extracted", {})
    missing = any(not ext.get(k) for k in ("latitude", "longitude", "pincode"))
    return "enrich_location" if missing else "human_review"


def enrich_location_node(state: CollegeUpdateState) -> CollegeUpdateState:
    """Fetch verified coordinates/pincode via Google Maps Geocoding API (or Nominatim fallback)."""
    ext = dict(state.get("extracted", {}))
    current = state.get("current_c4_fields", {})
    query = ext.get("college_name") or current.get("college_name") or ""
    if not query:
        return {"location_enriched": True}

    maps_key = os.getenv("GOOGLE_MAPS_API_KEY", "").strip()
    print(f"Step 4b:  Looking up verified location for '{query}'...")

    with httpx.Client(timeout=15.0) as http:
        if maps_key:
            resp = http.get(
                "https://maps.googleapis.com/maps/api/geocode/json",
                params={"address": query, "key": maps_key},
            )
            data = resp.json()
            results = data.get("results") or []
            if results:
                loc = results[0]["geometry"]["location"]
                ext.setdefault("latitude", str(loc["lat"]))
                ext.setdefault("longitude", str(loc["lng"]))
                for comp in results[0].get("address_components", []):
                    if "postal_code" in comp.get("types", []) and not ext.get("pincode"):
                        ext["pincode"] = comp["long_name"]
                print("          Updated location from Google Maps.")
        else:
            resp = http.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": query, "format": "json", "limit": 1, "addressdetails": 1},
                headers={"User-Agent": "c4-automation/0.1"},
            )
            results = resp.json()
            if results:
                ext["latitude"] = ext.get("latitude") or str(results[0]["lat"])
                ext["longitude"] = ext.get("longitude") or str(results[0]["lon"])
                postcode = (results[0].get("address") or {}).get("postcode")
                if postcode and not ext.get("pincode"):
                    ext["pincode"] = postcode
                print("          Updated location from OpenStreetMap (set GOOGLE_MAPS_API_KEY for Google Maps).")

    return {"extracted": ext, "location_enriched": True}


def human_review_node(state: CollegeUpdateState) -> CollegeUpdateState:
    diff = state.get("diff", {})
    if not diff:
        print("          No new updates needed — C4 is already up to date!")
        return {"approved_updates": {}}

    # Pauses execution until resumed with Command(resume={...approved fields...})
    approved = interrupt(
        {
            "message": "Review proposed C4 Step 1 updates",
            "college_id": state["college_id"],
            "diff": diff,
            "source_urls": state.get("official_urls", []),
        }
    )
    return {"approved_updates": approved or {}}


def c4_update_node(state: CollegeUpdateState) -> CollegeUpdateState:
    updates = state.get("approved_updates", {})
    if not updates:
        print("Step 5/5: No updates selected — nothing was changed on C4.")
        return {}

    print(f"Step 5/5: Saving {len(updates)} approved update(s) to C4...")
    client = C4Client()
    try:
        client.update_college(
            college_id=state["college_id"],
            current_fields=state["current_c4_fields"],
            updates=updates,
        )
        return {}
    finally:
        client.close()


def verify_node(state: CollegeUpdateState) -> CollegeUpdateState:
    updates = state.get("approved_updates", {})
    if not updates:
        return {"verified": True}

    client = C4Client()
    try:
        latest = client.fetch_edit_form(state["college_id"])
        verified = all(
            str(latest.get(k, "")).strip() == str(v).strip()
            for k, v in updates.items()
        )
        if verified:
            print("          Verified: all approved changes are now live on C4.")
        else:
            print("          Warning: some changes could not be verified on C4.")
        return {"verified": verified}
    finally:
        client.close()


def build_step1_graph():
    builder = StateGraph(CollegeUpdateState)
    builder.add_node("fetch_c4", fetch_c4_node)
    builder.add_node("scrape_official", scrape_official_node)
    builder.add_node("extract", extract_node)
    builder.add_node("diff_validate", diff_validate_node)
    builder.add_node("enrich_location", enrich_location_node)
    builder.add_node("human_review", human_review_node)
    builder.add_node("c4_update", c4_update_node)
    builder.add_node("verify", verify_node)

    builder.add_edge(START, "fetch_c4")
    builder.add_edge("fetch_c4", "scrape_official")
    builder.add_edge("scrape_official", "extract")
    builder.add_edge("extract", "diff_validate")
    builder.add_conditional_edges(
        "diff_validate",
        _needs_location_enrichment,
        {"enrich_location": "enrich_location", "human_review": "human_review"},
    )
    builder.add_edge("enrich_location", "diff_validate")
    builder.add_edge("human_review", "c4_update")
    builder.add_edge("c4_update", "verify")
    builder.add_edge("verify", END)

    return builder.compile(checkpointer=MemorySaver())
