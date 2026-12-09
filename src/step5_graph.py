"""LangGraph workflow for C4 Step 5 (Placements) with human-in-the-loop."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, TypedDict

import httpx
import trafilatura
from bs4 import BeautifulSoup
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt

from src.c4_client import C4Client
from src.schemas import Step5Placements


class Step5State(TypedDict, total=False):
    college_id: int
    placement_urls: list[str]
    current_c4_fields: dict[str, Any]
    scraped_text: str
    extracted: dict[str, Any]
    diff: dict[str, dict[str, Any]]
    placement_summary_points: list[str]
    approved_updates: dict[str, Any]
    verified: bool


def fetch_c4_placements_node(state: Step5State) -> Step5State:
    print(f"Step 1/5: Loading current Step 5 (Placements) from C4 (College #{state['college_id']})...")
    client = C4Client()
    try:
        fields = client.fetch_placements_form(state["college_id"])
        print(f"          Loaded {len(fields)} placement form fields.")
        return {"current_c4_fields": fields}
    finally:
        client.close()


def _render_with_playwright(url: str) -> str:
    """Fallback for JS-rendered pages (e.g. Streamlit) when static HTML has no text."""
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        page = browser.new_page()
        page.goto(url, wait_until="networkidle", timeout=30_000)
        page.wait_for_timeout(3000)
        text = page.inner_text("body")
        browser.close()
        return text


def scrape_placements_node(state: Step5State) -> Step5State:
    urls = state["placement_urls"]
    print(f"Step 2/5: Reading official placement page(s) ({urls[0] if urls else ''})...")
    chunks: list[str] = []
    with httpx.Client(follow_redirects=True, timeout=20.0) as http:
        for url in urls:
            try:
                resp = http.get(url)
                resp.raise_for_status()
                text = trafilatura.extract(resp.text) or ""
                if len(text) < 200:
                    print(f"          {url} looks JS-rendered; rendering with browser...")
                    text = _render_with_playwright(url)
                if text:
                    chunks.append(f"--- SOURCE: {url} ---\n{text[:8000]}")
            except Exception as exc:
                print(f"          Could not open {url}: {exc}")

    college_name = state.get("current_c4_fields", {}).get("college_name") or f"College {state['college_id']}"
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if api_key:
        try:
            from google import genai
            from google.genai import types

            print(f"          Searching Google (via Gemini Grounding) for '{college_name} placement stats 2026'...")
            g_client = genai.Client(api_key=api_key)
            g_resp = g_client.models.generate_content(
                model="gemini-3.5-flash-lite",
                contents=(
                    f"Find the latest 2025-2026 placement statistics for {college_name}: "
                    "highest package/CTC (in INR), average package/CTC (in INR), placement percentage, "
                    "total offers, total companies, and top recruiters."
                ),
                config=types.GenerateContentConfig(
                    tools=[types.Tool(google_search=types.GoogleSearch())]
                ),
            )
            if g_resp.text:
                chunks.append(f"--- SOURCE: Google Search Grounding (2026) ---\n{g_resp.text[:6000]}")
        except Exception as exc:
            print(f"          Google Search Grounding skipped: {exc}")

    scraped_text = "\n\n".join(chunks)
    out_dir = Path("data")
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"scraped_{state['college_id']}_step5.txt"
    out_path.write_text(scraped_text, encoding="utf-8")
    print(f"          Finished reading {len(chunks)} page(s) (saved to {out_path}).")
    return {"scraped_text": scraped_text}


def extract_placements_node(state: Step5State) -> Step5State:
    print("Step 3/5: Extracting placement stats using AI...")
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
    structured_llm = llm.with_structured_output(Step5Placements)
    prompt = (
        "Extract the university placement statistics from the official pages below. "
        "Only include facts explicitly present in the text. Leave fields null if not found.\n\n"
        f"{state['scraped_text']}"
    )
    result: Step5Placements = structured_llm.invoke(prompt)
    extracted_dict = result.model_dump()

    # Generate an updated Placement Description HTML using current HTML + new official data
    current_html = state.get("current_c4_fields", {}).get("placement_description", "")
    summary_points: list[str] = []
    if current_html and state.get("scraped_text"):
        draft_prompt = (
            "You are updating a Collegedunia C4 Placement Description HTML article.\n"
            "Rules:\n"
            "1. Update outdated overall/latest-year stats using the new official data below.\n"
            "2. NEVER overwrite historical year-wise rows (e.g. 2021, 2020, 2019) with current-year numbers.\n"
            "3. NEVER replace existing numbers with '-' if the new data doesn't mention that specific metric.\n"
            "4. Preserve all HTML tags, CSS classes, tables, and internal collegedunia.com links.\n"
            "Return ONLY raw HTML (no markdown code fences).\n\n"
            f"--- NEW OFFICIAL DATA ---\n{state['scraped_text'][:16000]}\n\n"
            f"--- CURRENT HTML ---\n{current_html[:12000]}"
        )
        raw_content = llm.invoke(draft_prompt).content
        if isinstance(raw_content, list):
            draft_html = "".join(
                part.get("text", "") for part in raw_content if isinstance(part, dict)
            )
        else:
            draft_html = str(raw_content)

        draft_html = draft_html.strip()
        if draft_html.startswith("```"):
            draft_html = draft_html.split("\n", 1)[-1]
        if draft_html.endswith("```"):
            draft_html = draft_html.rsplit("```", 1)[0]
        draft_html = draft_html.strip()

        draft_path = Path("data") / f"placement_draft_{state['college_id']}.html"
        draft_path.write_text(draft_html, encoding="utf-8")
        print(f"          Saved updated Placement Description draft to {draft_path}")
        extracted_dict["placement_description"] = draft_html

        points_prompt = (
            "In exactly 3 short bullet points, state what was outdated or wrong in the OLD placement "
            "description compared to the NEW official data.\n\n"
            f"--- NEW OFFICIAL DATA ---\n{state['scraped_text'][:5000]}\n\n"
            f"--- OLD HTML ---\n{BeautifulSoup(current_html[:6000], 'lxml').get_text(' ', strip=True)}"
        )
        pts_raw = llm.invoke(points_prompt).content
        pts_text = (
            "".join(p.get("text", "") for p in pts_raw if isinstance(p, dict))
            if isinstance(pts_raw, list)
            else str(pts_raw)
        )
        summary_points = [
            line.lstrip("-*• ").strip()
            for line in pts_text.strip().splitlines()
            if line.strip()
        ][:3]

    return {"extracted": extracted_dict, "placement_summary_points": summary_points}


def diff_placements_node(state: Step5State) -> Step5State:
    current = state["current_c4_fields"]
    extracted = state["extracted"]

    diff: dict[str, dict[str, Any]] = {}
    for key in (
        "highest_salary",
        "average_salary",
        "placement_percentage",
        "placement_description",
    ):
        new_val = extracted.get(key)
        if new_val is None or str(new_val).strip() == "":
            continue
        old_val = str(current.get(key, "")).strip()
        if str(new_val).strip() != old_val:
            diff[key] = {"old": old_val, "new": str(new_val).strip()}

    print(f"Step 4/5: Comparing with C4 — found {len(diff)} possible placement update(s).")
    return {"diff": diff}


def human_review_placements_node(state: Step5State) -> Step5State:
    diff = state.get("diff", {})
    if not diff:
        print("          No new placement updates needed — C4 is already up to date!")
        return {"approved_updates": {}}

    approved = interrupt(
        {
            "message": "Review proposed C4 Step 5 (Placements) updates",
            "college_id": state["college_id"],
            "diff": diff,
            "summary_points": state.get("placement_summary_points", []),
            "source_urls": state.get("placement_urls", []),
        }
    )
    return {"approved_updates": approved or {}}


def c4_update_placements_node(state: Step5State) -> Step5State:
    updates = state.get("approved_updates", {})
    if not updates:
        print("Step 5/5: No updates selected — nothing was changed on C4.")
        return {}

    print(f"Step 5/5: Saving {len(updates)} approved placement update(s) to C4...")
    client = C4Client()
    try:
        client.update_placements(
            college_id=state["college_id"],
            current_fields=state["current_c4_fields"],
            updates=updates,
        )
        return {}
    finally:
        client.close()


def verify_placements_node(state: Step5State) -> Step5State:
    updates = state.get("approved_updates", {})
    if not updates:
        return {"verified": True}

    client = C4Client()
    try:
        latest = client.fetch_placements_form(state["college_id"])
        verified = all(
            str(latest.get(k, "")).strip() == str(v).strip()
            for k, v in updates.items()
        )
        print(f"          Verified: {'all approved changes are live' if verified else 'some changes could not be verified'}.")
        return {"verified": verified}
    finally:
        client.close()


def build_step5_graph():
    builder = StateGraph(Step5State)
    builder.add_node("fetch_c4", fetch_c4_placements_node)
    builder.add_node("scrape_official", scrape_placements_node)
    builder.add_node("extract", extract_placements_node)
    builder.add_node("diff_validate", diff_placements_node)
    builder.add_node("human_review", human_review_placements_node)
    builder.add_node("c4_update", c4_update_placements_node)
    builder.add_node("verify", verify_placements_node)

    builder.add_edge(START, "fetch_c4")
    builder.add_edge("fetch_c4", "scrape_official")
    builder.add_edge("scrape_official", "extract")
    builder.add_edge("extract", "diff_validate")
    builder.add_edge("diff_validate", "human_review")
    builder.add_edge("human_review", "c4_update")
    builder.add_edge("c4_update", "verify")
    builder.add_edge("verify", END)

    return builder.compile(checkpointer=MemorySaver())
