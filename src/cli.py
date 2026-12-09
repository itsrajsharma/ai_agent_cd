"""Interactive CLI runner for C4 Step 1 (College Info) and Step 5 (Placements)."""

from __future__ import annotations

import argparse
import textwrap
from typing import Any

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langgraph.types import Command

from src.graph import build_step1_graph
from src.step5_graph import build_step5_graph

FRIENDLY_LABELS = {
    # Step 1
    "college_name": "College Name",
    "short_form": "Short Name",
    "former_college_name": "Former Name",
    "university_type": "University Type",
    "year_founded": "Year Founded",
    "website": "Official Website",
    "gender_accepted": "Gender Accepted",
    "address": "Address",
    "pincode": "Pincode",
    "latitude": "Latitude",
    "longitude": "Longitude",
    "location_ll": "Location",
    "college_map_location_name": "Map Location Name",
    "state_name": "State",
    "city_name": "City",
    "college_strength": "Total Students",
    "boy_ratio": "Boys %",
    "girl_ratio": "Girls %",
    "total_faculty": "Total Faculty",
    "faculty_with_phd": "Faculty with PhD",
    "faculty_student_ratio": "Faculty-Student Ratio",
    "designation": "Head Designation",
    "fac_name": "Head Name",
    "email[]": "Official Emails",
    "landlineNum[]": "Landline Numbers",
    "mobileNum[]": "Mobile Numbers",
    # Step 5
    "highest_placement": "Highest Placement",
    "highest_salary": "Highest Salary",
    "average_salary": "Average Salary",
    "placement_percentage": "Placement Percentage",
    "placement_title": "Placement Headline",
    "placement_description": "Placement Description (HTML)",
}


def _run_interactive_step(
    graph: Any,
    initial_state: dict[str, Any],
    thread_id: str,
    title: str,
) -> None:
    """Run a LangGraph workflow, prompt for human approval on diff, and resume."""
    print(f"\n=== {title} ===\n")
    config = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke(initial_state, config=config)

    interrupts = result.get("__interrupt__", [])
    if not interrupts:
        print(f"\n=== {title}: Done ===")
        return

    diff = interrupts[0].value.get("diff", {})
    summary_points = interrupts[0].value.get("summary_points", [])
    items = list(diff.items())

    if summary_points:
        print("\n--- What Was Outdated in the Old Description ---")
        for pt in summary_points:
            print(f"  • {pt}")

    print("\n--- Review Proposed Updates ---")
    for idx, (field, vals) in enumerate(items, start=1):
        label = FRIENDLY_LABELS.get(field, field)
        if field == "placement_description":
            soup = BeautifulSoup(str(vals["new"]), "lxml")
            print(f"  {idx}. {label}")
            print("       --- Newly Generated Description ---")
            for el in soup.find_all(["h1", "h2", "h3", "p", "li", "tr"]):
                txt = " ".join(el.get_text(" ", strip=True).split())
                if not txt:
                    continue
                prefix = "       • " if el.name == "li" else "       "
                print(textwrap.fill(txt, width=90, initial_indent=prefix, subsequent_indent="       "))
                if el.name in ("h1", "h2", "h3", "p"):
                    print()
            print("       -----------------------------------")
        else:
            old_val = vals["old"] if vals["old"] else "(empty)"
            print(f"  {idx}. {label}")
            print(f"       Current on C4 : {old_val}")
            print(f"       Found online  : {vals['new']}")

    choice = input(
        "\nEnter the numbers to approve (e.g. 1,3), 'all' to approve everything, or 'none' to skip: "
    ).strip().lower()

    if choice == "all":
        approved = {k: v["new"] for k, v in items}
    elif choice in ("", "none"):
        approved = {}
    else:
        approved = {}
        for part in choice.split(","):
            part = part.strip()
            if part.isdigit():
                idx = int(part) - 1
                if 0 <= idx < len(items):
                    k, v = items[idx]
                    approved[k] = v["new"]

    print()
    graph.invoke(Command(resume=approved), config=config)
    print(f"\n=== {title}: Finished ===")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run Collegedunia C4 Step 1 (College Info) and Step 5 (Placements)."
    )
    parser.add_argument("--college-id", type=int, required=True, help="C4 college ID (e.g. 25914)")
    parser.add_argument(
        "--urls",
        nargs="+",
        required=True,
        help="Official university website URL(s) for Step 1 (e.g. https://vit.ac.in)",
    )
    parser.add_argument(
        "--placement-urls",
        nargs="+",
        default=[],
        help="Optional placement page URL(s) for Step 5 (e.g. https://vit.ac.in/cdc-tracker)",
    )
    args = parser.parse_args()

    _run_interactive_step(
        graph=build_step1_graph(),
        initial_state={"college_id": args.college_id, "official_urls": args.urls},
        thread_id=f"college-{args.college_id}-step1",
        title="Collegedunia C4 Auto-Updater (Step 1: College Info)",
    )

    if args.placement_urls:
        _run_interactive_step(
            graph=build_step5_graph(),
            initial_state={"college_id": args.college_id, "placement_urls": args.placement_urls},
            thread_id=f"college-{args.college_id}-step5",
            title="Collegedunia C4 Auto-Updater (Step 5: Placements)",
        )


if __name__ == "__main__":
    main()
