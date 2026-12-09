"""One-time manual login helper using Playwright storage_state."""

from __future__ import annotations

import json
import os
from pathlib import Path
from playwright.sync_api import sync_playwright

DEFAULT_AUTH_PATH = Path("auth.json")
C4_BASE_URL = os.getenv("C4_BASE_URL", "https://c4.collegedunia.com")


def capture_auth_state(
    auth_path: Path = DEFAULT_AUTH_PATH,
    target_url: str = f"{C4_BASE_URL}/college/25914/edit",
    timeout_ms: int = 180_000,
) -> Path:
    """Open a real browser for manual Google OAuth login and save storage_state."""
    with sync_playwright() as p:
        browser = p.chromium.launch(headless=False)
        context = browser.new_context()
        page = context.new_page()
        page.goto(target_url)

        print("Please sign in to C4 in the opened browser window...")
        # Wait until the actual college edit form is present (after login redirect)
        page.wait_for_selector("form[action*='/college/']", timeout=timeout_ms)

        context.storage_state(path=str(auth_path))
        print(f"Saved session state to {auth_path}")
        browser.close()

    return auth_path


def load_c4_cookies(auth_path: Path = DEFAULT_AUTH_PATH) -> dict[str, str]:
    """Extract cookies for c4.collegedunia.com from Playwright's auth.json."""
    if not auth_path.exists():
        raise FileNotFoundError(
            f"{auth_path} not found. Run `python -m src.auth` first to log in."
        )

    data = json.loads(auth_path.read_text(encoding="utf-8"))
    cookies: dict[str, str] = {}
    for cookie in data.get("cookies", []):
        domain = cookie.get("domain", "")
        if "collegedunia.com" in domain:
            cookies[cookie["name"]] = cookie["value"]
    return cookies


if __name__ == "__main__":
    capture_auth_state()
