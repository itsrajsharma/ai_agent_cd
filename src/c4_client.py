"""HTTP client for reading and updating Collegedunia C4 college forms."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import httpx
from bs4 import BeautifulSoup

from src.auth import DEFAULT_AUTH_PATH, load_c4_cookies

C4_BASE_URL = os.getenv("C4_BASE_URL", "https://c4.collegedunia.com")


class SessionExpiredError(RuntimeError):
    """Raised when the saved C4 session cookie is no longer valid."""


class C4Client:
    """Thin wrapper around C4's Laravel edit form endpoints."""

    def __init__(
        self,
        auth_path: Path = DEFAULT_AUTH_PATH,
        base_url: str = C4_BASE_URL,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.cookies = load_c4_cookies(auth_path)
        self.client = httpx.Client(
            base_url=self.base_url,
            cookies=self.cookies,
            follow_redirects=False,
            timeout=30.0,
        )

    def close(self) -> None:
        self.client.close()

    def _check_auth(self, resp: httpx.Response) -> None:
        location = resp.headers.get("location", "")
        if resp.status_code == 401 or (
            resp.status_code in (301, 302) and "login" in location.lower()
        ):
            raise SessionExpiredError(
                "C4 session expired. Run `python -m src.auth` to refresh auth.json."
            )

    def fetch_edit_form(self, college_id: int) -> dict[str, Any]:
        """Fetch /college/{id}/edit and parse current form fields + CSRF token."""
        resp = self.client.get(f"/college/{college_id}/edit")
        self._check_auth(resp)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "lxml")
        form = soup.find("form", action=lambda a: a and f"/college/{college_id}" in a)
        if not form:
            raise RuntimeError(f"Could not find edit form on /college/{college_id}/edit")

        fields: dict[str, Any] = {}

        for inp in form.find_all("input"):
            name = inp.get("name")
            if not name:
                continue
            inp_type = (inp.get("type") or "text").lower()
            if inp_type == "file":
                continue
            if inp_type in ("checkbox", "radio"):
                if inp.has_attr("checked"):
                    fields[name] = inp.get("value", "on")
                continue

            val = inp.get("value", "")
            if name.endswith("[]"):
                fields.setdefault(name, []).append(val)
            else:
                fields[name] = val

        for sel in form.find_all("select"):
            name = sel.get("name")
            if not name:
                continue
            selected_opts = sel.find_all("option", selected=True)
            fields[name] = selected_opts[-1].get("value", "") if selected_opts else ""

        for ta in form.find_all("textarea"):
            name = ta.get("name")
            if name:
                fields[name] = ta.text or ""

        return fields

    def update_college(
        self,
        college_id: int,
        current_fields: dict[str, Any],
        updates: dict[str, Any],
    ) -> bool:
        """Submit merged form fields via POST /college/{id} with _method=put."""
        payload = {**current_fields, **updates, "_method": "put"}

        # Build dict[str, str | list[str]] for httpx form encoding
        form_data: dict[str, str | list[str]] = {}
        for key, val in payload.items():
            if isinstance(val, list):
                form_data[key] = [str(item) for item in val]
            elif val is not None:
                form_data[key] = str(val)

        resp = self.client.post(f"/college/{college_id}", data=form_data)
        self._check_auth(resp)

        if resp.status_code not in (200, 302):
            raise RuntimeError(
                f"C4 update failed with status {resp.status_code}: {resp.text[:300]}"
            )

        return True

    def fetch_placements_form(self, college_id: int) -> dict[str, Any]:
        """Fetch /college/{id}/?tab=facilities-placements and parse the main placements form."""
        resp = self.client.get(f"/college/{college_id}/?tab=facilities-placements")
        self._check_auth(resp)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "lxml")
        form = None
        for f in soup.find_all("form"):
            if f.find(attrs={"name": "highest_placement"}):
                form = f
                break
        if not form:
            raise RuntimeError(
                f"Could not find placements form on /college/{college_id}/?tab=facilities-placements"
            )

        fields: dict[str, Any] = {}
        for inp in form.find_all("input"):
            name = inp.get("name")
            if not name:
                continue
            inp_type = (inp.get("type") or "text").lower()
            if inp_type == "file":
                continue
            if inp_type in ("checkbox", "radio"):
                if inp.has_attr("checked"):
                    fields[name] = inp.get("value", "on")
                continue
            val = inp.get("value", "")
            if name.endswith("[]"):
                fields.setdefault(name, []).append(val)
            else:
                fields[name] = val

        for sel in form.find_all("select"):
            name = sel.get("name")
            if not name:
                continue
            selected_opts = sel.find_all("option", selected=True)
            fields[name] = selected_opts[-1].get("value", "") if selected_opts else ""

        for ta in form.find_all("textarea"):
            name = ta.get("name")
            if name:
                fields[name] = ta.text or ""

        return fields

    def update_placements(
        self,
        college_id: int,
        current_fields: dict[str, Any],
        updates: dict[str, Any],
    ) -> bool:
        """Submit merged Step 5 placements fields to /college/{id}?tab=facilities-placements."""
        payload = {**current_fields, **updates, "_method": "put"}
        form_data: dict[str, str | list[str]] = {}
        for key, val in payload.items():
            if isinstance(val, list):
                form_data[key] = [str(item) for item in val]
            elif val is not None:
                form_data[key] = str(val)

        resp = self.client.post(
            f"/college/{college_id}?tab=facilities-placements", data=form_data
        )
        self._check_auth(resp)
        if resp.status_code not in (200, 302):
            raise RuntimeError(
                f"C4 placements update failed with status {resp.status_code}: {resp.text[:300]}"
            )
        return True
