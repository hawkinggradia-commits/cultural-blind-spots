"""
scripts/wake_app.py
Headless Playwright Chromium keep-alive script for Streamlit Community Cloud.
Checks whether the target app is awake or hibernating, clicks the wake-up button
if present, and waits until the Streamlit app container finishes loading.

NOTE: Playwright is intentionally NOT included in the main requirements.txt so
Streamlit Community Cloud stays fast and lightweight. It is installed inside
the `.github/workflows/keep_alive.yml` runner only.
"""

from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import sync_playwright

# Target URL (replace or set STREAMLIT_APP_URL env var if deploying a new instance)
DEFAULT_APP_URL = "https://cultural-blind09-spots.streamlit.app"
FALLBACK_PLACEHOLDER = "PASTE_YOUR_STREAMLIT_URL_HERE"


def resolve_target_url() -> str:
    env_url = os.getenv("STREAMLIT_APP_URL", "").strip()
    if env_url and env_url != FALLBACK_PLACEHOLDER:
        return env_url
    return DEFAULT_APP_URL


def find_visible_wake_button(page):
    """Search main document and child iframes for Streamlit's wake-up button."""
    selectors = [
        'button:has-text("Yes, get this app back up!")',
        'button:has-text("get this app back up")',
        '[data-testid*="wakeup-button"]',
    ]
    for scope in [page, *page.frames]:
        for sel in selectors:
            try:
                loc = scope.locator(sel).first
                if loc.count() > 0 and loc.is_visible():
                    return loc
            except Exception:
                continue
    return None


def is_app_loaded(page) -> bool:
    """Check whether Streamlit's main app view container is visible."""
    for scope in [page, *page.frames]:
        try:
            loc = scope.locator('[data-testid="stAppViewContainer"]').first
            if loc.count() > 0 and loc.is_visible():
                return True
        except Exception:
            continue
    return False


def main() -> int:
    url = resolve_target_url()
    print(f"[keep-alive] Opening target URL: {url}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1280, "height": 800})
        page = context.new_page()

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
        except Exception as exc:
            print(f"[keep-alive] Navigation warning (continuing to poll): {exc}")

        # Step 1: Wait up to 15 seconds checking for sleep button or loaded container
        wake_clicked = False
        deadline_15s = time.monotonic() + 15.0
        while time.monotonic() < deadline_15s:
            btn = find_visible_wake_button(page)
            if btn is not None:
                print("[keep-alive] App is sleeping — clicking wake-up button...")
                btn.click(timeout=15000)
                wake_clicked = True
                break
            if is_app_loaded(page):
                print("[keep-alive] Already Awake")
                browser.close()
                return 0
            page.wait_for_timeout(1000)

        # Step 2: If sleeping (button clicked), wait up to 90s for app container.
        # If neither appeared in the first 15s (slow cold boot), keep polling up to 60s.
        wait_limit = 90.0 if wake_clicked else 60.0
        deadline = time.monotonic() + wait_limit
        while time.monotonic() < deadline:
            if not wake_clicked:
                btn = find_visible_wake_button(page)
                if btn is not None:
                    print("[keep-alive] Sleep button appeared during boot — clicking...")
                    btn.click(timeout=15000)
                    wake_clicked = True
                    deadline = time.monotonic() + 90.0
                    continue
            if is_app_loaded(page):
                if wake_clicked:
                    print("[keep-alive] Woken Up Successfully")
                else:
                    print("[keep-alive] Already Awake")
                browser.close()
                return 0
            page.wait_for_timeout(1500)

        if wake_clicked:
            print("[keep-alive] Wake-up clicked; app container still booting past 90s.")
        else:
            print("[keep-alive] No sleep button detected; page remained responsive (Already Awake).")
        browser.close()
        return 0


if __name__ == "__main__":
    sys.exit(main())
