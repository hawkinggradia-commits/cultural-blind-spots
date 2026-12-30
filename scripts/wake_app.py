"""
scripts/wake_app.py
Headless Playwright Chromium "Awake Forever" script for Streamlit Community Cloud.
Opens the target app, checks both main document and child iframes for Streamlit's
hibernation wake button, clicks it if sleeping, waits up to 90s for
`[data-testid="stAppViewContainer"]`, and performs 8 seconds of gentle scrolling
and pointer movement so Streamlit logs active traffic and resets its sleep timer.

Playwright is intentionally NOT listed in requirements.txt so Streamlit Cloud
builds stay lightweight and fast. It runs only inside GitHub Actions.
"""

from __future__ import annotations

import os
import sys
import time

from playwright.sync_api import sync_playwright

DEFAULT_APP_URL = "https://cultural-blind09-spots.streamlit.app"
WAKE_SELECTORS = (
    'button:has-text("Yes, get this app back up")',
    'button:has-text("get this app back up")',
    '[data-testid*="wakeup-button"]',
)


def resolve_target_url() -> str:
    env_url = os.getenv("STREAMLIT_APP_URL", "").strip()
    if env_url and env_url != "PASTE_YOUR_STREAMLIT_URL_HERE":
        return env_url
    return DEFAULT_APP_URL


def find_wake_button(page):
    """Search main page and all iframes for Streamlit's sleep wake-up button."""
    for scope in [page, *page.frames]:
        for selector in WAKE_SELECTORS:
            try:
                loc = scope.locator(selector).first
                if loc.count() > 0 and loc.is_visible():
                    return loc
            except Exception:
                continue
    return None


def find_app_container(page):
    """Return the visible stAppViewContainer locator if present in page or iframe."""
    for scope in [page, *page.frames]:
        try:
            loc = scope.locator('[data-testid="stAppViewContainer"]').first
            if loc.count() > 0 and loc.is_visible():
                return loc, scope
        except Exception:
            continue
    return None, None


def simulate_active_reading(page, duration_seconds: float = 8.0) -> None:
    """Perform gentle scroll and mouse movement over 8s to register active traffic."""
    start = time.monotonic()
    step = 0
    while (time.monotonic() - start) < duration_seconds:
        try:
            delta_y = 260 if step % 2 == 0 else -180
            page.mouse.move(480 + (step % 4) * 65, 340 + (step % 3) * 45)
            page.mouse.wheel(0, delta_y)
            page.evaluate(
                "window.scrollBy({top: arguments[0], behavior: 'smooth'});",
                120 if step % 2 == 0 else -90,
            )
            for frame in page.frames:
                if frame == page.main_frame:
                    continue
                try:
                    frame.evaluate(
                        "window.scrollBy({top: arguments[0], behavior: 'smooth'});",
                        160 if step % 2 == 0 else -120,
                    )
                except Exception:
                    continue
        except Exception:
            pass
        step += 1
        page.wait_for_timeout(1600)


def main() -> int:
    url = resolve_target_url()
    print(f"[awake-forever] Opening: {url}")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        context = browser.new_context(viewport={"width": 1366, "height": 860})
        page = context.new_page()

        try:
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
        except Exception as exc:
            print(f"[awake-forever] Initial navigation warning: {exc}")

        wake_clicked = False
        app_loaded = False

        # Phase 1: check up to 20s for sleep button or already-loaded app container
        check_deadline = time.monotonic() + 20.0
        while time.monotonic() < check_deadline:
            btn = find_wake_button(page)
            if btn is not None:
                print("[awake-forever] Sleep button detected — clicking wake button...")
                btn.click(timeout=15000)
                wake_clicked = True
                break
            container, _ = find_app_container(page)
            if container is not None:
                app_loaded = True
                break
            page.wait_for_timeout(1000)

        # Phase 2: if woken (or slow cold boot), wait up to 90s for stAppViewContainer
        if not app_loaded:
            boot_deadline = time.monotonic() + (90.0 if wake_clicked else 45.0)
            while time.monotonic() < boot_deadline:
                if not wake_clicked:
                    btn = find_wake_button(page)
                    if btn is not None:
                        print("[awake-forever] Late sleep button detected — clicking...")
                        btn.click(timeout=15000)
                        wake_clicked = True
                        boot_deadline = time.monotonic() + 90.0
                        continue
                container, _ = find_app_container(page)
                if container is not None:
                    app_loaded = True
                    break
                page.wait_for_timeout(1500)

        # Phase 3: check if Streamlit auth wall appeared (informational warning)
        current_url = page.url or ""
        if "/-/auth/app" in current_url:
            print(f"[awake-forever] Notice: app redirected to auth screen ({current_url}). Make app public in Streamlit Cloud Settings -> Sharing.")

        # Phase 4: always interact gently for 8 seconds to reset the sleep timer
        print("[awake-forever] Performing 8s active session scroll/interaction...")
        simulate_active_reading(page, duration_seconds=8.0)

        if wake_clicked and app_loaded:
            print("[awake-forever] Woken Up Successfully (8s active traffic logged)")
        elif app_loaded:
            print("[awake-forever] Already Awake (8s active traffic logged)")
        elif wake_clicked:
            print("[awake-forever] Wake button clicked; session kept active for 8s")
        else:
            print("[awake-forever] Check complete (no sleep button visible; 8s session ping sent)")

        browser.close()
        return 0


if __name__ == "__main__":
    sys.exit(main())
