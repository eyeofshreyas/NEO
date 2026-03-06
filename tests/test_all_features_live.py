# -*- coding: utf-8 -*-
"""
ARIA Comprehensive Live Feature Test
Tests all actual endpoints registered in the backend.
Routes discovered from /openapi.json on the live server.
"""
import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

import requests
import json
import time
from typing import Dict, List, Optional, Any

BASE_URL = "http://localhost:8000"


class ARIAFeatureTester:
    def __init__(self):
        self.results = {"passed": [], "failed": [], "skipped": [], "warnings": []}
        self.features = {}

    # ─────────── helpers ───────────

    def log(self, msg: str, level: str = "INFO"):
        colors = {
            "INFO":  "",
            "PASS":  "[PASS] ",
            "FAIL":  "[FAIL] ",
            "WARN":  "[WARN] ",
            "HEAD":  "",
            "ENDC":  "",
        }
        c = colors.get(level, colors["INFO"])
        e = colors["ENDC"]
        print(f"{c}{msg}{e}")

    def section(self, title: str):
        print(f"\n{'='*55}")
        print(f"  {title}")
        print(f"{'='*55}")

    def test(
        self,
        name: str,
        method: str,
        path: str,
        data: Optional[Dict] = None,
        expected_status: int = 200,
        required_fields: Optional[List[str]] = None,
        json_data: Optional[Any] = None,
        skip_reason: Optional[str] = None,
    ) -> Optional[Dict]:
        if skip_reason:
            self.log(f"  SKIP {name} ({skip_reason})", "WARN")
            self.results["skipped"].append(name)
            return None

        url = f"{BASE_URL}{path}"
        try:
            kwargs = {"timeout": 45}
            if method == "POST":
                kwargs["json"] = json_data if json_data is not None else (data or {})
            elif method == "PUT":
                kwargs["json"] = data or {}

            resp = getattr(requests, method.lower())(url, **kwargs)

            if resp.status_code != expected_status:
                self.log(
                    f"  FAIL {name} - Expected {expected_status}, got {resp.status_code}\n"
                    f"       Body: {resp.text[:300]}",
                    "FAIL",
                )
                self.results["failed"].append(name)
                return None

            try:
                body = resp.json()
            except Exception:
                if expected_status == 200:
                    self.log(f"  ✗ {name} — Non-JSON response", "FAIL")
                    self.results["failed"].append(name)
                    return None
                body = {}

            if required_fields:
                for f in required_fields:
                    if f not in body:
                        self.log(f"  FAIL {name} - Missing field '{f}' in response {list(body.keys())}", "FAIL")
                        self.results["failed"].append(name)
                        return None

            self.log(f"  PASS {name}", "PASS")
            self.results["passed"].append(name)
            return body

        except requests.ConnectionError:
            self.log(f"  FAIL {name} - Cannot connect to backend", "FAIL")
            self.results["failed"].append(name)
            return None
        except Exception as ex:
            self.log(f"  FAIL {name} - {ex}", "FAIL")
            self.results["failed"].append(name)
            return None

    # ─────────── test groups ───────────

    def test_core(self):
        self.section("1. Core / Health")

        r = self.test("Root endpoint", "GET", "/")
        r2 = self.test("Health check", "GET", "/health")
        if r2:
            self.log(f"    Health: {r2}", "INFO")

    def test_chat(self):
        self.section("2. Chat / Message Processing")

        # Test 1: basic greeting
        r = self.test(
            "Send greeting message",
            "POST",
            "/message",
            json_data={"message": "Hello Aria!", "model": "gpt-4o-mini"},
            required_fields=["status", "response"],
        )
        if r:
            self.log(f"    Response preview: {str(r.get('response', ''))[:120]}…", "INFO")

        # Test 2: time query
        r2 = self.test(
            "Ask for current time",
            "POST",
            "/message",
            json_data={"message": "What time is it?", "model": "gpt-4o-mini"},
            required_fields=["status", "response"],
        )
        if r2:
            self.log(f"    Response preview: {str(r2.get('response', ''))[:120]}…", "INFO")

        # Test 3: weather query
        r3 = self.test(
            "Ask about weather",
            "POST",
            "/message",
            json_data={"message": "What's the weather like today?", "model": "gpt-4o-mini"},
            required_fields=["status", "response"],
        )
        if r3:
            self.log(f"    Response preview: {str(r3.get('response', ''))[:120]}…", "INFO")

        # Test 4: system control intent
        r4 = self.test(
            "Volume control command",
            "POST",
            "/message",
            json_data={"message": "Set volume to 50", "model": "gpt-4o-mini"},
            required_fields=["status", "response"],
        )
        if r4:
            self.log(f"    Response preview: {str(r4.get('response', ''))[:120]}…", "INFO")

    def test_models(self):
        self.section("3. Model Management")

        r = self.test(
            "List available models",
            "GET",
            "/models/available",
            required_fields=["status", "models"],
        )
        if r and r.get("models"):
            models = r["models"]
            self.log(f"    Available models ({len(models)}): {[m.get('id','?') for m in models]}", "INFO")

    def test_tts(self):
        self.section("4. TTS (Text-to-Speech)")

        # GET tts settings
        r = self.test("Get TTS settings", "GET", "/settings/tts")
        if r:
            self.log(f"    TTS settings: {r}", "INFO")

        # POST /tts — toggles TTS enabled/disabled (accepts {enabled: bool})
        r2 = self.test(
            "Enable TTS via API",
            "POST",
            "/tts",
            json_data={"enabled": True},
        )
        if r2:
            self.log(f"    TTS enable response: {r2}", "INFO")

        r3 = self.test(
            "Disable TTS via API",
            "POST",
            "/tts",
            json_data={"enabled": False},
        )
        if r3:
            self.log(f"    TTS disable response: {r3}", "INFO")

        # Re-enable TTS so it's not left disabled
        self.test("Re-enable TTS", "POST", "/tts", json_data={"enabled": True})

        # Stop speaking
        self.test("Stop speaking", "POST", "/stop_speaking", json_data={})

    def test_voice(self):
        self.section("5. Voice Mode")

        r = self.test(
            "Toggle voice mode ON",
            "POST",
            "/voice_mode",
            json_data={"enabled": True},
        )
        if r:
            self.log(f"    Voice mode response: {r}", "INFO")

        time.sleep(1)

        r2 = self.test(
            "Toggle voice mode OFF",
            "POST",
            "/voice_mode",
            json_data={"enabled": False},
        )
        if r2:
            self.log(f"    Voice mode response: {r2}", "INFO")

    def test_music(self):
        self.section("6. Music Player")

        # Status
        r = self.test("Get music status", "GET", "/music/status")
        if r:
            self.log(f"    Music status: {r}", "INFO")

        # Play via generic control endpoint
        r2 = self.test(
            "Play music (jazz)",
            "POST",
            "/music",
            json_data={"action": "play", "query": "jazz"},
        )
        if r2:
            self.log(f"    Play response: {r2}", "INFO")

        time.sleep(2)

        # Pause
        r3 = self.test("Pause music", "POST", "/music/pause")
        if r3:
            self.log(f"    Pause response: {r3}", "INFO")

        # Resume
        r4 = self.test("Resume music", "POST", "/music/resume")
        if r4:
            self.log(f"    Resume response: {r4}", "INFO")

        # Set volume
        r5 = self.test(
            "Set music volume to 60",
            "POST",
            "/music/volume",
            json_data={"volume": 60},
        )
        if r5:
            self.log(f"    Volume response: {r5}", "INFO")

        # Next track
        r6 = self.test("Next track", "POST", "/music/next")
        if r6:
            self.log(f"    Next response: {r6}", "INFO")

        # Previous track
        r7 = self.test("Previous track", "POST", "/music/previous")
        if r7:
            self.log(f"    Previous response: {r7}", "INFO")

        # Stop
        r8 = self.test(
            "Stop music",
            "POST",
            "/music",
            json_data={"action": "stop"},
        )
        if r8:
            self.log(f"    Stop response: {r8}", "INFO")

    def test_system(self):
        self.section("7. System Monitoring & Features")

        r = self.test(
            "System health (CPU/Battery)",
            "GET",
            "/system/health",
            required_fields=["battery", "cpu"],
        )
        if r:
            self.log(f"    CPU: {r.get('cpu')}%  Battery: {r.get('battery')}", "INFO")

        r2 = self.test("Features status", "GET", "/features")
        if r2:
            self.features = r2
            self.log(f"    Features: {r2}", "INFO")

    def test_vision(self):
        self.section("8. Computer Vision (Screen Analysis)")

        r = self.test(
            "Analyze screen (vision)",
            "POST",
            "/system/vision/analyze",
            json_data={},
        )
        if r:
            self.log(f"    Vision result keys: {list(r.keys()) if isinstance(r, dict) else r}", "INFO")

    def test_dashboard(self):
        self.section("9. Dashboard (Briefing & Notifications)")

        r = self.test(
            "Get morning briefing",
            "GET",
            "/briefing",
            required_fields=["status"],
        )
        if r:
            self.log(f"    Briefing: {str(r.get('briefing',''))[:150]}…", "INFO")

        r2 = self.test(
            "Get notifications",
            "GET",
            "/notifications",
            required_fields=["status", "notifications"],
        )
        if r2:
            n = r2.get("notifications", [])
            self.log(f"    Notifications count: {len(n)}", "INFO")

    def test_notion(self):
        self.section("10. Notion Integration")

        notion_available = self.features.get("notion", False)
        if not notion_available:
            self.log("    Notion not configured — testing endpoint validation", "WARN")
            # Should return a proper error, not 500
            r = self.test(
                "Notion summarize (no key, expects error)",
                "POST",
                "/notion/summarize",
                json_data={"page_id": "fake-page-id"},
                expected_status=500,  # 500 or 400 depending on impl
            )
            # If it's actually 400 it still shows endpoint exists
            if r is None:
                # Try expecting 400
                self.test(
                    "Notion summarize (missing key → 400)",
                    "POST",
                    "/notion/summarize",
                    json_data={},
                    expected_status=400,
                )
        else:
            self.log("    Notion configured ✓", "INFO")

    def test_ai_commands(self):
        self.section("11. AI-Powered Commands (via /message)")

        commands = [
            ("Calendar check", "What's on my calendar today?"),
            ("Open app", "Open Notepad"),
            ("Screenshot", "Take a screenshot"),
            ("System info", "What's my CPU usage?"),
            ("Joke", "Tell me a short joke"),
        ]

        for label, cmd in commands:
            r = self.test(
                f"Command: {label}",
                "POST",
                "/message",
                json_data={"message": cmd, "model": "gpt-4o-mini"},
                required_fields=["status", "response"],
            )
            if r:
                self.log(f"    → {str(r.get('response',''))[:100]}…", "INFO")

    # ─────────── runner ───────────

    def run(self):
        print("\n" + "=" * 55)
        print("  ARIA COMPREHENSIVE FEATURE TEST SUITE")
        print("  Testing: http://localhost:8000")
        print("=" * 55)

        self.test_core()
        self.test_chat()
        self.test_models()
        self.test_tts()
        self.test_voice()
        self.test_music()
        self.test_system()
        self.test_vision()
        self.test_dashboard()
        self.test_notion()
        self.test_ai_commands()

        self.print_summary()

    def print_summary(self):
        self.section("FINAL RESULTS")
        total = len(self.results["passed"]) + len(self.results["failed"]) + len(self.results["skipped"])
        p = len(self.results["passed"])
        f = len(self.results["failed"])
        s = len(self.results["skipped"])
        active = p + f

        print(f"  Total Tests : {total}")
        print(f"  PASSED      : {p}")
        print(f"  FAILED      : {f}")
        print(f"  SKIPPED     : {s}")

        rate = (p / active * 100) if active > 0 else 0
        print(f"\n  Success Rate: {rate:.1f}%")

        if self.results["failed"]:
            print("\n  Failed Tests:")
            for t in self.results["failed"]:
                print(f"    - {t}")

        print()


if __name__ == "__main__":
    t = ARIAFeatureTester()
    t.run()
