"""
live_test.py — ARIA Live API Test Suite
Hits every endpoint on the running server at http://localhost:8765

Usage (server must be running first):
  python live_test.py
  python live_test.py --host localhost --port 8765
"""
from __future__ import annotations
import io, sys, time, argparse, json
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

try:
    import requests
except ImportError:
    print("Install requests: pip install requests")
    sys.exit(1)

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-agent", action="store_true", help="Skip agent/ask (needs LLM key)")
    return p.parse_args()

# ─────────────────────────────────────────────────────────────────────────────

results: list[tuple[str, bool, str]] = []

def test(label: str, ok: bool, detail: str = ""):
    results.append((label, ok, detail))
    icon = "[OK]" if ok else "[FAIL]"
    print(f"  {icon}  {label}")
    if detail:
        d = str(detail)[:200].replace("\n", " ")
        print(f"         {d}")

def section(name: str):
    print(f"\n{'='*60}\n  {name}\n{'='*60}")

def get(base, path, **params):
    r = requests.get(f"{base}{path}", params=params, timeout=30)
    return r

def post(base, path, body):
    r = requests.post(f"{base}{path}", json=body, timeout=30)
    return r

def put(base, path, body):
    r = requests.put(f"{base}{path}", json=body, timeout=30)
    return r

def delete(base, path):
    r = requests.delete(f"{base}{path}", timeout=30)
    return r

# ─────────────────────────────────────────────────────────────────────────────
# Run
# ─────────────────────────────────────────────────────────────────────────────

def run():
    args = parse_args()
    BASE = f"http://{args.host}:{args.port}"
    print(f"\nARIA Live API Tests  →  {BASE}")
    print(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # ── 0. Connectivity check ───────────────────────────────────────────────
    section("0. Server Connectivity")
    try:
        r = get(BASE, "/v1/health")
        test("Server is reachable", r.status_code in (200, 503))
    except Exception as exc:
        test("Server is reachable", False, str(exc))
        print(f"\n  Server not running! Start with:\n  python -m aria.api.app\n")
        sys.exit(1)

    # ── 1. Health ────────────────────────────────────────────────────────────
    section("1. GET /v1/health")
    r = get(BASE, "/v1/health")
    j = r.json()
    test("Status 200", r.status_code == 200)
    test("Response has 'status' field", "status" in j, str(j))
    test("Response has 'vector_store_ok' field", "vector_store_ok" in j)
    test("Response has 'timestamp'", "timestamp" in j)
    print(f"         status={j.get('status')}  vector_store_ok={j.get('vector_store_ok')}")

    # ── 2. Stats ─────────────────────────────────────────────────────────────
    section("2. GET /v1/stats")
    r = get(BASE, "/v1/stats")
    if r.status_code == 503:
        test("Stats endpoint (AgentLoop needed)", False, "AgentLoop not ready (LLM key missing?)")
    else:
        j = r.json()
        test("Status 200", r.status_code == 200, str(r.status_code))
        test("Has vector_store field", "vector_store" in j)
        test("Has cache field", "cache" in j)
        test("Has registered_tools list", isinstance(j.get("registered_tools"), list))
        print(f"         tools={j.get('registered_tools', [])[:5]}")

    # ── 3. Memory — Add ──────────────────────────────────────────────────────
    section("3. POST /v1/memory  (add memory facts)")
    facts = [
        "ARIA was built with FastAPI and ChromaDB for scalable memory",
        "The agent uses GPT-4o with parallel tool execution",
        "Semantic memory enables ARIA to recall relevant context",
    ]
    for fact in facts:
        r = post(BASE, "/v1/memory", {"text": fact, "metadata": {"source": "live_test"}})
        if r.status_code == 503:
            test(f"Add fact (AgentLoop needed)", False, "AgentLoop not ready")
            break
        test(f"Add fact [{fact[:40]}...]", r.status_code == 201, str(r.status_code))

    # ── 4. Memory — Validation ───────────────────────────────────────────────
    section("3b. POST /v1/memory  (validation)")
    r = post(BASE, "/v1/memory", {"text": ""})
    test("Empty text rejected (422)", r.status_code == 422, str(r.status_code))

    # ── 5. Memory — Query ────────────────────────────────────────────────────
    section("4. GET /v1/memory  (semantic query)")
    r = get(BASE, "/v1/memory", q="semantic context recall", n=5)
    if r.status_code != 503:
        j = r.json()
        test("Status 200", r.status_code == 200)
        test("Has results list", isinstance(j.get("results"), list))
        test("Count matches", j.get("count") == len(j.get("results", [])))
        if j.get("results"):
            print(f"         top result: {j['results'][0][:80]}")

    # ── 6. Daily Notes ───────────────────────────────────────────────────────
    section("5. POST + GET /v1/memory/notes")
    r = post(BASE, "/v1/memory/notes", {"text": "Live test run — all endpoints verified"})
    if r.status_code != 503:
        test("Add note — 201", r.status_code == 201, str(r.status_code))

        r = get(BASE, "/v1/memory/notes", days=1)
        j = r.json()
        test("Get notes — 200", r.status_code == 200)
        test("Notes field present", "notes" in j)
        if j.get("notes"):
            print(f"         today's note snippet: {str(j['notes'])[:120]}")

    # ── 7. Lessons ───────────────────────────────────────────────────────────
    section("6. GET /v1/lessons")
    r = get(BASE, "/v1/lessons", n=5)
    if r.status_code != 503:
        j = r.json()
        test("GET /v1/lessons 200", r.status_code == 200)
        test("Has lessons list", isinstance(j.get("lessons"), list))
        test("Has count", isinstance(j.get("count"), int))
        print(f"         {j.get('count')} lesson(s) stored")

    r = get(BASE, "/v1/lessons", q="tool argument validation", n=3)
    if r.status_code != 503:
        j = r.json()
        test("Semantic lessons query works", r.status_code == 200)
        if j.get("lessons"):
            print(f"         top lesson: {j['lessons'][0].get('content', '')[:80]}")

    # ── 8. Skills ────────────────────────────────────────────────────────────
    section("7. Skills CRUD")
    skill_body = {
        "name": "live_test_skill",
        "content": "# Live Test Skill\nAlways verify your work before submitting."
    }

    r = put(BASE, "/v1/skills/live_test_skill", skill_body)
    if r.status_code != 503:
        test("PUT /v1/skills/{name} — create", r.status_code == 201, str(r.status_code))

        r = get(BASE, "/v1/skills")
        j = r.json()
        test("GET /v1/skills — list", r.status_code == 200)
        test("live_test_skill appears in list", "live_test_skill" in j.get("skills", []))
        print(f"         skills: {j.get('skills', [])}")

        r = get(BASE, "/v1/skills/live_test_skill")
        j = r.json()
        test("GET /v1/skills/{name}", r.status_code == 200)
        test("Skill content correct", "verify your work" in j.get("content", ""))

        r = get(BASE, "/v1/skills/nonexistent_skill_xyz")
        test("GET nonexistent skill → 404", r.status_code == 404)

        r = delete(BASE, "/v1/skills/live_test_skill")
        test("DELETE /v1/skills/{name}", r.status_code == 200)

        r = get(BASE, "/v1/skills/live_test_skill")
        test("Skill gone after delete → 404", r.status_code == 404)

    # ── 9. Pydantic Validation ───────────────────────────────────────────────
    section("8. Pydantic Validation (bad session_key)")
    r = post(BASE, "/v1/agent/ask", {
        "message": "hello",
        "session_key": "bad session key!"
    })
    test("Bad session_key rejected (422)", r.status_code == 422, str(r.status_code))

    r = post(BASE, "/v1/agent/ask", {"message": ""})
    test("Empty message rejected (422)", r.status_code == 422, str(r.status_code))

    # ── 10. Agent Ask ───────────────────────────────────────────────────────
    if not args.no_agent:
        section("9. POST /v1/agent/ask  (live LLM call)")
        r = post(BASE, "/v1/agent/ask", {
            "message": "What is 2 + 2? Reply with just the number.",
            "session_key": "live-test",
            "no_history": True
        })
        if r.status_code == 503:
            test("Agent ask (LLM unavailable)", False, "AgentLoop not initialized — check LLM key in .env")
        elif r.status_code == 200:
            j = r.json()
            test("Agent ask returned 200", True)
            test("Response has content", bool(j.get("content")))
            test("Response has session_key", j.get("session_key") == "live-test")
            test("Response has tool_calls list", isinstance(j.get("tool_calls"), list))
            test("Response has duration_ms", j.get("duration_ms", 0) > 0)
            print(f"         answer: {j.get('content', '')[:100]}")
            print(f"         tools used: {[t['tool_name'] for t in j.get('tool_calls', [])]}")
        else:
            test("Agent ask", False, f"HTTP {r.status_code}: {r.text[:200]}")
    else:
        section("9. Agent ask SKIPPED (--no-agent)")

    # ── Summary ─────────────────────────────────────────────────────────────
    total  = len(results)
    passed = sum(1 for _, ok, _ in results if ok)
    failed = total - passed

    print(f"\n{'='*60}")
    print(f"  ARIA Live API Tests Complete")
    print(f"  Passed: {passed}/{total}   Failed: {failed}/{total}")
    print(f"{'='*60}\n")

    if failed:
        print("Failed:")
        for label, ok, det in results:
            if not ok:
                print(f"  - {label}" + (f"  [{det[:80]}]" if det else ""))

    return 0 if failed == 0 else 1

if __name__ == "__main__":
    sys.exit(run())
