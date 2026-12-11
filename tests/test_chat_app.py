"""End-to-end HTTP API tests for the local side-by-side chat interface (`chat_app.py`)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from plato_kblam.chat_app import CURATED_EXAMPLES, make_chat_handler


class _MockChatEngine:
    def __init__(self) -> None:
        self.cards = {
            "fda_2025_46": {
                "card_id": "fda_2025_46",
                "bucket": "B1_fda",
                "entity_name": "Nereus",
                "brand_name": "Nereus",
                "active_ingredient": "tradipitant",
                "approval_date": "2025-12-30",
                "card_text": "Drug: Nereus (tradipitant). Dose: 85 mg or 170 mg oral.",
            }
        }

    def get_status(self):
        return {
            "state": "ready",
            "status_message": "Ready",
            "error_detail": None,
            "indexed_cards": len(self.cards),
            "total_cards": len(self.cards),
            "student_id": "google/gemma-3-1b-it",
            "hardware": "Mock CPU",
            "dtype": "torch.bfloat16",
            "routing_layer": 20,
            "active_cards": len(self.cards),
            "custom_cards": sum(1 for k in self.cards if k.startswith("custom_")),
            "max_custom_cards": 25,
            "mean_index_ms_per_card": 37.5,
            "examples": CURATED_EXAMPLES,
        }

    def list_cards(self, query: str = "", limit: int = 200):
        q = query.lower()
        return [
            c
            for c in self.cards.values()
            if not q or q in c["entity_name"].lower() or q in c["card_text"].lower()
        ][:limit]

    def ask(self, question: str, *, mode: str = "both", max_new_tokens: int = 160):
        if not question.strip():
            raise ValueError("Question cannot be empty.")
        top = next(iter(self.cards.values()), None)
        return {
            "question": question,
            "mode": mode,
            "active_cards": len(self.cards),
            "base": {"answer": "I do not have verified information.", "latency_ms": 180.0}
            if mode in ("both", "base")
            else None,
            "evolving": {
                "answer": "85 mg or 170 mg oral (tradipitant).",
                "latency_ms": 195.0,
                "routing_ms": 14.2,
                "generation_ms": 180.8,
                "routed_card": {**top, "score": 0.0825} if top else None,
                "top_candidates": (
                    [{"card_id": top["card_id"], "entity_name": top["entity_name"], "bucket": top["bucket"], "score": 0.0825}]
                    if top
                    else []
                ),
            }
            if mode in ("both", "evolving")
            else None,
        }

    def add_custom_card(self, entity_name: str, card_text: str, *, bucket: str = "custom"):
        if not entity_name.strip() or not card_text.strip():
            raise ValueError("Both entity_name and card_text are required.")
        cid = "custom_test01"
        c = {
            "card_id": cid,
            "bucket": bucket,
            "entity_name": entity_name,
            "brand_name": entity_name,
            "active_ingredient": entity_name,
            "approval_date": "2026-Live",
            "card_text": card_text,
        }
        self.cards[cid] = c
        return {"card": c, "index_ms": 38.4, "active_cards": len(self.cards)}

    def delete_card(self, card_id: str):
        removed = self.cards.pop(card_id, None) is not None
        return {"deleted": removed, "card_id": card_id, "active_cards": len(self.cards)}

    def reset_kb(self):
        self.cards = {
            "fda_2025_46": {
                "card_id": "fda_2025_46",
                "bucket": "B1_fda",
                "entity_name": "Nereus",
                "brand_name": "Nereus",
                "active_ingredient": "tradipitant",
                "approval_date": "2025-12-30",
                "card_text": "Drug: Nereus (tradipitant). Dose: 85 mg or 170 mg oral.",
            }
        }
        return {"reset": True, "restored_count": 1, "active_cards": len(self.cards)}


def _req(url: str, method: str = "GET", payload: dict | None = None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=5) as resp:
        return resp.status, resp.read().decode("utf-8")


def test_chat_http_server_full_lifecycle():
    engine = _MockChatEngine()
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_chat_handler(engine))
    port = server.server_address[1]
    t = threading.Thread(target=server.serve_forever, daemon=True)
    t.start()
    base_url = f"http://127.0.0.1:{port}"
    try:
        # 1. HTML UI loads cleanly
        status, html = _req(f"{base_url}/")
        assert status == 200
        assert "Plato-KBLaM" in html and "/api/chat" in html

        # 2. Status endpoint
        status, body = _req(f"{base_url}/api/status")
        assert status == 200
        st = json.loads(body)
        assert st["state"] == "ready"
        assert st["active_cards"] == 1
        assert len(st["examples"]) == 6

        # 3. Side-by-side chat comparison
        status, body = _req(f"{base_url}/api/chat", method="POST", payload={"question": "Dose of Nereus?", "mode": "both"})
        assert status == 200
        chat = json.loads(body)
        assert chat["base"] is not None and chat["evolving"] is not None
        assert chat["evolving"]["routed_card"]["card_id"] == "fda_2025_46"

        # 4. Empty question returns 400
        try:
            _req(f"{base_url}/api/chat", method="POST", payload={"question": "   "})
            assert False, "Expected HTTP 400 on empty question"
        except urllib.error.HTTPError as err:
            assert err.code == 400

        # 5. Live card injection -> searchable -> instant deletion -> KB reset
        status, body = _req(
            f"{base_url}/api/cards",
            method="POST",
            payload={"entity_name": "CardioNova", "card_text": "CardioNova 45 mg PO BID."},
        )
        assert status == 201
        added = json.loads(body)
        assert added["active_cards"] == 2
        cid = added["card"]["card_id"]

        status, body = _req(f"{base_url}/api/cards?q=CardioNova")
        assert status == 200
        found = json.loads(body)["cards"]
        assert len(found) == 1 and found[0]["card_id"] == cid

        status, body = _req(f"{base_url}/api/cards/{cid}", method="DELETE")
        assert status == 200
        deleted = json.loads(body)
        assert deleted["deleted"] is True and deleted["active_cards"] == 1

        status, body = _req(f"{base_url}/api/reset", method="POST", payload={})
        assert status == 200
        reset_res = json.loads(body)
        assert reset_res["reset"] is True and reset_res["active_cards"] == 1
    finally:
        server.shutdown()
        server.server_close()


def test_chat_html_javascript_syntax_valid(tmp_path):
    import re
    import shutil
    import subprocess

    from plato_kblam.chat_app import CHAT_HTML

    m = re.search(r"<script>(.*)</script>", CHAT_HTML, re.S)
    assert m is not None
    js_code = m.group(1)
    assert '.join("\\n")' in js_code
    if shutil.which("node"):
        js_file = tmp_path / "chat_ui.js"
        js_file.write_text(js_code, encoding="utf-8")
        res = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"JS syntax error: {res.stderr}"


def test_hf_space_bundle_staging(tmp_path):
    import importlib.util
    from pathlib import Path

    script = Path(__file__).resolve().parents[1] / "scripts" / "deploy_hf_space.py"
    spec = importlib.util.spec_from_file_location("deploy_hf_space", script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    bundle = mod.stage_space_bundle(tmp_path / "space_bundle")
    assert (bundle / "Dockerfile").exists()
    assert (bundle / "README.md").exists()
    assert (bundle / "pyproject.toml").exists()
    assert (bundle / "data" / "fda_2025_2026_approvals.json").exists()
    assert (bundle / "src" / "plato_kblam" / "chat_app.py").exists()
    readme = (bundle / "README.md").read_text(encoding="utf-8")
    assert "sdk: docker" in readme and "app_port: 7860" in readme
