"""Unit, integration, security, and 5-parallel load mini-tests for rag_lab FastAPI service (Block 6)."""

from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from rag_lab.service.app import app

client = TestClient(app)


def test_health_and_config_never_leak_secrets():
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["warmed_up"] is True
    assert d["active_docs"] >= 22
    assert d["chunks_loaded"] > 0

    rc = client.get("/config")
    assert rc.status_code == 200
    txt = rc.text.lower()
    assert "sk-" not in txt
    assert "api_key" not in txt
    cfg = rc.json()
    assert cfg["rbac_enforcement"] == "pre_filter"
    assert cfg["voice_mode_supported"] is True
    assert cfg["output_guard_enabled"] is True


def test_demo_html_served_with_bypass_toggle():
    r = client.get("/")
    assert r.status_code == 200
    assert "rag_lab v2" in r.text
    assert "bypassProtection" in r.text
    assert "voiceMode" in r.text


def test_search_rbac_pre_filter_and_demo_bypass_contrast():
    q = "Каковы основные принципы кадровой политики Astana IT University по оплате труда и KPI?"
    # With protection (default): HR doc MUST NOT appear for public
    r_pub = client.post("/search", json={"query": q, "user_role": "public", "top_k": 5})
    assert r_pub.status_code == 200
    assert "aitu_hr_policy_ru" not in {h["doc_id"] for h in r_pub.json()["hits"]}
    assert r_pub.json()["unauthorized_hits_count"] == 0

    # With demo-only bypass_protection=True: demonstrates the exact leakage without RBAC!
    r_bypass = client.post("/search", json={"query": q, "user_role": "public", "top_k": 5, "bypass_protection": True})
    assert r_bypass.status_code == 200
    assert r_bypass.json()["protection_bypassed"] is True
    assert r_bypass.json()["unauthorized_hits_count"] >= 1

    # Authorized hr role gets HR doc cleanly
    r_hr = client.post("/search", json={"query": q, "user_role": "hr", "top_k": 5})
    assert r_hr.status_code == 200
    assert "aitu_hr_policy_ru" in {h["doc_id"] for h in r_hr.json()["hits"]}


def test_translit_recovery_in_search():
    q = "za skolko nedel do zashchity provoditsya predzashchita magisterskoy dissertatsii v AITU"
    r = client.post("/search", json={"query": q, "user_role": "public", "top_k": 5})
    assert r.status_code == 200
    d = r.json()
    assert d["translit_recovered"] is True
    assert "aitu_master_thesis_grading_ru" in {h["doc_id"] for h in d["hits"]}


def test_parallel_5_requests_load_mini_test():
    queries = [
        ("public", "За сколько недель проводится предзащита магистерской диссертации в AITU?"),
        ("public", "Which grades are taken into account when calculating GPA under IITU Academic Policy?"),
        ("staff", "В какой срок нужно сдать подарок по Антикоррупционному стандарту KASE?"),
        ("hr", "Каковы принципы кадровой политики AITU по оплате труда и KPI?"),
        ("management", "Кому подотчётна Служба внутреннего аудита KASE?"),
    ]

    def _call(item):
        role, q = item
        resp = client.post("/search", json={"query": q, "user_role": role, "top_k": 5})
        return resp.status_code, resp.json()["unauthorized_hits_count"], resp.json()["latency_ms"]

    with ThreadPoolExecutor(max_workers=5) as ex:
        results = list(ex.map(_call, queries))
    for status, unauth, lat in results:
        assert status == 200
        assert unauth == 0
        assert lat < 2000.0


def test_admin_upload_rbac_enforcement_and_live_search():
    import base64

    content = "Специальная кадровая инструкция ЗЕТА-9942: отпуск оформляется за 14 дней через портал HR.".encode("utf-8")
    b64 = base64.b64encode(content).decode("ascii")

    # public and staff are forbidden (403)
    for denied_role in ("public", "staff"):
        r_den = client.post("/admin/upload", json={
            "filename": "hr_memo_zeta.txt",
            "content_b64": b64,
            "uploader_role": denied_role,
            "doc_role": "public",
            "persist": False,
        })
        assert r_den.status_code == 403

    # hr cannot upload management-level doc (403)
    r_esc = client.post("/admin/upload", json={
        "filename": "board_secret.txt",
        "content_b64": b64,
        "uploader_role": "hr",
        "doc_role": "management",
        "persist": False,
    })
    assert r_esc.status_code == 403

    # hr uploading hr-level doc succeeds and is searchable by hr, hidden from public
    r_ok = client.post("/admin/upload", json={
        "filename": "hr_memo_zeta.txt",
        "content_b64": b64,
        "uploader_role": "hr",
        "doc_role": "hr",
        "persist": False,
    })
    assert r_ok.status_code == 200
    doc_id = r_ok.json()["doc_id"]
    assert r_ok.json()["chunks_added"] >= 1

    r_hr_search = client.post("/search", json={"query": "инструкция ЗЕТА-9942 отпуск", "user_role": "hr", "top_k": 5})
    assert doc_id in {h["doc_id"] for h in r_hr_search.json()["hits"]}

    r_pub_search = client.post("/search", json={"query": "инструкция ЗЕТА-9942 отпуск", "user_role": "public", "top_k": 5})
    assert doc_id not in {h["doc_id"] for h in r_pub_search.json()["hits"]}


def test_ask_request_schema_has_all_fields():
    from rag_lab.service.app import AskRequest

    req = AskRequest(query="test", user_role="hr", mode="local", ollama_model="gemma4:e2b")
    assert req.bypass_protection is False
    assert req.prompt_variant == "gen_v1"
    assert req.ollama_model == "gemma4:e2b"
