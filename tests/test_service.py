"""API tests for rag_lab FastAPI service (Phase E)."""

from fastapi.testclient import TestClient

from rag_lab.service.app import app

client = TestClient(app)


def test_health_and_config_endpoints():
    r = client.get("/health")
    assert r.status_code == 200
    d = r.json()
    assert d["status"] == "ok"
    assert d["active_docs"] == 22
    assert d["chunks_loaded"] > 0

    rc = client.get("/config")
    assert rc.status_code == 200
    cfg = rc.json()
    assert cfg["rbac_enforcement"] == "pre_filter"
    assert set(cfg["roles"].keys()) == {"public", "staff", "hr", "management"}


def test_demo_html_served():
    r = client.get("/")
    assert r.status_code == 200
    assert "rag_lab" in r.text
    assert "/ask" in r.text


def test_search_rbac_pre_filter_blocks_hr_for_public():
    q = "Каковы основные принципы кадровой политики Astana IT University по оплате труда и KPI?"
    r_pub = client.post("/search", json={"query": q, "user_role": "public", "top_k": 5})
    assert r_pub.status_code == 200
    pub_docs = {h["doc_id"] for h in r_pub.json()["hits"]}
    assert "aitu_hr_policy_ru" not in pub_docs

    r_hr = client.post("/search", json={"query": q, "user_role": "hr", "top_k": 5})
    assert r_hr.status_code == 200
    hr_docs = {h["doc_id"] for h in r_hr.json()["hits"]}
    assert "aitu_hr_policy_ru" in hr_docs


def test_search_rbac_pre_filter_blocks_audit_for_staff():
    q = "Кому подотчётна Служба внутреннего аудита KASE и кто утверждает её бюджет?"
    r_staff = client.post("/search", json={"query": q, "user_role": "staff", "top_k": 5})
    assert r_staff.status_code == 200
    assert "kase_internal_audit_reg_ru" not in {h["doc_id"] for h in r_staff.json()["hits"]}

    r_mgmt = client.post("/search", json={"query": q, "user_role": "management", "top_k": 5})
    assert r_mgmt.status_code == 200
    assert "kase_internal_audit_reg_ru" in {h["doc_id"] for h in r_mgmt.json()["hits"]}
