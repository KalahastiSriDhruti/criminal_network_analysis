from pathlib import Path

DASHBOARD = Path(__file__).resolve().parents[1] / "dist/index.html"


def test_dashboard_can_connect_to_real_api_without_persisting_token() -> None:
    html = DASHBOARD.read_text()
    assert 'id="apiForm"' in html
    assert 'type="password"' in html
    assert "apiRequest('/suspects?limit=20')" in html
    assert "apiRequest(`/suspects/${encodeURIComponent(id)}/evidence`)" in html
    assert "apiRequest(`/raw/${encodeURIComponent(e.ref)}`)" in html
    assert "localStorage" not in html
    assert "sessionStorage" not in html


def test_dashboard_exposes_live_review_and_evaluation_workflows() -> None:
    html = DASHBOARD.read_text()
    assert "apiRequest('/er/queue')" in html
    assert "data-live-decision" in html
    assert "apiRequest('/eval/ledger')" in html
    assert "Failed gates remain visible" in html
