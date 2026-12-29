import time
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from stock_forecast.domain.errors import MarketDataUnavailableError
from stock_forecast.interfaces.api import create_app


@pytest.fixture
def client(container):
    with TestClient(create_app(container)) as test_client:
        yield test_client


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "20250101-000000"}


def test_index_redirects_to_docs(client):
    assert client.get("/").url.path == "/docs"


def test_predict_from_request_data(client, series):
    body = client.post("/api/v1/predictions", json={"closes": series.closes}).json()
    assert body["last_close"] == round(series.last_close, 2)
    assert body["lower_bound"] < body["predicted_close"] < body["upper_bound"]


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"closes": []},
        {"closes": [30.0] * 5},
        {"closes": [30.0] * 40 + [-1]},
        {"closes": ["abc"]},
        {"closes": [30.0] * 2001},
    ],
)
def test_invalid_input_returns_422(client, payload):
    assert client.post("/api/v1/predictions", json=payload).status_code == 422


def test_predict_next_session(client, series):
    body = client.get("/api/v1/predictions/next").json()
    assert body["ticker"] == "ITUB4.SA"
    assert body["reference_date"] == series.last_date.isoformat()
    assert body["target_date"] > body["reference_date"]
    assert body["is_fresh"] is True


def test_market_data_outage_returns_503(container):
    class Offline:
        def fetch(self, ticker):
            raise MarketDataUnavailableError("fora do ar")

    with TestClient(create_app(replace(container, provider=Offline()))) as client:
        response = client.get("/api/v1/predictions/next")
    assert response.status_code == 503
    assert response.json() == {"detail": "fora do ar"}


def test_model_card(client):
    body = client.get("/api/v1/model").json()
    assert body["algorithm"] == "LSTM"
    assert body["required_closes"] == 29
    assert body["benchmarks"]["naive"]["rmse"] == 0.5


def test_monitoring_feeds_prometheus(client):
    body = client.get("/api/v1/monitoring").json()
    assert body["diagnosis"]["status"] in {"healthy", "warning", "degraded"}
    exposed = client.get("/metrics").text
    assert 'model_error{metric="rmse",origin="replay"}' in exposed
    assert (
        'http_requests_total{method="GET",route="/api/v1/monitoring",status="200"} 1.0' in exposed
    )


def test_unknown_routes_share_one_metric_label(client):
    client.get("/a")
    client.get("/b")
    exposed = client.get("/metrics").text
    assert 'route="unmatched",status="404"} 2.0' in exposed


def test_monitoring_window_is_validated(client):
    assert client.get("/api/v1/monitoring?sessions=5").status_code == 422
    assert client.get("/api/v1/monitoring?sessions=250").status_code == 422


def test_indicators_are_refreshed_in_background(container):
    settings = container.settings.model_copy(update={"monitoring_refresh_seconds": 60})
    with TestClient(create_app(replace(container, settings=settings))) as client:
        deadline = time.monotonic() + 5
        while 'origin="replay"' not in client.get("/metrics").text:
            assert time.monotonic() < deadline, "indicadores não foram publicados"
            time.sleep(0.05)


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e300"])
def test_unrepresentable_prices_return_422(client, value):
    body = f'{{"closes": [{", ".join(["30.0"] * 60 + [value])}]}}'
    headers = {"Content-Type": "application/json"}
    response = client.post("/api/v1/predictions", content=body, headers=headers)
    assert response.status_code == 422
    assert "closes.60" in response.json()["detail"]


def test_status_is_undefined_before_the_first_evaluation(client):
    assert "model_status NaN" in client.get("/metrics").text
