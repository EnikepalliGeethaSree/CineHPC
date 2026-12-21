"""Flask API tests against the trained models in models/."""

import pytest

from conftest import MODEL_DIR, requires_models

pytestmark = requires_models


@pytest.fixture(scope="module")
def client():
    from app.app import create_app
    app = create_app(MODEL_DIR)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(scope="module")
def service(client):
    return client.application.extensions["recommender"]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.get_json()["models_loaded"] is True


@pytest.mark.parametrize("method", ["hybrid", "collaborative", "content", "popular"])
def test_recommend_methods(client, service, method):
    r = client.get(f"/api/recommend?user_id=1&top_n=10&method={method}")
    assert r.status_code == 200
    data = r.get_json()
    assert data["method"] == method and data["count"] == 10
    rated = {m["item_id"] for m in client.get("/api/users/1/history?limit=5000").get_json()["history"]}
    recommended = {m["item_id"] for m in data["recommendations"]}
    assert not recommended & rated, "already-rated movies must not be recommended"
    for m in data["recommendations"]:
        assert m["title"] and not m["title"].startswith("Movie ")
        assert 0.5 <= m["predicted_rating"] <= 5.0


def test_recommendations_are_personalised(client):
    a = {m["item_id"] for m in client.get("/api/recommend?user_id=1&top_n=10").get_json()["recommendations"]}
    b = {m["item_id"] for m in client.get("/api/recommend?user_id=414&top_n=10").get_json()["recommendations"]}
    assert a != b


def test_post_recommend(client):
    r = client.post("/api/recommend", json={"user_id": 5, "top_n": 3})
    assert r.status_code == 200 and r.get_json()["count"] == 3


def test_compat_endpoints(client):
    assert client.get("/api/recommend/collaborative?user_id=2").get_json()["method"] == "collaborative"
    assert client.get("/api/recommend/content?user_id=2").get_json()["method"] == "content"


def test_unknown_user_gets_cold_start(client):
    data = client.get("/api/recommend?user_id=999999&top_n=5").get_json()
    assert data["cold_start"] is True and data["count"] == 5


@pytest.mark.parametrize("query,status", [
    ("/api/recommend", 400),
    ("/api/recommend?user_id=abc", 400),
    ("/api/recommend?user_id=1&top_n=0", 400),
    ("/api/recommend?user_id=1&top_n=1000", 400),
    ("/api/recommend?user_id=1&method=magic", 400),
    ("/api/similar_items?item_id=99999999", 404),
    ("/api/users/99999/history", 404),
    ("/api/movies/search", 400),
    ("/api/movies/popular?genre=NotAGenre", 400),
    ("/does-not-exist", 404),
])
def test_input_validation(client, query, status):
    r = client.get(query)
    assert r.status_code == status
    assert "error" in r.get_json()


def test_similar_items(client):
    data = client.get("/api/similar_items?item_id=1&top_n=5").get_json()  # Toy Story
    assert data["item"]["title"] == "Toy Story"
    assert data["count"] == 5 and all(m["item_id"] != 1 for m in data["similar_items"])
    content = client.get("/api/similar_items?item_id=1&top_n=5&method=content").get_json()
    assert any("Animation" in m["genres"] for m in content["similar_items"])


def test_predict_returns_actual_rating_when_known(client):
    data = client.post("/api/predict", json={"user_id": 1, "item_id": 1}).get_json()
    assert data["actual_rating"] == 4.0  # user 1 rated Toy Story 4.0 in ratings.csv
    assert 0.5 <= data["predicted_rating"] <= 5.0


def test_search(client):
    data = client.get("/api/movies/search?q=matrix").get_json()
    assert data["results"][0]["title"] == "The Matrix"


def test_movie_and_genres_and_popular(client):
    assert client.get("/api/movies/2571").get_json()["year"] == 1999
    genres = client.get("/api/genres").get_json()["genres"]
    assert "Comedy" in genres
    pop = client.get("/api/movies/popular?genre=Comedy&top_n=5").get_json()
    assert pop["count"] == 5 and all("Comedy" in m["genres"] for m in pop["results"])


def test_history(client):
    data = client.get("/api/users/1/history?limit=5").get_json()
    assert data["n_rated"] == 232  # user 1 has 232 ratings in ml-latest-small
    ratings = [m["user_rating"] for m in data["history"]]
    assert ratings == sorted(ratings, reverse=True)


def test_users(client):
    data = client.get("/api/users?limit=3").get_json()
    assert data["total"] == 610 and [u["user_id"] for u in data["users"]] == [1, 2, 3]


def test_stats_reports_real_metrics(client):
    s = client.get("/api/stats").get_json()
    assert s["n_users"] == 610 and s["n_ratings"] == 100836
    rp = s["test_metrics"]["rating_prediction"]
    assert rp["als"]["rmse"] < rp["bias_baseline"]["rmse"] < rp["global_mean_baseline"]["rmse"]
    rk = s["test_metrics"]["ranking"]
    assert rk["hybrid"]["ndcg@10"] > rk["popular"]["ndcg@10"]


def test_pages_render(client):
    assert client.get("/").status_code == 200
    page = client.get("/recommendations/1")
    assert page.status_code == 200 and b"user 1" in page.data
    assert client.get("/static/js/scripts.js").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200


def test_app_starts_without_models(tmp_path):
    from app.app import create_app
    app = create_app(str(tmp_path))
    c = app.test_client()
    assert c.get("/health").status_code == 503
    r = c.get("/api/recommend?user_id=1")
    assert r.status_code == 503 and "not loaded" in r.get_json()["error"]
