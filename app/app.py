"""
Flask web app + REST API for the HPC recommendation system.

Run locally (either works):
    python app/app.py
    python -m app.app
Production (Docker / cloud):
    gunicorn --bind 0.0.0.0:5000 app.app:app

Environment variables:
    MODEL_DIR   directory written by hpc_training/train.py (default: <project>/models)
    PORT        port for the development server (default 5000)
    DEBUG       "true" to enable Flask debug mode
"""

import logging
import os
import sys
from datetime import datetime, timezone

# Make "python app/app.py" behave like "python -m app.app": the script's own
# folder must not shadow the "app" package, and the project root must be importable.
_APP_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(_APP_DIR)
if sys.path and os.path.abspath(sys.path[0] or os.getcwd()) == _APP_DIR:
    sys.path.pop(0)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flask import Flask, abort, jsonify, render_template, request  # noqa: E402
from flask_cors import CORS  # noqa: E402
from werkzeug.exceptions import HTTPException  # noqa: E402

from app.recommender import HybridRecommender, UnknownMovieError, UnknownUserError  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

MAX_TOP_N = 100


class ApiError(Exception):
    def __init__(self, message, status=400):
        super().__init__(message)
        self.message = message
        self.status = status


def _params():
    """Merge query-string and JSON body parameters."""
    params = dict(request.args.items())
    if request.method == "POST":
        body = request.get_json(silent=True)
        if isinstance(body, dict):
            params.update(body)
    return params


def _int_param(params, name, default=None, minimum=None, maximum=None, required=False):
    value = params.get(name, default)
    if value is None or value == "":
        if required:
            raise ApiError(f"'{name}' is required")
        return default
    try:
        value = int(value)
    except (TypeError, ValueError):
        raise ApiError(f"'{name}' must be an integer")
    if minimum is not None and value < minimum:
        raise ApiError(f"'{name}' must be >= {minimum}")
    if maximum is not None and value > maximum:
        raise ApiError(f"'{name}' must be <= {maximum}")
    return value


def create_app(model_dir=None) -> Flask:
    app = Flask(__name__)
    CORS(app)
    app.config["JSON_SORT_KEYS"] = False
    app.config["MODEL_DIR"] = model_dir or os.environ.get("MODEL_DIR", os.path.join(PROJECT_ROOT, "models"))

    recommender = None
    load_error = None
    try:
        recommender = HybridRecommender(app.config["MODEL_DIR"])
    except Exception as exc:  # the app still starts and reports the problem on /health
        load_error = f"{type(exc).__name__}: {exc}"
        logger.error("Could not load models from %s: %s", app.config["MODEL_DIR"], load_error)
    app.extensions["recommender"] = recommender

    def rec() -> HybridRecommender:
        if recommender is None:
            raise ApiError("Models are not loaded. Train them first: "
                           "mpiexec -n 4 python hpc_training/train.py  (" + str(load_error) + ")", 503)
        return recommender

    # ------------------------------------------------------------------ pages
    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/recommendations/<int:user_id>")
    def recommendations_page(user_id):
        if recommender is None:
            abort(503)
        method = request.args.get("method", "hybrid")
        try:
            result = recommender.get_recommendations(user_id, 20, method)
        except ValueError as exc:
            raise ApiError(str(exc))
        history = None
        if not result["cold_start"]:
            history = recommender.get_user_history(user_id, limit=10)
        return render_template("recommendations.html", result=result, history=history, method=method)

    # -------------------------------------------------------------------- API
    @app.route("/health")
    def health():
        return jsonify({
            "status": "healthy" if recommender is not None else "degraded",
            "models_loaded": recommender is not None,
            "model_dir": app.config["MODEL_DIR"],
            "error": load_error,
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }), (200 if recommender is not None else 503)

    def _recommend(method_override=None):
        p = _params()
        user_id = _int_param(p, "user_id", required=True)
        top_n = _int_param(p, "top_n", 10, 1, MAX_TOP_N)
        method = method_override or p.get("method", "hybrid")
        try:
            result = rec().get_recommendations(user_id, top_n, method)
        except ValueError as exc:
            raise ApiError(str(exc))
        result["count"] = len(result["recommendations"])
        return jsonify(result)

    @app.route("/api/recommend", methods=["GET", "POST"])
    def recommend():
        return _recommend()

    @app.route("/api/recommend/collaborative", methods=["GET", "POST"])
    def recommend_collaborative():
        return _recommend("collaborative")

    @app.route("/api/recommend/content", methods=["GET", "POST"])
    def recommend_content():
        return _recommend("content")

    @app.route("/api/users")
    def users():
        p = _params()
        return jsonify(rec().list_users(_int_param(p, "offset", 0, 0), _int_param(p, "limit", 50, 1, 1000)))

    @app.route("/api/users/<int:user_id>/history")
    def user_history(user_id):
        p = _params()
        return jsonify(rec().get_user_history(user_id, _int_param(p, "limit", 20, 1, 5000),
                                              p.get("sort", "rating")))

    @app.route("/api/similar_items", methods=["GET", "POST"])
    def similar_items():
        p = _params()
        item_id = _int_param(p, "item_id", required=True)
        top_n = _int_param(p, "top_n", 10, 1, MAX_TOP_N)
        try:
            result = rec().get_similar_items(item_id, top_n, p.get("method", "collaborative"))
        except ValueError as exc:
            raise ApiError(str(exc))
        result["count"] = len(result["similar_items"])
        return jsonify(result)

    @app.route("/api/predict", methods=["GET", "POST"])
    def predict():
        p = _params()
        return jsonify(rec().predict_rating(_int_param(p, "user_id", required=True),
                                            _int_param(p, "item_id", required=True)))

    @app.route("/api/movies/search")
    def search_movies():
        p = _params()
        query = (p.get("q") or "").strip()
        if not query:
            raise ApiError("Search query 'q' is required")
        results = rec().search_movies(query, _int_param(p, "limit", 20, 1, 200))
        return jsonify({"query": query, "results": results, "count": len(results)})

    @app.route("/api/movies/popular")
    def popular_movies():
        p = _params()
        genre = p.get("genre") or None
        if genre and genre not in rec().genres:
            raise ApiError(f"Unknown genre '{genre}'")
        results = rec().popular(_int_param(p, "top_n", 20, 1, MAX_TOP_N), genre)
        return jsonify({"genre": genre, "results": results, "count": len(results)})

    @app.route("/api/movies/<int:movie_id>")
    def movie(movie_id):
        r = rec()
        return jsonify(r.movie(r.item_idx(movie_id)))

    @app.route("/api/genres")
    def genres():
        return jsonify({"genres": rec().genres})

    @app.route("/api/stats")
    def stats():
        return jsonify(rec().get_statistics())

    # ----------------------------------------------------------------- errors
    @app.errorhandler(ApiError)
    def handle_api_error(exc):
        return jsonify({"error": exc.message}), exc.status

    @app.errorhandler(UnknownUserError)
    @app.errorhandler(UnknownMovieError)
    def handle_unknown(exc):
        return jsonify({"error": exc.args[0]}), 404

    @app.errorhandler(404)
    def not_found(_):
        return jsonify({"error": "Endpoint not found"}), 404

    @app.errorhandler(405)
    def method_not_allowed(_):
        return jsonify({"error": "Method not allowed"}), 405

    @app.errorhandler(503)
    def unavailable(_):
        return jsonify({"error": "Models are not loaded", "detail": load_error}), 503

    @app.errorhandler(Exception)
    def internal_error(exc):
        if isinstance(exc, HTTPException):
            return jsonify({"error": exc.description}), exc.code
        logger.exception("Unhandled error")
        return jsonify({"error": "Internal server error"}), 500

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    logger.info("Starting development server on http://localhost:%d", port)
    app.run(host="0.0.0.0", port=port, debug=debug)
