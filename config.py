import os

from dotenv import load_dotenv

load_dotenv()

ENV = os.getenv("ENV", "development").lower()
ENABLE_DEV_ENDPOINTS = os.getenv(
    "ENABLE_DEV_ENDPOINTS",
    "true" if ENV == "development" else "false",
).lower() == "true"
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
RERANK_SCORE_THRESHOLD = float(os.getenv("RERANK_SCORE_THRESHOLD", "-2.0"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "60"))
RATE_LIMIT_WINDOW_SECONDS = int(os.getenv("RATE_LIMIT_WINDOW_SECONDS", "60"))
