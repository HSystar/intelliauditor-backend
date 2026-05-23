import os
from functools import lru_cache

class Settings:
    APP_NAME    = os.getenv("APP_NAME",    "IntelliAuditor")
    APP_ENV     = os.getenv("APP_ENV",     "development")
    APP_VERSION = os.getenv("APP_VERSION", "1.0.0")
    DEBUG       = os.getenv("DEBUG", "true").lower() == "true"
    SECRET_KEY  = os.getenv("SECRET_KEY", "dev_secret_32chars_change_in_prod!")
    DATABASE_URL      = os.getenv("DATABASE_URL",
        "postgresql+asyncpg://intelliauditor:password@localhost:5432/intelliauditor")
    DATABASE_URL_SYNC = os.getenv("DATABASE_URL_SYNC",
        "postgresql://intelliauditor:password@localhost:5432/intelliauditor")
    DATABASE_POOL_SIZE    = int(os.getenv("DATABASE_POOL_SIZE",    "20"))
    DATABASE_MAX_OVERFLOW = int(os.getenv("DATABASE_MAX_OVERFLOW", "10"))
    DATABASE_ECHO         = os.getenv("DATABASE_ECHO", "false").lower() == "true"
    REDIS_URL                = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    GOOGLE_CLOUD_PROJECT     = os.getenv("GOOGLE_CLOUD_PROJECT", "")
    GCS_BUCKET_BILLS         = os.getenv("GCS_BUCKET_BILLS",   "ia-bills-dev")
    DOCUMENT_AI_PROCESSOR_ID = os.getenv("DOCUMENT_AI_PROCESSOR_ID", "")
    DOCUMENT_AI_LOCATION     = os.getenv("DOCUMENT_AI_LOCATION", "us")
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_MODEL   = os.getenv("OPENAI_MODEL",   "gpt-4o-mini")
    MAX_UPLOAD_SIZE_MB = int(os.getenv("MAX_UPLOAD_SIZE_MB", "20"))
    ALLOWED_MIME_TYPES = [
        "application/pdf","image/jpeg","image/png","image/webp","image/tiff"]
    CORS_ORIGINS = [
        "http://localhost:3000","http://localhost:5173","http://127.0.0.1:8080"]

    @property
    def max_upload_bytes(self): return self.MAX_UPLOAD_SIZE_MB * 1024 * 1024

    @property
    def is_production(self): return self.APP_ENV == "production"

    @property
    def mock_ocr(self): return not bool(self.DOCUMENT_AI_PROCESSOR_ID)

@lru_cache(maxsize=1)
def get_settings(): return Settings()

settings = get_settings()
