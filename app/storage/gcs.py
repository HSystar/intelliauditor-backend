import asyncio
from pathlib import Path
from app.core.config import settings
from app.core.logging import get_logger
log = get_logger(__name__)
_LOCAL = Path("./local_uploads")

def _use_local(): return not settings.GOOGLE_CLOUD_PROJECT

async def upload_bill_file(bill_id, tenant_id, filename, content, mime_type):
    from datetime import datetime
    now = datetime.utcnow()
    ext = _ext(filename, mime_type)
    path = f"bills/{tenant_id}/{now.year}/{now.month:02d}/{bill_id}/original{ext}"
    if _use_local(): return await _lw(path, content)
    return await asyncio.get_event_loop().run_in_executor(None, _gu, path, content, mime_type)

async def upload_text(path, text):
    content = text.encode("utf-8")
    if _use_local(): return await _lw(path, content)
    return await asyncio.get_event_loop().run_in_executor(None, _gu, path, content, "text/plain")

async def download_file(path):
    if _use_local() or path.startswith("./") or path.startswith("/"):
        p = Path(path)
        if not p.exists(): p = _LOCAL / path
        return p.read_bytes() if p.exists() else b""
    return await asyncio.get_event_loop().run_in_executor(None, _gd, path)

async def _lw(path, content):
    p = _LOCAL / path; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(content); return str(p)

def _gu(path, content, mime):
    from google.cloud import storage
    client = storage.Client(project=settings.GOOGLE_CLOUD_PROJECT)
    b = client.bucket(settings.GCS_BUCKET_BILLS).blob(path)
    b.upload_from_string(content, content_type=mime); return path

def _gd(path):
    from google.cloud import storage
    client = storage.Client(project=settings.GOOGLE_CLOUD_PROJECT)
    return client.bucket(settings.GCS_BUCKET_BILLS).blob(path).download_as_bytes()

def _ext(fn, mime):
    if fn and "." in fn: return "." + fn.rsplit(".", 1)[-1].lower()
    return {"application/pdf":".pdf","image/jpeg":".jpg","image/png":".png",
            "image/webp":".webp","image/tiff":".tiff"}.get(mime, ".bin")
