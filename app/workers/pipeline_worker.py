"""Celery worker for async pipeline processing."""
import asyncio

try:
    from celery import Celery
    from app.core.config import settings
    celery_app = Celery("intelliauditor",
        broker=settings.REDIS_URL, backend=settings.REDIS_URL,
        include=["app.workers.pipeline_worker"])
    celery_app.conf.update(
        task_serializer="json", result_serializer="json",
        accept_content=["json"], timezone="Asia/Karachi",
        task_acks_late=True, worker_prefetch_multiplier=1,
    )
except Exception:
    celery_app = None

def _run(coro):
    loop = asyncio.new_event_loop()
    try: return loop.run_until_complete(coro)
    finally: loop.close()

if celery_app:
    @celery_app.task(name="tasks.run_pipeline", bind=True, max_retries=3)
    def run_pipeline_task(self, bill_id: str, gcs_path: str, mime_type: str):
        return _run(_async_pipeline(bill_id, gcs_path, mime_type))
else:
    class _Stub:
        def delay(self, **kw): raise RuntimeError("Celery not configured")
    class _M:
        run_pipeline_task = _Stub()
    run_pipeline_task = _Stub()

async def _async_pipeline(bill_id, gcs_path, mime_type):
    from app.core.redis import set_bill_status, cache_set
    from app.storage.gcs import download_file
    from app.ocr.ocr_service import OCRService
    from app.parsers.ke_parser import KEParser
    import time

    await set_bill_status(bill_id, "ocr_processing")
    t0 = time.monotonic()

    file_bytes = await download_file(gcs_path)
    svc = OCRService()
    ocr = await svc.process(file_bytes, mime_type, bill_id=bill_id, save_to_gcs=True)

    await set_bill_status(bill_id, "parsing", {
        "ocr_engine": ocr.engine, "ocr_confidence": ocr.confidence})

    parser = KEParser()
    result = parser.parse(ocr.text)

    from app.api.v1.pipeline import _build_response
    response = _build_response(
        bill_id=bill_id, parse_result=result,
        ocr_confidence=ocr.confidence, ocr_engine=ocr.engine,
        ocr_pages=ocr.pages, ocr_ms=ocr.processing_ms,
        include_ocr=False, ocr_text=ocr.text,
        form_fields=ocr.form_fields, tables=ocr.tables,
        total_ms=int((time.monotonic()-t0)*1000),
    )

    await cache_set(f"pipeline_result:{bill_id}", response.model_dump(mode="json"), ttl=3600)
    await set_bill_status(bill_id, "done", {
        "ocr_engine": ocr.engine, "ocr_confidence": ocr.confidence,
        "extraction_rate": result.bill.extraction_rate})
    return {"bill_id": bill_id, "status": "done"}
