import time, uuid
from starlette.middleware.base import BaseHTTPMiddleware
from app.core.logging import request_id_var, get_logger
log = get_logger(__name__)

class RequestContextMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request, call_next):
        req_id = str(uuid.uuid4())[:8]
        request_id_var.set(req_id)
        start = time.perf_counter()
        response = await call_next(request)
        ms = int((time.perf_counter() - start) * 1000)
        response.headers["X-Request-Id"] = req_id
        log.info("http.req", method=request.method,
                 path=request.url.path, status=response.status_code, ms=ms)
        return response
