import json, sys, logging
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="")
tenant_id_var:  ContextVar[str] = ContextVar("tenant_id",  default="")

class _L:
    def __init__(self, name): self.name = name
    def _emit(self, level, msg, **kw):
        d = {"lvl": level, "logger": self.name, "event": msg,
             "req": request_id_var.get(), **kw}
        print(json.dumps(d, default=str), flush=True)
    def info(self,    msg, **kw): self._emit("INFO",    msg, **kw)
    def debug(self,   msg, **kw): self._emit("DEBUG",   msg, **kw)
    def warning(self, msg, **kw): self._emit("WARNING", msg, **kw)
    def error(self,   msg, **kw): self._emit("ERROR",   msg, **kw)

def get_logger(name: str) -> "_L": return _L(name)

def setup_logging(debug: bool = False):
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(level=level, stream=sys.stdout)
    for noisy in ["uvicorn.access", "httpx", "httpcore"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)
