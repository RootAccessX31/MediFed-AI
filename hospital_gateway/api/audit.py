
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def create_audit_logger(hospital_id: str, model_dir: Path):
    """
    Creates a separate audit log for each hospital.
    Does not record API keys or request contents.
    """

    log_dir = model_dir.parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    log_file = log_dir / "api_audit.log"

    logger = logging.getLogger(f"medifed.audit.{hospital_id}")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        handler = RotatingFileHandler(
            log_file,
            maxBytes=5 * 1024 * 1024,
            backupCount=5,
            encoding="utf-8",
        )

        formatter = logging.Formatter(
            "%(asctime)s | %(message)s"
        )

        handler.setFormatter(formatter)
        logger.addHandler(handler)

    return logger


def record_api_access(
    logger,
    hospital_id: str,
    method: str,
    endpoint: str,
    status_code: int,
    duration_ms: float,
):
    """
    Records safe API access metadata only.
    """

    logger.info(
        "hospital=%s | method=%s | endpoint=%s | "
        "status=%s | duration_ms=%.2f",
        hospital_id,
        method,
        endpoint,
        status_code,
        duration_ms,
    )
