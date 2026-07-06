"""Optional cloud reporting to the FallWatch platform.

Disabled unless the FALLWATCH_API_URL environment variable is set, so the
standalone demo behaves exactly as before. When enabled, detected falls are
POSTed to the platform API from a background thread - the video loop never
waits on the network. Only event metadata leaves this machine; video does not.

Usage:
    FALLWATCH_API_URL=http://<server>:8000 python -m src.run_realtime

Set FALLWATCH_API_KEY as well when the platform enforces write
authentication.

NOTE: a copy of this client lives in the platform repo as
detection/api_client.py - keep the two in sync when changing the payload or
authentication.
"""
import logging
import os
import threading
import time

import requests

API_URL = os.environ.get("FALLWATCH_API_URL")
API_KEY = os.environ.get("FALLWATCH_API_KEY")
DEVICE_ID = int(os.environ.get("FALLWATCH_DEVICE_ID", "1"))
PERSON_ID = int(os.environ.get("FALLWATCH_PERSON_ID", "1"))

MAX_RETRIES = 3
logger = logging.getLogger("fallwatch.client")


def enabled() -> bool:
    return API_URL is not None


def _post_event(confidence: float) -> None:
    payload = {
        "device_id": DEVICE_ID,
        "person_id": PERSON_ID,
        "event_type": "fall",
        "confidence": round(confidence, 3),
    }
    headers = {"X-API-Key": API_KEY} if API_KEY else {}
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.post(f"{API_URL}/api/v1/events", json=payload,
                                 headers=headers, timeout=5)
            resp.raise_for_status()
            logger.info("fall reported to FallWatch: event id=%s",
                        resp.json()["id"])
            return
        except requests.RequestException as exc:
            wait = 2 ** attempt
            logger.warning("event POST failed (%s), retry in %ss", exc, wait)
            time.sleep(wait)
    logger.error("event POST failed after %s attempts", MAX_RETRIES)


def report_fall(confidence: float) -> None:
    """Fire-and-forget: report from a daemon thread so the caller (the
    realtime video loop) is never blocked by network latency or retries."""
    if not enabled():
        return
    threading.Thread(target=_post_event, args=(confidence,),
                     daemon=True).start()
