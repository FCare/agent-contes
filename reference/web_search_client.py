"""Client for agent-web-search's fixed service topic (not session-scoped —
any service can call it directly), mirroring agent-news's search_client.py."""

import logging
import os

import httpx
from nexus_client import NexusClient

logger = logging.getLogger(__name__)

MQTT_HOST = os.environ["MQTT_HOST"]
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
# Authentik OAuth (client credentials) — remplace l'ancienne clé API statique
# MQTT_SERVICE_API_KEY, rejetée par mosquitto-auth-authentik qui exige un vrai JWT
# Authentik (voir main.py::_new_nexus_client, même pattern).
AUTHENTIK_URL = os.environ.get("AUTHENTIK_URL", "https://sso.caronboulme.fr")
AUTHENTIK_CLIENT_ID = os.environ["AUTHENTIK_CLIENT_ID"]
AUTHENTIK_CLIENT_SECRET = os.environ["AUTHENTIK_CLIENT_SECRET"]

SERVICE_REQUEST_TOPIC = "service/search/request"
SEARCH_TIMEOUT = float(os.environ.get("WEB_SEARCH_TIMEOUT", "45"))

_nexus = None


async def _get_nexus() -> NexusClient:
    global _nexus
    if _nexus is None:
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.post(
                f"{AUTHENTIK_URL}/application/o/token/",
                data={
                    "grant_type": "client_credentials",
                    "client_id": AUTHENTIK_CLIENT_ID,
                    "client_secret": AUTHENTIK_CLIENT_SECRET,
                },
            )
            if resp.status_code != 200:
                logger.error(f"Échec obtention token OAuth: {resp.status_code} {resp.text}")
                raise RuntimeError("Cannot get OAuth token")
            access_token = resp.json()["access_token"]

        _nexus = await NexusClient.from_authentik_token(
            AUTHENTIK_URL, MQTT_HOST, access_token,
            AUTHENTIK_CLIENT_ID, AUTHENTIK_CLIENT_SECRET, MQTT_PORT,
        )
        _nexus.start_listening()
    return _nexus


async def search(query: str, categories: str = "general", detail_level: int = 2) -> dict:
    nexus = await _get_nexus()
    result = await nexus.request(
        SERVICE_REQUEST_TOPIC,
        {"query": query, "categories": categories, "n_results": 8, "detail_level": detail_level},
        timeout=SEARCH_TIMEOUT,
    )
    if result is None:
        logger.warning(f"web_search: timeout pour {query!r}")
        return {"report": "", "sources": []}
    return result
