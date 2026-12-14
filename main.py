import asyncio
import logging
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from nexus_client import NexusClient

import contes_tools
import db
import playlist
import wiki_api
from reference import build_wiki as build_wiki_stage
from reference import pipeline as pipeline_stage
from reference import scan as scan_stage

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)

MQTT_HOST = os.environ["MQTT_HOST"]
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
# Authentik OAuth (client credentials) — remplace l'ancienne clé API statique
# MQTT_SERVICE_API_KEY, rejetée par mosquitto-auth-authentik qui exige un vrai JWT
# Authentik (voir _new_nexus_client ci-dessous, même pattern qu'agent-news/wiki-agent).
AUTHENTIK_URL = os.environ.get("AUTHENTIK_URL", "https://sso.caronboulme.fr")
AUTHENTIK_CLIENT_ID = os.environ["AUTHENTIK_CLIENT_ID"]
AUTHENTIK_CLIENT_SECRET = os.environ["AUTHENTIK_CLIENT_SECRET"]
CONTES_ROOT = Path(os.environ.get("CONTES_ROOT", "/contes"))


async def _new_nexus_client() -> NexusClient:
    """Obtient un token OAuth Client Credentials via Authentik et construit un
    NexusClient authentifié — mosquitto-auth-authentik valide le mot de passe MQTT
    comme un JWT Authentik, un token frais est donc nécessaire à chaque connexion."""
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

    return await NexusClient.from_authentik_token(
        AUTHENTIK_URL, MQTT_HOST, access_token,
        AUTHENTIK_CLIENT_ID, AUTHENTIK_CLIENT_SECRET, MQTT_PORT,
    )

AGENT_NAME = "contes"
_subscribed_sessions: set[str] = set()
DAILY_ORPHAN_CHECK_HOUR = int(os.environ.get("DAILY_ORPHAN_CHECK_HOUR", "4"))  # heure locale Europe/Paris

app = FastAPI(title="contes-agent")
app.include_router(wiki_api.router)
if build_wiki_stage.WIKI_SITE_DIR.is_dir():
    # Monté seulement si le site a déjà été généré au moins une fois (sinon
    # StaticFiles refuse de démarrer, faisant planter tout l'agent au boot) —
    # voir build_wiki_stage.run(), appelé chaque nuit par _daily_catalog_sync_loop
    # ou manuellement via `python -m reference.pipeline --stage build_wiki`.
    app.mount("/wiki", StaticFiles(directory=build_wiki_stage.WIKI_SITE_DIR, html=True), name="wiki")
else:
    logger.warning(
        f"Wiki pas encore généré ({build_wiki_stage.WIKI_SITE_DIR} introuvable) — "
        "/wiki indisponible tant que build_wiki n'a pas tourné au moins une fois"
    )


async def _daily_catalog_sync_loop() -> None:
    """Chaque jour vers DAILY_ORPHAN_CHECK_HOUR (heure de Paris), synchronise le catalogue
    avec le disque dans les deux sens :
    - nouveaux contes : pipeline complet (scan, durée, transcription, découpage,
      identification des locuteurs, résumé, embeddings) sur tout ce qui n'a pas encore
      été traité — only_new=True pour ne pas retraiter ce qui l'est déjà ;
    - contes supprimés : marqués 'missing' (voir reference.scan.mark_missing), pour
      qu'ils disparaissent des recherches sans perdre leurs données si le disque
      réapparaît (ex: point de montage temporairement indisponible)."""
    tz = ZoneInfo("Europe/Paris")
    while True:
        now = datetime.now(tz)
        next_run = now.replace(hour=DAILY_ORPHAN_CHECK_HOUR, minute=0, second=0, microsecond=0)
        if next_run <= now:
            next_run += timedelta(days=1)
        await asyncio.sleep((next_run - now).total_seconds())
        logger.info("Synchronisation quotidienne du catalogue de contes...")
        try:
            await pipeline_stage.run(stage="all", only_new=True, story_id=None, limit=None)
            logger.info("Traitement des nouveaux contes terminé")
        except Exception as e:
            logger.error(f"Traitement des nouveaux contes échoué: {e}")
        try:
            result = await scan_stage.mark_missing()
            logger.info(f"Vérification orphelins terminée: {result}")
        except Exception as e:
            logger.error(f"Vérification orphelins échouée: {e}")
        try:
            result = await build_wiki_stage.run()
            logger.info(f"Régénération du wiki terminée: {result}")
        except Exception as e:
            # Un échec de génération du wiki ne doit jamais faire échouer la synchro
            # du catalogue elle-même (résultat déjà acquis avant ce bloc) — le wiki
            # reste simplement à sa dernière version générée avec succès.
            logger.error(f"Régénération du wiki échouée: {e}")


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.get("/")
async def root():
    # Le site généré vit sous /wiki (voir le mount StaticFiles ci-dessus) — sans
    # cette redirection, contes.caronboulme.fr/ (ce que tape naturellement un
    # utilisateur) renvoie 404, seul /wiki/ répond.
    return RedirectResponse(url="/wiki/")


_MEDIA_TYPES = {".mp3": "audio/mpeg", ".ogg": "audio/ogg"}


@app.get("/stream/{track_id:int}")
async def stream_track(track_id: int):
    # Le convertisseur ":int" explicite (syntaxe Starlette, pas seulement
    # l'annotation Python) est nécessaire pour que /stream/{slug} ci-dessous
    # reçoive bien les requêtes dont le segment n'est PAS un entier — sans lui,
    # Starlette matche cette route pour tout segment (conversion en int tentée
    # ensuite par FastAPI/Pydantic) et renvoie 422 au lieu d'essayer la route
    # suivante. Route inchangée par ailleurs, utilisée telle quelle côté MQTT
    # (contes_tools.get_playlist génère /stream/{id}).
    track = await db.get_track(track_id)
    if not track:
        raise HTTPException(404, "Piste introuvable")
    abs_path = CONTES_ROOT / track["file_path"]
    if not abs_path.is_file():
        raise HTTPException(404, "Fichier introuvable sur disque")
    media_type = _MEDIA_TYPES.get(abs_path.suffix.lower(), "application/octet-stream")
    return FileResponse(abs_path, media_type=media_type)


@app.get("/stream/{slug}")
async def stream_by_slug(slug: str):
    """URL de streaming expressive (titre de l'histoire, voir
    reference/build_wiki.py::_track_stream_url/parse_stream_slug), ex:
    /stream/palomita-13 ou /stream/alice-au-pays-des-merveilles-4-piste-2 —
    seule /stream/{track_id:int} ci-dessus reste utilisée côté MQTT."""
    parsed = build_wiki_stage.parse_stream_slug(slug)
    if not parsed:
        raise HTTPException(404, "Piste introuvable")
    story_id, piste = parsed
    tracks = await db.get_tracks_for_story(story_id)
    track = next((t for t in tracks if t["order_index"] == piste - 1), None)
    if not track:
        raise HTTPException(404, "Piste introuvable")
    return await stream_track(track["id"])


@app.get("/playlist/{story_id}")
async def debug_playlist(story_id: int, request: Request, at: float = 0):
    """Debug route exercising playlist.py directly, outside the MQTT flow."""
    story = await db.get_story(story_id)
    if not story:
        raise HTTPException(404, "Histoire introuvable")
    tracks = await db.get_tracks_for_story(story_id)
    if not tracks:
        raise HTTPException(404, "Aucune piste pour cette histoire")

    start_index, start_offset = playlist._resolve(tracks, at)
    base = str(request.base_url)
    return {
        "story_id": story_id,
        "title": story["title"],
        "tracks": [
            {"order_index": t["order_index"], "url": f"{base}stream/{t['id']}",
             "duration_seconds": t["duration_seconds"]}
            for t in tracks
        ],
        "start_index": start_index,
        "start_offset_seconds": start_offset,
    }


# ---------------------------------------------------------------------------
# MQTT agent
# ---------------------------------------------------------------------------

# Seule opération d'ÉCRITURE parmi les anciens handlers MQTT de contes-agent — tout le
# reste (search_contes/list_stories/list_themes/story_details/get_playlist) est repris
# par wiki-agent, qui consulte le wiki publié plutôt que la base interne (voir
# agents/wiki-agent). save_bookmark reste ici car c'est une mutation d'état (position
# de lecture utilisateur), impossible à satisfaire depuis un agent qui ne fait que lire
# du contenu publié. Topic distinct de contes/request (repris par wiki-agent) pour
# éviter toute ambiguïté de routage côté Joshua/Panoramix.
_REQUEST_DESCRIPTION = (
    "Sauvegarde la position de lecture courante dans un conte (reprendre plus tard où "
    "on s'était arrêté). Pas pour chercher/lister/décrire une histoire — voir le wiki "
    "des contes pour ça. Champs : story_id, position_seconds (les deux requis)."
)

_RESULT_DESCRIPTION = "{ok: true} si la position a bien été sauvegardée."

_REQUEST_FORMAT = {
    "type": "save_bookmark",
    "story_id": "requis",
    "position_seconds": "requis",
}


# Lecture d'un conte (backend full duplex, outil contes_ecouter) : les liens d'écoute d'un
# conte en données (pas dans un texte rédigé par wiki-agent, où le lien n'apparaissait
# que par hasard). La recherche est celle du catalogue (_search_stories : auteur,
# sémantique, lexical, thème) ; le meilleur conte est lancé tout de suite sur l'appareil
# par le champ « a_lancer » (comme maestro_jouer), les autres sont donnés pour corriger.
_ECOUTER_DESCRIPTION = (
    "Fait écouter un conte : le cherche dans la bibliothèque de contes par son titre "
    "(ou son sujet) et le lance sur l'appareil de l'utilisateur. Renvoie le conte lancé "
    "et d'autres candidats, chacun avec ses pistes (liens d'écoute) : si le conte lancé "
    "n'est pas le bon, lance le bon candidat avec jouer_conte et ses pistes recopiées "
    "telles quelles. Champ : titre (requis)."
)
_ECOUTER_FORMAT = {"titre": "requis"}
ECOUTER_CANDIDATS = 3


async def ecouter_conte(args: dict) -> dict:
    titre = str(args.get("titre") or args.get("query") or "").strip()
    if not titre:
        return {"erreur": "titre requis"}
    found = await contes_tools._search_stories(titre, ECOUTER_CANDIDATS, None, None)
    contes = []
    for r in found:
        story = await db.get_story(r["story_id"])
        tracks = await db.get_tracks_for_story(r["story_id"]) if story else []
        if not tracks:
            continue
        multi = len(tracks) > 1
        contes.append({
            "titre": story["title"],
            "narrateur": r.get("narrator"),
            "auteur": r.get("literary_author"),
            "duree_min": round((story.get("total_duration_seconds") or 0) / 60) or None,
            # Mêmes liens que les pages du wiki (build_wiki._track_stream_url, résolus par
            # /stream/{slug}), mais en chemin : le frontend les rejoue sous sa propre origine
            # (/conte/<slug>), et le backend ne remplace pas un chemin par un id court
            # (brain_tools._alleger ne le fait que pour http(s)://).
            "pistes": [build_wiki_stage._track_stream_url(story["title"], story["id"], t["order_index"], multi)
                       [len(build_wiki_stage.WIKI_PUBLIC_BASE_URL):] for t in tracks],
        })
    if not contes:
        return {"statut": "introuvable", "titre_demande": titre}
    best = contes[0]
    return {
        "statut": "trouve",
        "conte": best,
        "autres_candidats": contes[1:],
        "a_lancer": {"outil": "jouer_conte",
                     "arguments": {"titre": best["titre"], "url": best["pistes"][0], "pistes": best["pistes"]}},
    }


async def on_user_connected(topic: str, payload) -> None:
    if not isinstance(payload, dict):
        return

    username = payload.get("username")
    authenticated = payload.get("authenticated")
    session_id = payload.get("session_id")
    private_topics = payload.get("private_topics", [])

    if not username or not authenticated or not session_id:
        return

    agent_topics_topic = None
    for entry in private_topics:
        for t in entry.get("topics", []):
            if t["topic"].endswith("/agent_topics"):
                agent_topics_topic = t["topic"]
                break

    if not agent_topics_topic:
        logger.warning(f"[{username}] agent_topics introuvable, skip")
        return

    # Topic distinct de contes/request (repris par wiki-agent, voir plus haut) — et
    # "agent" distinct de AGENT_NAME dans le manifeste, par prudence : deux process
    # publiant chacun une entrée "agent": "contes" sur le même agent_topics_topic
    # pourraient se marcher dessus selon la logique de fusion côté Joshua/Panoramix,
    # jamais vérifiée précisément. Le chemin de topic (déjà distinct) suffit de toute
    # façon à router correctement, ce préfixe n'est qu'une sécurité supplémentaire.
    request_topic = f"users/{username}/{session_id}/contes/bookmark"
    result_topic = f"users/{username}/{session_id}/contes/bookmark_result"

    nexus = await _new_nexus_client()

    await nexus.publish(agent_topics_topic, [{
        "agent": "contes-bookmark",
        "topics": [
            {
                "topic": request_topic,
                "description": _REQUEST_DESCRIPTION,
                "access": "write",
                "response_topic": result_topic,
                "format": _REQUEST_FORMAT,
            },
            {
                "topic": result_topic,
                "description": _RESULT_DESCRIPTION,
                "access": "read",
                "format": {"ok": "bool"},
            },
        ],
    }])
    ecouter_topic = f"users/{username}/{session_id}/contes/ecouter"
    ecouter_result_topic = f"users/{username}/{session_id}/contes/ecouter_result"
    await nexus.publish(agent_topics_topic, [{
        "agent": "contes-ecouter",
        "topics": [
            {
                "topic": ecouter_topic,
                "description": _ECOUTER_DESCRIPTION,
                "access": "write",
                "response_topic": ecouter_result_topic,
                "format": _ECOUTER_FORMAT,
            },
            {
                "topic": ecouter_result_topic,
                "description": "Le conte lancé (titre, pistes), d'autres candidats, ou statut introuvable.",
                "access": "read",
                "format": {"statut": "str"},
            },
        ],
    }])
    logger.info(f"[{username}/{session_id}] Topics contes/bookmark et contes/ecouter déclarés")

    if session_id in _subscribed_sessions:
        return
    _subscribed_sessions.add(session_id)

    async def on_bookmark_request(t: str, p) -> None:
        if not isinstance(p, dict):
            logger.warning(f"[{username}] Requête bookmark ignorée: payload non-dict: {p!r}")
            await nexus.publish(result_topic, {"error": "invalid request payload: expected a JSON object"})
            return
        reply_to = p.get("reply_to", result_topic)
        try:
            logger.info(f"[{username}] Requête bookmark: {p}")
            result = await contes_tools.dispatch("save_bookmark", p)
            await nexus.publish(reply_to, result)
            logger.info(f"[{username}] Réponse bookmark publiée sur {reply_to}")
        except Exception as e:
            # nexus_client._on_message dispatche les callbacks coroutine via
            # asyncio.run_coroutine_threadsafe sans jamais attendre/vérifier le résultat :
            # toute exception non catchée ici serait silencieusement avalée, laissant
            # l'appelant (LLM côté panoramix/joshua) bloqué indéfiniment sur reply_to.
            logger.error(f"[{username}] on_bookmark_request a échoué: {e}")
            await nexus.publish(reply_to, {"error": f"internal error: {e}"})

    async def on_ecouter_request(t: str, p) -> None:
        reply_to = p.get("reply_to", ecouter_result_topic) if isinstance(p, dict) else ecouter_result_topic
        try:
            logger.info(f"[{username}] Requête écouter: {p}")
            result = await ecouter_conte(p if isinstance(p, dict) else {})
            await nexus.publish(reply_to, result)
        except Exception as e:
            # Même raison que pour on_bookmark_request : une exception avalée laisserait l'appelant attendre.
            logger.error(f"[{username}] on_ecouter_request a échoué: {e}")
            await nexus.publish(reply_to, {"erreur": f"internal error: {e}"})

    nexus.subscribe(request_topic, on_bookmark_request)
    nexus.subscribe(ecouter_topic, on_ecouter_request)
    nexus.start_listening()
    logger.info(f"[{username}/{session_id}] Abonné à {request_topic}")


# Description exposée sur common/wiki_registry/contes (retain=True) pour que wiki-agent sache
# quoi/où chercher — voir agents/wiki-agent. contes-agent ne répond plus lui-même aux
# requêtes de recherche/consultation MQTT de Joshua/Panoramix (uniquement construire/
# maintenir le wiki + sauvegarder les positions de lecture, voir contes/bookmark
# ci-dessus) ; wiki-agent est désormais le point de contact pour tout le reste, en
# consultant ce wiki publié plutôt que la base de données interne.
WIKI_REGISTRY_DESCRIPTION = (
    "Histoires et contes audio pour enfants : résumés, personnages, voix, thèmes, "
    "âges recommandés, liens d'écoute."
)

# Décrit comment explorer le wiki par simple fetch d'URL (JSON), sans recherche
# sémantique — même mécanisme que agent-news (voir main.py::WIKI_REGISTRY_STRUCTURE
# là-bas). Générique par construction, ne mentionne aucun champ ni nom de fichier
# spécifique à "contes" dans le code de wiki-agent, qui suit juste les URLs fournies.
WIKI_REGISTRY_STRUCTURE = (
    "Pour explorer le wiki sans recherche sémantique : {base_url}/wiki/index.json "
    "liste les sections disponibles, chacune avec sa propre description et son "
    "propre index JSON (champ 'index') listant ses entrées ; chaque entrée a un "
    "champ 'page' (URL à lire pour son contenu). Récupère n'importe laquelle de "
    "ces URLs (JSON ou page) avec le même outil de lecture de page."
)


async def main() -> None:
    await db.init_db()
    asyncio.create_task(_daily_catalog_sync_loop())

    nexus = await _new_nexus_client()
    nexus.subscribe("common/user_connected", on_user_connected)
    nexus.start_listening()
    # Interface HTTP directe pour le backend full duplex (sans Nexus), voir direct_http.py
    import direct_http
    asyncio.create_task(direct_http.serve(__import__("sys").modules[__name__], "_new_nexus_client", on_user_connected))

    # Adresse interne du réseau Docker "ansible" (pas le domaine public
    # contes.caronboulme.fr) : ce dernier passe par Traefik + middleware
    # vk-hybrid, qui rejette (401) les appels d'un service interne sans cookie/
    # API key VK — inutile ici, wiki-agent et contes-agent sont sur le même
    # réseau de confiance.
    contes_base_url = "http://contes-agent:8000"
    await nexus.publish(f"common/wiki_registry/{AGENT_NAME}", {
        "agent": AGENT_NAME,
        "base_url": contes_base_url,
        "search_path": "/api/wiki/search",
        "description": WIKI_REGISTRY_DESCRIPTION,
        "structure": WIKI_REGISTRY_STRUCTURE.format(base_url=contes_base_url),
    }, retain=True)
    logger.info(f"Enregistrement common/wiki_registry/{AGENT_NAME} publié (retain)")

    logger.info("Agent contes démarré")

    config = uvicorn.Config(app, host="0.0.0.0", port=8000, log_level="warning")
    server = uvicorn.Server(config)
    await server.serve()


if __name__ == "__main__":
    asyncio.run(main())
