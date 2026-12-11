"""Bot Telegram (L4.1, aiogram 3) relié à l'API FastAPI.

Commandes : /start /ask /analyze (photo + légende) /history /tickets /create_ticket /approve /cancel
Le bot ne détient aucun droit : il transmet l'identifiant Telegram avec son jeton de service, et
l'API associe ce compte à une identité MAINTiDOC autorisée (config/identities.yaml) puis vérifie
toutes les permissions côté serveur.

Usage : TELEGRAM_BOT_TOKEN=... uv run python -m maintidoc.bot.telegram_bot
"""

from __future__ import annotations

import asyncio
import io
import logging
import os

import httpx
from aiogram import Bot, Dispatcher, F
from aiogram.filters import Command, CommandObject, CommandStart
from aiogram.types import Message

from maintidoc.config import get_settings

log = logging.getLogger("maintidoc.bot")
dp = Dispatcher()
STATUS = {"answered": "✅", "needs_clarification": "❓", "insufficient_evidence": "⚠️", "refused": "⛔"}


def _headers(m: Message) -> dict:
    return {"X-Bot-Token": get_settings().bot_service_token.get_secret_value(), "X-Telegram-User-Id": str(m.from_user.id)}


async def _api(m: Message, method: str, path: str, **kw) -> dict | None:
    async with httpx.AsyncClient(base_url=get_settings().api_url, timeout=120) as c:
        r = await c.request(method, path, headers=_headers(m), **kw)
    if r.status_code >= 400:
        detail = r.json().get("detail") if r.headers.get("content-type", "").startswith("application/json") else r.text
        await m.answer(f"⛔ {detail}")
        return None
    return r.json()


def format_response(resp: dict) -> str:
    res = resp["result"]
    lines = [f"{STATUS.get(res['status'], '')} {res['answer']}"]
    if res.get("clarification_question"):
        lines.append(f"\n❓ {res['clarification_question']}")
    if res.get("citations"):
        lines.append("\n📚 Sources :")
        lines += [f"• {c['doc_id']} v{c.get('version') or '?'} p.{c['page']}{' ' + c['figure'] if c.get('figure') else ''}" for c in res["citations"]]
    if resp.get("ticket_draft") and resp.get("awaiting_approval"):
        d = resp["ticket_draft"]
        lines.append(f"\n📝 Brouillon {d['draft_id']} — {d['equipment_id']} — {d['title']}\n{d['description'][:600]}")
        lines.append(f"\nPour créer le ticket : /approve {d['draft_id']}\nPour abandonner : /cancel {d['draft_id']}")
    return "\n".join(lines)[:4000]


@dp.message(CommandStart())
async def start(m: Message):
    me = await _api(m, "GET", "/me")
    if me:
        await m.answer(f"Bonjour {me['display_name']} 👋\nMAINTiDOC répond à partir des documents auxquels vous avez accès.\n"
                       "/ask <question> · /analyze (envoyer une photo avec la légende) · /history <équipement> · /tickets <équipement>\n"
                       "/create_ticket <équipement> <description> · /approve <brouillon> · /cancel <brouillon>\n"
                       "⚠️ Le système ne pilote aucun équipement et ne remplace pas un technicien habilité.")
    else:
        await m.answer(f"Votre compte Telegram ({m.from_user.id}) n'est pas encore associé à une identité MAINTiDOC. Contactez l'administrateur.")


@dp.message(Command("ask"))
async def ask(m: Message, command: CommandObject):
    if not command.args:
        return await m.answer("Usage : /ask <question>")
    r = await _api(m, "POST", "/ask", json={"question": command.args})
    if r:
        await m.answer(format_response(r))


@dp.message(Command("analyze"))
async def analyze_help(m: Message):
    await m.answer("Envoyez une photo avec en légende : /analyze <votre question> (ex. /analyze que signifie ce défaut ?)")


@dp.message(F.photo)
async def analyze(m: Message, bot: Bot):
    caption = (m.caption or "").removeprefix("/analyze").strip() or "Que signifie ce défaut et que dois-je faire ?"
    buf = io.BytesIO()
    await bot.download(m.photo[-1], destination=buf)
    r = await _api(m, "POST", "/analyze", files={"file": ("photo.jpg", buf.getvalue(), "image/jpeg")}, data={"question": caption})
    if r:
        await m.answer(format_response(r))


@dp.message(Command("history"))
async def history(m: Message, command: CommandObject):
    if not command.args:
        return await m.answer("Usage : /history <équipement, ex. PC-200-001>")
    r = await _api(m, "GET", f"/equipment/{command.args.strip()}/history")
    if r:
        items = r["interventions"]
        await m.answer(f"🗂️ {r['equipment_id']} ({r['model']}) : {len(items)} intervention(s)\n" +
                       "\n".join(f"• {i['date']} {i['fault_code'] or ''} — {i['summary']}" for i in items))


@dp.message(Command("tickets"))
async def tickets(m: Message, command: CommandObject):
    if not command.args:
        return await m.answer("Usage : /tickets <équipement>")
    r = await _api(m, "GET", f"/equipment/{command.args.strip()}/tickets")
    if r:
        await m.answer(f"🎫 Tickets ouverts {r['equipment_id']} : {len(r['tickets'])}\n" + "\n".join(f"• {t['ticket_id']} — {t['title']}" for t in r["tickets"]))


@dp.message(Command("create_ticket"))
async def create_ticket(m: Message, command: CommandObject):
    parts = (command.args or "").split(maxsplit=1)
    if len(parts) < 2:
        return await m.answer("Usage : /create_ticket <équipement> <description>")
    r = await _api(m, "POST", "/tickets/draft", json={"equipment_id": parts[0], "question": parts[1]})
    if r:
        await m.answer(format_response(r))


@dp.message(Command("approve"))
async def approve(m: Message, command: CommandObject):
    if not command.args:
        return await m.answer("Usage : /approve <identifiant du brouillon>")
    r = await _api(m, "POST", f"/tickets/{command.args.strip()}/approve")
    if r:
        t = r.get("trace", [""])[-1]
        await m.answer(f"✅ {t}")


@dp.message(Command("cancel"))
async def cancel(m: Message, command: CommandObject):
    if not command.args:
        return await m.answer("Usage : /cancel <identifiant du brouillon>")
    if await _api(m, "POST", f"/tickets/{command.args.strip()}/cancel"):
        await m.answer("🗑️ Brouillon annulé, aucun ticket créé.")


async def main() -> None:
    logging.basicConfig(level=logging.INFO)
    token = os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN manquant (créer un bot avec @BotFather).")
    await dp.start_polling(Bot(token))


if __name__ == "__main__":
    asyncio.run(main())
