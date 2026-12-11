"""Bot Telegram : formatage des réponses et transmission de l'identité (sans réseau)."""

from __future__ import annotations

from types import SimpleNamespace


def test_format_response_with_draft(env):
    from maintidoc.bot.telegram_bot import format_response

    resp = {"result": {"status": "answered", "answer": "Regraisser le roulement.", "clarification_question": None,
                       "citations": [{"doc_id": "GD-PC-200", "version": "2.1", "page": 1, "figure": "Figure 1"}]},
            "ticket_draft": {"draft_id": "DR-1", "equipment_id": "PC-200-001", "title": "Défaut E-12", "description": "x" * 50},
            "awaiting_approval": True}
    txt = format_response(resp)
    assert "GD-PC-200 v2.1 p.1 Figure 1" in txt
    assert "/approve DR-1" in txt and "/cancel DR-1" in txt
    assert len(txt) <= 4000


def test_bot_headers_carry_only_service_token_and_telegram_id(env):
    from maintidoc.bot.telegram_bot import _headers

    h = _headers(SimpleNamespace(from_user=SimpleNamespace(id=1001)))
    assert h == {"X-Bot-Token": "test-bot-token", "X-Telegram-User-Id": "1001"}


def test_all_commands_registered(env):
    from maintidoc.bot import telegram_bot

    src = open(telegram_bot.__file__, encoding="utf-8").read()
    for cmd in ("CommandStart()", '"ask"', '"analyze"', '"history"', '"tickets"', '"create_ticket"', '"approve"', '"cancel"'):
        assert cmd in src
