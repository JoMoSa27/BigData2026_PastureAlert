"""Send messages through the Telegram Bot API.

Setup (once):
1. In Telegram, talk to @BotFather, create a bot and copy its token.
2. Export it in your shell, never in the code:  export TELEGRAM_BOT_TOKEN="..."
3. Each farmer opens the bot and presses Start; their chat id is how we reach them.

API reference: https://core.telegram.org/bots/api#sendmessage
"""

from __future__ import annotations

import os

import requests

API = "https://api.telegram.org/bot{token}/sendMessage"


def send(chat_id: str | int, text: str, token: str | None = None, timeout: int = 20) -> dict:
    """Send one text message. Raises if the token is missing or Telegram answers an error."""
    token = token or os.environ.get("TELEGRAM_BOT_TOKEN")
    if not token:
        raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
    r = requests.post(API.format(token=token), json={"chat_id": chat_id, "text": text}, timeout=timeout)
    r.raise_for_status()
    return r.json()
