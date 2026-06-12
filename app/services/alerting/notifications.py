import httpx
import os
import asyncio
from loguru import logger
import threading
from abc import ABC, abstractmethod

class BaseNotifier(ABC):
    @abstractmethod
    async def notify(self, message: str, image_path: str = None):
        pass

class TelegramNotifier(BaseNotifier):
    """
    Sends alerts to a specific Telegram Chat via a Telegram Bot.
    Uses httpx for non-blocking asynchronous requests.
    """
    def __init__(self, bot_token: str = None, chat_id: str = None):
        self.bot_token = bot_token or os.getenv("TELEGRAM_BOT_TOKEN")
        self.chat_id = chat_id or os.getenv("TELEGRAM_CHAT_ID")
        
        if not self.bot_token or not self.chat_id:
            logger.warning("Telegram Bot Token or Chat ID not found in environment. Telegram alerts are disabled.")
            
        self.api_url = f"https://api.telegram.org/bot{self.bot_token}"

    async def notify(self, message: str, image_path: str = None):
        if not self.bot_token or not self.chat_id:
            return

        try:
            async with httpx.AsyncClient() as client:
                if image_path and os.path.exists(image_path):
                    with open(image_path, "rb") as photo:
                        files = {"photo": photo}
                        data = {"chat_id": self.chat_id, "caption": message}
                        response = await client.post(f"{self.api_url}/sendPhoto", data=data, files=files)
                else:
                    data = {"chat_id": self.chat_id, "text": message}
                    response = await client.post(f"{self.api_url}/sendMessage", json=data)
                
                if response.status_code != 200:
                    logger.error(f"Failed to send Telegram alert: {response.text}")
                else:
                    logger.debug("Telegram alert sent successfully.")
        except Exception as e:
            logger.error(f"Error during Telegram notification: {e}")

class SoundNotifier(BaseNotifier):
    """
    Plays a local sound file when an alert is triggered.
    Uses a background thread to prevent blocking the async event loop.
    """
    def __init__(self, sound_file: str = "alert.mp3"):
        self.sound_file = sound_file
        if not os.path.exists(self.sound_file):
            logger.warning(f"Sound file '{self.sound_file}' not found. Audio alerts will be silent.")
            
    def _play_sound(self):
        try:
            from playsound import playsound
            if os.path.exists(self.sound_file):
                playsound(self.sound_file)
        except Exception as e:
            logger.error(f"Failed to play sound alert: {e}")

    async def notify(self, message: str, image_path: str = None):
        # Fire and forget sound playback in a separate thread
        thread = threading.Thread(target=self._play_sound, daemon=True)
        thread.start()
