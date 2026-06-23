import logging

logger = logging.getLogger(__name__)


class DingTalkStreamClient:
    def __init__(self, app_key, app_secret, on_message):
        self.app_key = app_key
        self.app_secret = app_secret
        self.on_message = on_message
        self._client = None

    async def start(self):
        try:
            from dingtalk_stream import DingTalkStreamClient as _C
            cred = _C.Credential(self.app_key, self.app_secret)
            self._client = _C(cred)
            self._client.register_callback_handler(_C.chatbot.ChatbotMessage.topic(), self.on_message)
            await self._client.start()
        except Exception as e:
            logger.error("dingtalk stream start failed: %s", e)
            raise

    async def reply(self, conversation_id, text):
        # 简化：由 on_message 中的 ChatbotMessage 回调 reply
        pass
