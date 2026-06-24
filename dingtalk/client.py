import logging

logger = logging.getLogger(__name__)


def _build_handler_cls():
    """Build a ChatbotHandler subclass bridging SDK callbacks to on_message.

    Imported lazily so this module loads even when dingtalk-stream is not
    installed (unit tests inject the class via this factory).
    """
    from dingtalk_stream import AckMessage, ChatbotHandler, ChatbotMessage

    class _ChatbotHandler(ChatbotHandler):
        """Routes SDK chatbot callbacks to an async ``on_message(ChatbotMessage)``.

        Subclasses ChatbotHandler so the SDK's ``pre_start`` (no-op),
        ``raw_process`` (acks our process() result) and ``reply_text``
        (session_webhook POST) are all inherited unchanged.
        """

        TOPIC = ChatbotMessage.TOPIC

        def __init__(self, on_message):
            super().__init__()
            self.on_message = on_message

        async def process(self, callback_message):
            try:
                incoming = ChatbotMessage.from_dict(callback_message.data)
            except Exception as e:
                self.logger.error("failed to parse chatbot message: %s", e)
                return AckMessage.STATUS_OK, "ok"
            try:
                await self.on_message(incoming)
            except Exception as e:
                self.logger.exception("on_message handler raised: %s", e)
            return AckMessage.STATUS_OK, "ok"

    return _ChatbotHandler


class DingTalkStreamClient:
    """Wrapper around the installed dingtalk-stream SDK.

    Args:
        app_key: DingTalk app client_id.
        app_secret: DingTalk app client_secret.
        on_message: async callback invoked with the SDK's ChatbotMessage object.
    """

    def __init__(self, app_key, app_secret, on_message):
        self.app_key = app_key
        self.app_secret = app_secret
        self.on_message = on_message
        self._client = None
        self._handler = None

    def _build_handler(self):
        return _build_handler_cls()(self.on_message)

    async def start(self):
        try:
            from dingtalk_stream import (
                ChatbotMessage,
                Credential,
                DingTalkStreamClient as _SDKClient,
            )
        except Exception as e:
            logger.error("dingtalk-stream SDK import failed: %s", e)
            raise

        cred = Credential(self.app_key, self.app_secret)
        self._client = _SDKClient(cred)
        self._handler = self._build_handler()
        # register_callback_handler sets handler.dingtalk_client = self._client,
        # which ChatbotHandler.reply_text uses for session_webhook replies.
        self._client.register_callback_handler(ChatbotMessage.TOPIC, self._handler)
        await self._client.start()

    def reply(self, incoming_message, text):
        """Reply to a chatbot message using the SDK's session_webhook mechanism."""
        try:
            self._handler.reply_text(text, incoming_message)
        except Exception as e:
            logger.error("dingtalk reply failed: %s", e)
