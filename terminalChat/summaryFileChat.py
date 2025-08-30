import os
import json
import logging
from langchain_community.chat_message_histories import FileChatMessageHistory
from langchain.schema import AIMessage
from langchain_openai import ChatOpenAI

# --- Logging setup ---
logger = logging.getLogger("custom_logger")
logger.setLevel(logging.DEBUG)
logger.propagate = False

if not logger.hasHandlers():
    handler = logging.FileHandler("summarizer.log", mode="a", encoding="utf-8")
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    handler.setFormatter(formatter)
    logger.addHandler(handler)
# ---------------------


class SummarizingFileChatMessageHistory(FileChatMessageHistory):
    def __init__(self, file_path: str, llm=None, max_messages: int = 5, keep_last: int = 2):
        if not os.path.exists(file_path) or os.path.getsize(file_path) == 0:
            with open(file_path, "w", encoding="utf-8") as f:
                json.dump([], f)

        super().__init__(file_path=file_path)
        self.llm = llm or ChatOpenAI(model="gpt-4o-mini", temperature=0)
        self.max_messages = max_messages
        self.keep_last = keep_last

    def add_message(self, message):
        """Override to add message + trigger summarization."""
        super().add_message(message)

        logger.debug(f"New message added: {message}")
        logger.debug(f"Total messages in history: {len(self.messages)}")

        if len(self.messages) > self.max_messages:
            logger.info("Message limit exceeded — starting summarization.")
            self._summarize_old_messages()

    def _summarize_old_messages(self):
        old_messages = self.messages[:-self.keep_last]
        recent_messages = self.messages[-self.keep_last:]

        conversation_text = "\n".join(
            [f"{msg.type.upper()}: {msg.content}" for msg in old_messages]
        )

        logger.debug("Conversation to summarize:\n" + conversation_text)

        summary_response = self.llm.invoke(
            f"Summarize the following conversation in a concise way:\n\n{conversation_text}"
        )

        logger.info(f"Summary generated: {summary_response.content}")

        # Clear existing messages
        self.clear()

        # Add the summary message
        self.add_message(AIMessage(content=f"[Summary]: {summary_response.content}"))

        # Add back recent messages
        for msg in recent_messages:
            self.add_message(msg)

        logger.debug(f"Messages after summarization: {self.messages}")

