from dataclasses import dataclass
from backend.prompts.system import get_system_message
import backend.conversation.projection as projection
from backend.config import settings

from backend.models import ChatMessage


class ConversationManager:

    def __init__(self):
        self.conversations: dict[str, list[ChatMessage]] = {}
        self.policy = projection.HistoryPolicy(
            answer_turns=settings.answer_turns_projection,
            max_prompt_chars=settings.max_prompt_chars,
            max_total_tool_chars=settings.max_tool_chars_projection,
            fold_keep_recent_groups=settings.fold_keep_recent_groups,
            fold_tool_min_chars=settings.fold_tool_min_chars,
            fold_old_tool_messages=settings.fold_old_tool_messages,
        )

    def _get_or_create(self, conversation_id: str) -> list[ChatMessage]:
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = []
        return self.conversations[conversation_id]

    def get_message(self, conversation_id: str) -> list[ChatMessage]:
        return self.conversations.get(conversation_id, [])

    def add_message(self, conversation_id: str, message: ChatMessage) -> None:
        if conversation_id not in self.conversations:
            self.conversations[conversation_id] = [message]
        else:
            self.conversations[conversation_id].append(message)

    def clear(self, conversation_id: str) -> None:
        self.conversations.pop(conversation_id, None)

    def build_messages(self, conversation_id: str) -> list[ChatMessage]:
        system_message = get_system_message()
        messages = [system_message]
        working_messages = self.get_message(conversation_id)
        projected_messages = projection.build_message(
            messages=working_messages, policy=self.policy
        )
        if working_messages:
            messages.extend(projected_messages)
        return messages
