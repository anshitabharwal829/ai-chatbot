"""Conversation memory: keeps the last few turns."""
from langchain_core.messages import AIMessage, HumanMessage

import config


class ChatMemory:
    def __init__(self, max_turns=config.HISTORY_TURNS):
        self.max_turns = max_turns
        self.messages = []

    def add(self, question, answer):
        self.messages += [HumanMessage(question), AIMessage(answer)]
        self.messages = self.messages[-2 * self.max_turns:]

    def clear(self):
        self.messages = []


def get_memory():
    return ChatMemory()
