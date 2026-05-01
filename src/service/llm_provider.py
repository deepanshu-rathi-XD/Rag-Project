from typing import Any, Dict
from langchain_openai import ChatOpenAI
from langchain_core.language_models.chat_models import BaseChatModel
from src.config.session_config import SessionConfig

class LLMProvider:
    def __init__(self, config: SessionConfig):
        self.config = config

    def get_llm(self) -> BaseChatModel:
        try:
            return ChatOpenAI(model=self.config.llm, temperature=self.config.temperature, streaming=True)
        except Exception as e:
            print(f"Error occurred while initializing LLM: {e}")
            return ChatOpenAI(model="gpt-3.5-turbo", temperature=self.config.temperature, streaming=True)

    def generate(self, prompt: str) -> str:
        llm = self.get_llm()
        return llm.invoke(prompt).content

    async def agenerate(self, prompt: str) -> str:
        llm = self.get_llm()
        response = await llm.ainvoke(prompt)
        return response.content
