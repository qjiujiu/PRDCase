from typing import List
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage

class LLMBot:
    def __init__(self, model: str, temperature: float = 0.2, format: str = "json"):
        self.model = model
        self.temperature = temperature
        self.format = format
        self.llm_json = ChatOllama(model=self.model, temperature=self.temperature, format=self.format)

    # 回复单条消息，没有历史上下文
    def __call__(self, sp: str = "", hp: str = "", history: List[str] = None) -> str:
        # 如果没有历史轮对话消息, 直接返回单条消息
        if history is None:
            return self.llm_json.invoke(
                [SystemMessage(content=sp)]
                + [HumanMessage(content=hp)])

        # 否则，结合历史上下文，返回模型的结构化信息
        combined_prompt = "\n".join(history) + "\n" + hp  # 将历史对话和新提示合并
        return self.llm_json.invoke(
            [SystemMessage(content=sp)]
            + [HumanMessage(content=combined_prompt)])