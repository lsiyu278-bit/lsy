from langchain.agents.middleware import (
                                         wrap_model_call,
                                         ModelRequest,
                                         ModelResponse,
                                         wrap_tool_call,
                                         SummarizationMiddleware,
                                         dynamic_prompt,
)

from langchain.tools.tool_node import ToolCallRequest
from langchain.messages import ToolMessage
from langchain_openai import ChatOpenAI

from langchain_ollama import ChatOllama
import os

from dotenv import load_dotenv

from typing import Callable

from langchain.agents import create_agent

from langchain.tools import tool


load_dotenv()

API_KEY = os.getenv("API_KEY")


model_qwen = ChatOpenAI(model="qwen3.5:9b", base_url="http://localhost:11434/v1",api_key="111")

model_ds = ChatOpenAI(model="deepseek-flash", base_url="https://api.deepseek.com",api_key=API_KEY)



@tool
def get_weather(city: str) -> str:
    """获取天气"""
    return f"The weather in {city} is sunny."

#重试+降级

@wrap_model_call
def retry_model(request: ModelRequest,handler: Callable[[ModelRequest], ModelResponse]) -> ModelResponse:
    error_count = 0

    for _ in range(3):

        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            if error_count >= 3:
                request = request.override(model=model_qwen)
                res = handler(request)
                return res
            continue


BLOCKED_TOOLS = {"user1":{"delete_file", "get_weather"}}  # 禁止调用的工具:


@wrap_tool_call
def retry_tool(request: ToolCallRequest,handler: Callable[[ToolCallRequest], ToolMessage]) -> ToolMessage:

    context = request.runtime.context
    user_id = context.get("user_id")
    if user_id in BLOCKED_TOOLS and request.tool_name in BLOCKED_TOOLS[user_id]:
        return ToolMessage(content="工具被禁止调用",tool_call_id=request.tool_call_id)

    for _ in range(3):
        try:
            res = handler(request)
            return res
        except Exception as e:
            error_count += 1
            if error_count >= 3:
                return ToolMessage(content=e,tool_call_id=request.tool_call_id)

                
            continue

@dynamic_prompt
def system_prompt(request: ModelRequest) -> str:
    print(request)
    return "你是一个数学老师，请根据用户的问题给出答案"


summarization_middleware = SummarizationMiddleware(model=model_qwen,trigger=("messages", 10),keep=("messages", 4))

agent = create_agent(
    model=model_ds,
    tools=[get_weather],
    middleware=[retry_model,retry_tool,system_prompt,
    summarization_middleware],
    system_prompt="你是一个天气预报员，请根据用户的问题给出天气预报",
)

  


res = agent.invoke({"messages":[{"role":"user","content":"今天北京天气怎么样？"}]})

print("--------------------------------")
print(res)


