# function calling
#写工具  使用langchain


from langchain.tools import tool
from langchain_ollama import ChatOllama

from langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

from pydantic import BaseModel, Field

from langchain.messages import ToolMessage
model = ChatOllama(model="qwen3.5:9b",base_url="http://192.168.1.105:11434")


class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")

class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")

@tool(args_schema=GetWeatherInput)
def get_weather(city) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."

@tool(args_schema=AddInput)
def add(a, b) -> int:
    """相加"""
    return a + b


print(get_weather.args)


# def run_tool(tool_name: str, parameters: dict) -> str:

#     if tool_name == "get_weather":
#         result = get_weather.invoke(parameters)
#         return f"The weather in {parameters['city']} is {result}"
#     elif tool_name == "add":
#         result = add.invoke(parameters)
#         return f"The result of adding {parameters['a']} and {parameters['b']} is {result}"
#     else:
#         return "工具不存在"




# model_with_tools = model.bind_tools([get_weather, add])

# history = []

# chat_prompt = ChatPromptTemplate.from_messages([
#     ("system", "你是一个个人助手，你的回答必须很中二，同时语气得很火爆"),
#     MessagesPlaceholder(variable_name="history"),
# ])


# chain = chat_prompt | model_with_tools

# while True:
#     if len(history) == 0 or not isinstance(history[-1], ToolMessage):
#         user_input = input("请输入你的问题: ")
#         history.append({"role": "user", "content": user_input})
#     res = chain.invoke({"history": history})

#     if res.tool_calls:
#         for tools in res.tool_calls:
#             tool_name = tools["name"]
#             parameters = tools["args"]
#             print(tools)
#             result = run_tool(tool_name, parameters)
#             history.append(ToolMessage(content=result, tool_call_id=tools["id"]))
#     else:
#         print(res.content)
#         history.append({"role": "assistant", "content": res.content})

