from langchain_ollama import ChatOllama
from  langchain_core.prompts import ChatPromptTemplate,MessagesPlaceholder

from langchain_core.output_parsers import JsonOutputParser

from langchain_core.messages import AIMessage,HumanMessage,ToolMessage,SystemMessage
model = ChatOllama(model="qwen3.5:9b",base_url="http://192.168.1.105:11434")


def get_weather(city: str) -> str: # 工具函数 返回天气信息
    return f"The weather in {city} is sunny."


def add(a: int, b: int) -> int: # 工具函数 返回两个数的和
    return a + b



prompt = ChatPromptTemplate.from_messages([
    ("system", '''你是一个ai助手，你有以下工具可以使用：{tool}，请根据用户的问题选择合适的工具。
你必须只输出一个 JSON 对象。
需要调用工具时：
{{"tool_name": "get_weather", "parameters": {{"city": "北京"}}}}
不需要工具时：
{{"content_message": "回复用户的内容"}}'''),
    MessagesPlaceholder(variable_name="history"),
])


tools = """
get_weather(city: str) -> str: #  city: 城市名称 工具函数 返回天气信息
add(a: int, b: int) -> int: #  a: 第一个数  b: 第二个数   工具函数 返回两个数的和

例子:{'tool_name': 'get_weather', 'parameters': {'city': '北京'}}

"""


def run_tool(tool_name: str, parameters: dict) -> str:
    if tool_name == "get_weather":
        result = get_weather(**parameters)
        return f"The weather in {parameters['city']} is {result}"
    elif tool_name == "add":
        result = add(**parameters)
        return f"The result of adding {parameters['a']} and {parameters['b']} is {result}"
    else:
        return "工具不存在"



history = []

chain = prompt | model | JsonOutputParser()


def main():
    flag=True
    while True:

        if flag:
            user_input = input("请输入你的问题: ")
            history.append(HumanMessage(content=user_input))
        if user_input == "exit":
            break
        response = chain.invoke({"tool": tools, "history": history})

        if "tool_name" in response:
            result = run_tool(response["tool_name"], response["parameters"])
            print(result)
            history.append(HumanMessage(content="这是工具执行的结果:"+result))
            flag=False
        else:
            history.append(AIMessage(content=response["content_message"]))
            flag=True
            print(response["content_message"])


if __name__ == "__main__":
    main()


