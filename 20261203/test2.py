from langchain_ollama import ChatOllama 


from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from langchain_core.tools import tool

from pydantic import BaseModel, Field

from langchain_core.messages import ToolMessage,HumanMessage



from langgraph.graph import StateGraph, START, END

from typing import TypedDict


from langgraph.checkpoint.memory import InMemorySaver

model = ChatOllama(model="qwen3.5:9b",base_url="http://192.168.1.105.13:11434")

class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """相加"""
    return a + b


@tool
def ask_human(question: str) -> str:
    """缺少必要信息、需要用户确认或需要人类做决定时，向人类提问。"""
    print(question)
    human_input = input()
    return human_input


tools = [get_weather, add]


TOOL_MAP = {"get_weather": get_weather, "add": add}


chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个个人助手，你的回答幽默风趣"
     "如果缺少必要信息可以向我提问，不要自己编造。"),
    MessagesPlaceholder(variable_name="messages"),
])



chain = chat_prompt | model.bind_tools(tools)



class State(TypedDict):
    messages: []



def chatbot(state: State) -> State:
    return {"messages": state["messages"]+[chain.invoke({"messages": state["messages"]})]}



def run_tool(state: State) -> State:

    tool_messages = []

    for message in state["messages"][-1].tool_calls:
        tool_name = message["name"]
        tool_input = message["args"]
        tool_func = TOOL_MAP[tool_name]
        tool_result = tool_func.invoke(tool_input)
        tool_messages.append(ToolMessage(content=tool_result, tool_call_id=message["id"]))

    return {"messages": state["messages"]+tool_messages}



def condition_edge(state: State):
    if state["messages"][-1].tool_calls:
        return "run_tool"
    else:
        return END



graph = StateGraph(State)

graph.add_node("chatbot", chatbot)
graph.add_node("run_tool", run_tool)


graph.add_edge(START, "chatbot")
graph.add_edge("chatbot",condition_edge,["run_tool",END])

graph.add_edge("run_tool", "chatbot")


saver = InMemorySaver()


result = graph.compile(saver=saver)


if __name__ == "__main__":
    while True:
        user_input = input("请输入：")
        if user_input == "exit":
            break
        else:
            response = result.invoke({"messages": [HumanMessage(content=user_input)]})
            print(response)




    



