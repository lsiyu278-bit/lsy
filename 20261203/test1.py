from typing import Annotated, TypedDict

from langchain.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.messages import HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.prebuilt import ToolNode


model = ChatOpenAI(model ="qwen4-max",api_key="sk-ws-H.XDMIRMD.62fp.MEUCIQDff0nNFZtmbkG0W7f2h3CJ7SXe9A_r6zpxBAGRXkqaxAIgKsk5sE3zI2k7n3mWLz9cwNU5MTkZ3GE3ZrGZYaCic4w",
                   base_url="https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
                   temperature=1.2,top_p=0.9,extra_body={"enable_thinking":False})


class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


class AskHumanInput(BaseModel):
    question: str = Field(description="需要向人类询问的问题")


@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """相加"""
    return a + b


@tool(args_schema=AskHumanInput)
def ask_human(question: str) -> str:
    """缺少必要信息、需要用户确认或需要人类做决定时，向人类提问。"""
    return "等待人类回答"


class State(TypedDict):
    """Annotated:附加一个 reducer（归约函数）
    list：字段类型是消息列表
    add_messages：告诉 LangGraph，当节点返回新的 messages 时，怎么合并到旧状态里
    作用：新消息：追加到列表末尾，同 ID 的旧消息：用新消息覆盖旧消息（用于修改、纠错），自动把字典格式消息转成 LangChain 的 Message 对象
    """
    messages: Annotated[list, add_messages]


chat_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "你是一个个人助手，你的回答幽默风趣"
     "如果缺少必要信息可以向我提问，"
     "必须调用 ask_human 工具向人类提问，不要自己编造。"),
    MessagesPlaceholder(variable_name="messages"),
])

model_with_tools = model.bind_tools([get_weather, add, ask_human])
chain = chat_prompt | model_with_tools

# 普通工具表
TOOLS = {t.name: t for t in [get_weather, add]}


# ---------- 节点 ----------
def chatbot(state: State) -> State:
    response = chain.invoke({"messages": state["messages"]})

    if response.tool_calls:
        for tool_call in response.tool_calls:
            print(f"  [调用工具] {tool_call['name']}({tool_call['args']})")

    return {"messages": [response]}


def human_node(state: State) -> State:
    """人类节点：回答 ask_human，同时把同批次的普通工具调用也执行掉。"""
    last_message = state["messages"][-1]
    tool_messages = []

    for tool_call in last_message.tool_calls:
        name = tool_call["name"]
        args = tool_call["args"]

        if name == "ask_human":
            question = args.get("question", "请补充信息")
            content = input(f"\n  [AI 请求人类帮助] {question}\n  [你] ")
        else:
            try:
                content = str(TOOLS[name].invoke(args))
            except KeyError:
                content = f"工具不存在: {name}"
            except Exception as e:
                content = f"工具执行失败: {e}"

        tool_messages.append(
            ToolMessage(content=content, tool_call_id=tool_call["id"])
        )

    return {"messages": tool_messages}


# ---------- 条件边 ----------
def route_chatbot(state: State) -> str:
    last_message = state["messages"][-1]
    tool_calls = getattr(last_message, "tool_calls", None)

    if not tool_calls:
        return END
    if any(tc["name"] == "ask_human" for tc in tool_calls):
        return "human"
    return "tools"


# ---------- 建图 ----------
graph = StateGraph(State)

graph.add_node("chatbot", chatbot)
graph.add_node("tools", ToolNode([get_weather, add]))
graph.add_node("human", human_node)

graph.add_edge(START, "chatbot")
graph.add_conditional_edges("chatbot", route_chatbot, ["human", "tools", END])
graph.add_edge("tools", "chatbot")
graph.add_edge("human", "chatbot")

checkpointer = InMemorySaver()
compiled_graph = graph.compile(checkpointer=checkpointer)
compiled_graph.get_graph().draw_mermaid_png(output_file_path="./graph.png")

def main():
    config = {"configurable": {"thread_id": "user-1"}}

    while True:
        user_input = input("\n[你] ")
        if user_input.strip().lower() in {"exit", "quit", "q"}:
            print("再见！")
            break
        
        result = compiled_graph.invoke(
            {"messages": [HumanMessage(content=user_input)]},
            config=config,
        )
        print(f"[AI] {result['messages'][-1].content}")


if __name__ == "__main__":
    main()