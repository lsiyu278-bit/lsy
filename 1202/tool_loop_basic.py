"""
流程图：
    __start__ → chatbot ──有 tool_calls──→ tools ──→ chatbot
                    ├────────回答完了──────→ human ──→ chatbot
                    └────────输入 exit──────→ __end__

说明：
- chatbot：模型，决定直接回答还是调用工具
- tools：执行工具，把结果作为 ToolMessage 交回模型
- human：等待用户输入下一句，输入 exit 就结束
"""

from typing import Annotated, TypedDict

from langchain.tools import tool
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI


# ------------------------------ 工具 ------------------------------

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
    """两个数相加"""
    return a + b


TOOL_MAP = {"get_weather": get_weather, "add": add}

# ------------------------------ 模型 ------------------------------

model = ChatOpenAI(model="qwen4-max",api_key="sk-ws-H.XHHXPPR.cdSs.MEQCID_K_Bt-c69i4FRcNBssjumY8D1t7qyVBrnnI-S9t0bwAiBoOUCLKQzYxKnj1LSVqxexYhL5v2nOLlGrBRI7HGnKfg",base_url="https://ws-fhhg18h26bdzm6oj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                   temperature=1.5,top_p=0.9,extra_body={"enable_thinking": False})
model_with_tools = model.bind_tools([get_weather, add])

# ------------------------------ 状态 ------------------------------


class State(TypedDict):
    messages: Annotated[list, add_messages]  # 消息会不断追加
    ended: bool                              # 用户是否输入了 exit


# ------------------------------ 节点 ------------------------------


def chatbot(state: State) -> dict:
    """模型节点。"""
    if state.get("ended"):
        return {}

    response = model_with_tools.invoke(state["messages"])

    if response.tool_calls:
        names = [call["name"] for call in response.tool_calls]
        print(f"[chatbot] 要调用工具：{names}")
    elif response.content:
        print(f"AI：{response.content}")

    return {"messages": [response]}


def tools_node(state: State) -> dict:
    """执行工具节点。"""
    last = state["messages"][-1]
    result_messages = []

    for call in last.tool_calls:
        tool_fn = TOOL_MAP.get(call["name"])
        if tool_fn is None:
            result = "工具不存在"
        else:
            result = tool_fn.invoke(call["args"])

        print(f"[tools] {call['name']} 返回：{result}")
        result_messages.append(
            ToolMessage(content=str(result), tool_call_id=call["id"])
        )

    return {"messages": result_messages}


def human_node(state: State) -> dict:
    """用户输入节点。"""
    text = input("你：").strip()

    if text == "exit":
        print("再见！")
        return {"ended": True}

    return {"messages": [HumanMessage(content=text)]}


# ------------------------------ 条件边 ------------------------------


def route(state: State) -> str:
    """chatbot 执行完之后走哪条边。"""
    last = state["messages"][-1]

    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"
    if state.get("ended"):
        return END
    return "human"


# ------------------------------ 组装图 ------------------------------

builder = StateGraph(State)

builder.add_node("chatbot", chatbot)
builder.add_node("tools", tools_node)
builder.add_node("human", human_node)

builder.add_edge(START, "chatbot")
builder.add_conditional_edges("chatbot", route, ["tools", "human", END])
builder.add_edge("tools", "chatbot")
builder.add_edge("human", "chatbot")

graph = builder.compile()

graph.get_graph().draw_mermaid_png(output_file_path="./graph1.png")
# ------------------------------ 运行 ------------------------------


def main():
    print("输入 exit 结束对话")
    first_question = input("你：").strip()
    if first_question:
        graph.invoke(
            {
                "messages": [HumanMessage(content=first_question)],
                "ended": False,
            }
        )


if __name__ == "__main__":
    main()
    