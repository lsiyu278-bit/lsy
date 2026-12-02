"""LangGraph 实现 tool_loop（拓展版：记忆 + 多轮对话）

图和基础版完全一致：

    __start__ → chatbot ──(条件边)──→ human ──→ chatbot
                    │  └──(条件边)──→ tools ──→ chatbot
                    └─────(条件边)──→ __end__

拓展点：
1. compile(checkpointer=InMemorySaver())：每一步的 State 自动保存
2. invoke 时传 thread_id：同一会话的历史自动恢复
3. messages 字段用 add_messages reducer，所以每轮只需要传新消息
4. 命令行循环：同一个 thread_id 下连续聊天，历史不断累积

注意：这里的 human 节点仍然用 input() 模拟人工回复。
真正的生产写法是把 human 节点做成中断点（compile 时
interrupt_before=["human"]，或节点内调用 interrupt()），
由外部程序 resume；它同样依赖 checkpointer，思路和本文件一致。

运行：
    .\\.venv\\Scripts\\python.exe .\\1202\\20261201\\tool_loop_memory.py

命令：
    /new      开一个新会话（换 thread_id，旧会话仍保存在内存里）
    /history  查看当前会话保存的全部消息
    exit      退出
"""

import uuid
from typing import Annotated, TypedDict
from langchain_openai import ChatOpenAI
from langchain.tools import tool
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_ollama import ChatOllama
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

# ---------------------------------------------------------------- 1. 工具定义


class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个加数")
    b: int = Field(description="第二个加数")


@tool(args_schema=GetWeatherInput)
def get_weather(city: str) -> str:
    """查询指定城市的天气。"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a: int, b: int) -> int:
    """计算两个整数之和。"""
    return a + b


class RequestAssistance(BaseModel):
    """当问题超出你的能力范围，或用户明确要求人工帮助时，调用本工具转人工。"""

    request: str = Field(description="向人工客服说明需要什么帮助")


REGULAR_TOOLS = [get_weather, add]
TOOL_MAP = {t.name: t for t in REGULAR_TOOLS}
REQUEST_NAME = RequestAssistance.__name__

# ---------------------------------------------------------------- 2. 模型

model = ChatOpenAI(model="qwen4-max",api_key="sk-ws-H.XHHXPPR.cdSs.MEQCID_K_Bt-c69i4FRcNBssjumY8D1t7qyVBrnnI-S9t0bwAiBoOUCLKQzYxKnj1LSVqxexYhL5v2nOLlGrBRI7HGnKfg",base_url="https://ws-fhhg18h26bdzm6oj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                   temperature=1.5,top_p=0.9,extra_body={"enable_thinking": False})
model_with_tools = model.bind_tools([*REGULAR_TOOLS, RequestAssistance])

SYSTEM_PROMPT = SystemMessage(
    content=(
        "你是一个乐于助人的中文助手。"
        "需要查天气或做加法时，调用对应工具。"
        "如果问题超出你的能力范围，或者用户明确要求人工帮助，"
        "必须调用 RequestAssistance 转人工，不要自己编造结果。"
        "回答要简洁友好。"
    )
)

# ---------------------------------------------------------------- 3. 状态


class State(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    ask_human: bool


# ---------------------------------------------------------------- 4. 节点


def chatbot(state: State) -> dict:
    messages = state["messages"]
    if not messages or not isinstance(messages[0], SystemMessage):
        messages = [SYSTEM_PROMPT, *messages]

    response = model_with_tools.invoke(messages)
    ask_human = any(call["name"] == REQUEST_NAME for call in response.tool_calls)

    if response.tool_calls:
        names = ", ".join(call["name"] for call in response.tool_calls)
        print(f"[chatbot] 决定调用：{names}")

    return {"messages": [response], "ask_human": ask_human}


def run_tool(call: dict) -> str:
    tool_fn = TOOL_MAP.get(call["name"])
    if tool_fn is None:
        return f"工具 {call['name']} 不存在"
    try:
        return str(tool_fn.invoke(call["args"]))
    except Exception as exc:
        return f"工具执行失败：{exc}"


def tools_node(state: State) -> dict:
    last = state["messages"][-1]
    assert isinstance(last, AIMessage) and last.tool_calls

    tool_messages: list[ToolMessage] = []
    for call in last.tool_calls:
        content = run_tool(call)
        print(f"[tools] {call['name']}({call['args']}) -> {content}")
        tool_messages.append(
            ToolMessage(content=content, tool_call_id=call["id"])
        )

    return {"messages": tool_messages}


def human_node(state: State) -> dict:
    last = state["messages"][-1]
    assert isinstance(last, AIMessage) and last.tool_calls

    tool_messages: list[ToolMessage] = []
    for call in last.tool_calls:
        if call["name"] == REQUEST_NAME:
            request = str(call["args"].get("request", "需要人工协助"))
            print(f"\n[human] AI 请求转人工：{request}")
            reply = input("人工回复：").strip() or "人工暂时无法回复。"
            content = reply
        else:
            content = run_tool(call)

        tool_messages.append(
            ToolMessage(content=content, tool_call_id=call["id"])
        )

    return {"messages": tool_messages, "ask_human": False}


# ---------------------------------------------------------------- 5. 条件边


def select_next_node(state: State) -> str:
    if state.get("ask_human"):
        return "human"

    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tools"

    return END


# ---------------------------------------------------------------- 6. 组装图 + 记忆

builder = StateGraph(State)
builder.add_node("chatbot", chatbot)
builder.add_node("human", human_node)
builder.add_node("tools", tools_node)
builder.add_edge(START, "chatbot")
builder.add_conditional_edges(
    "chatbot",
    select_next_node,
    {"human": "human", "tools": "tools", END: END},
)
builder.add_edge("human", "chatbot")
builder.add_edge("tools", "chatbot")

# 和基础版的唯一区别：把检查点交给图，历史会按 thread_id 保存
checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------- 7. 多轮对话


def ask(question: str, thread_id: str) -> str:
    """只传新消息；历史由 checkpointer 根据 thread_id 自动恢复。"""
    result = graph.invoke(
        {"messages": [HumanMessage(content=question)]},
        config={"configurable": {"thread_id": thread_id}},
    )
    return result["messages"][-1].content


def show_history(thread_id: str) -> None:
    state = graph.get_state({"configurable": {"thread_id": thread_id}})
    messages = state.values.get("messages", [])
    if not messages:
        print("（当前会话还没有消息）")
        return

    for msg in messages:
        if isinstance(msg, HumanMessage):
            print(f"[用户] {msg.content}")
        elif isinstance(msg, ToolMessage):
            print(f"[工具结果] {msg.content}")
        elif isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                print(f"[AI 调用工具] {call['name']}({call['args']})")
            if msg.content:
                print(f"[AI] {msg.content}")


def main() -> None:
    thread_id = "user-001"

    print("多轮对话已启动：同一个 thread_id 会自动记住上下文。")
    print("命令：/new 开新会话   /history 查看历史   exit 退出")

    while True:
        try:
            text = input("\n你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break

        if not text:
            continue
        if text.lower() in {"exit", "quit"}:
            print("再见！")
            break
        if text == "/new":
            thread_id = uuid.uuid4().hex[:8]
            print(f"已切换到新会话：{thread_id}")
            continue
        if text == "/history":
            show_history(thread_id)
            continue

        try:
            answer = ask(text, thread_id)
        except Exception as exc:
            print(f"出错了：{exc}")
            continue

        print(f"AI：{answer}")

graph.get_graph().draw_mermaid_png(output_file_path="./graph2.png")
if __name__ == "__main__":
    main()
