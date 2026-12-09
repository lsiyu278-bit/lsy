"""多 Agent 主从模式（create_agent + 中间键）

流程：
    __start__ → prepare → master ──调用 delegate_task──→ tools ──→ master
                              ├──普通问题直接回答──────────→ __end__
                              └──有子任务结果且不再派活──→ rewrite ──→ __end__

- worker_agent：用 create_agent 创建的从智能体，能查天气、做加法，也能回答其他任务
- master：主智能体，普通问题可以直接回答，需要工具或专门处理时交给从智能体
- rewrite：回答复写节点，把主智能体的草稿写成最终回答

中间键（State 里除 messages 之外的字段）：
    task_results       本轮所有子任务的结果
    last_worker_result 最近一次子任务的结果
    draft              主智能体给出的草稿
"""

from typing import Annotated, TypedDict

from langchain.agents import create_agent
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, ToolRuntime
from langgraph.types import Command


# ------------------------------ 两个工具 ------------------------------

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气"""
    return f"{city}的天气是晴天"


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和"""
    return a + b


# ------------------------------ 模型 ------------------------------

model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XHHXPPR.cdSs.MEQCID_K_Bt-c69i4FRcNBssjumY8D1t7qyVBrnnI-S9t0bwAiBoOUCLKQzYxKnj1LSVqxexYhL5v2nOLlGrBRI7HGnKfg",
    base_url="https://ws-fhhg18h26bdzm6oj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    temperature=1.5,
    top_p=0.9,
    extra_body={"enable_thinking": False},
)


# ------------------------------ 从智能体（create_agent） ------------------------------

SUB_SYSTEM = (
    "你是一个从智能体。完成交给你的这项任务，然后用简短中文给出最终答案。"
    "需要天气或加法时调用相应工具；其他问题直接根据你的知识回答。"
    "你不能把任务再派给别人。"
)

worker_agent = create_agent(
    model=model,
    tools=[get_weather, add],
    system_prompt=SUB_SYSTEM,
)


def _final_text(messages: list) -> str:
    """从智能体的工具过程不返回，只取最后一条没有工具调用的 AI 回复。"""
    for message in reversed(messages):
        if getattr(message, "tool_calls", None):
            continue
        if getattr(message, "type", "") == "ai":
            content = message.content
            return content if isinstance(content, str) else str(content)
    return "(no summary)"


def _reply(text: str, tool_call_id: str, **state_update) -> Command:
    update = {
        "messages": [ToolMessage(content=text, tool_call_id=tool_call_id)],
        **state_update,
    }
    return Command(update=update)


# ------------------------------ 主智能体的派活工具 ------------------------------

@tool
def delegate_task(task_prompt: str, runtime: ToolRuntime) -> Command:
    """把一项自包含的任务交给从智能体执行，只把它的最终文字结果交回主对话。"""
    tool_call_id = runtime.tool_call_id or ""

    if not task_prompt.strip():
        return _reply("Error: task_prompt is required", tool_call_id)

    print(f"[delegate_task] 派给从智能体：{task_prompt}")

    result = worker_agent.invoke(
        {"messages": [HumanMessage(content=task_prompt)]},
        config={"recursion_limit": 60},
    )
    final = _final_text(result["messages"])

    # 把结果写进中间键，复写节点可以直接读取
    results = list(runtime.state.get("task_results") or [])
    results.append(final)

    return _reply(
        final,
        tool_call_id,
        task_results=results,
        last_worker_result=final,
    )


# ------------------------------ State 和中间键 ------------------------------

class State(TypedDict):
    messages: Annotated[list, add_messages]
    task_results: list[str]        # 中间键：本轮所有子任务结果
    last_worker_result: str        # 中间键：最近一次子任务结果
    draft: str                     # 中间键：主智能体草稿


def prepare(state: State) -> dict:
    """每一轮对话开始时清空中间键，避免上一轮的结果混进来。"""
    return {
        "task_results": [],
        "last_worker_result": "",
        "draft": "",
    }


# ------------------------------ 主智能体 ------------------------------

MASTER_PROMPT = SystemMessage(
    content=(
        "你是主控 Agent。"
        "普通问题（闲聊、常识、解释、建议等）你可以直接用中文回答。"
        "如果任务需要工具（天气、加法），或者你希望交给从智能体专门处理，"
        "就调用 delegate_task，把任务描述清楚。"
        "一次只派一个任务，可以连续派多次。"
        "拿到从智能体的结果后，用中文简洁地给出草稿。"
    )
)

master_model = model.bind_tools([delegate_task])


def master(state: State) -> dict:
    response = master_model.invoke([MASTER_PROMPT, *state["messages"]])

    if response.tool_calls:
        names = [call["name"] for call in response.tool_calls]
        print(f"[master] 派发任务：{names}")
        return {"messages": [response]}

    print(f"[master] 草稿：{response.content}")
    return {"messages": [response], "draft": response.content or ""}


def route_master(state: State) -> str:
    last = state["messages"][-1]

    if getattr(last, "tool_calls", None):
        return "tools"

    # 没有派过子任务，说明是普通问题，直接结束
    if not state.get("task_results"):
        return END

    # 用工具查过结果，进入回答复写
    return "rewrite"


def tools(state: State):
    """执行主智能体的 delegate_task。"""
    return tool_node.invoke(state)


tool_node = ToolNode([delegate_task])


# ------------------------------ 回答复写 ------------------------------

def rewrite(state: State) -> dict:
    """用中间键 task_results / last_worker_result / draft 复写最终回答。"""
    question = ""
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            question = message.content
            break

    prompt = f"""你是回答复写节点。请把主智能体的草稿改写成最终回答。

要求：
1. 保留所有事实，不要编造。
2. 语言自然、简洁，用中文。
3. 只输出最终回答，不要解释。

用户问题：{question}
本轮所有子任务结果：{state.get('task_results') or []}
最近一次子任务结果：{state.get('last_worker_result') or ''}
主智能体草稿：{state.get('draft') or ''}

最终回答："""

    response = model.invoke(prompt)
    answer = (response.content or "").strip()

    # 模型偶尔返回空内容，兜底使用草稿
    if not answer:
        answer = state.get("draft") or ""
        response = AIMessage(content=answer)

    print(f"[rewrite] {answer}")
    return {"messages": [response]}


# ------------------------------ 组装图 ------------------------------

builder = StateGraph(State)

builder.add_node("prepare", prepare)
builder.add_node("master", master)
builder.add_node("tools", tools)
builder.add_node("rewrite", rewrite)

builder.add_edge(START, "prepare")
builder.add_edge("prepare", "master")
builder.add_conditional_edges("master", route_master, ["tools", "rewrite", END])
builder.add_edge("tools", "master")
builder.add_edge("rewrite", END)

graph = builder.compile(checkpointer=InMemorySaver())
graph.get_graph().draw_mermaid_png(output_file_path="./graph10086.png")

# ------------------------------ 运行 ------------------------------

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "1"}}

    while True:
        question = input("你：").strip()
        if question in {"exit", "quit"}:
            break

        result = graph.invoke(
            {"messages": [("user", question)]},
            config=config,
        )

        print(f"AI：{result['messages'][-1].content}")
        print("中间键 task_results：", result.get("task_results"))
        print("中间键 last_worker_result：", result.get("last_worker_result"))
        print("中间键 draft：", result.get("draft"))
