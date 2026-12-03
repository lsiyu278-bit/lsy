"""多 Agent 主从模式（Supervisor + 两个 Worker）

流程：
    __start__ → supervisor ──分派给天气──→ weather_worker ──→ supervisor
                        │
                        ├──分派给数学──→ math_worker ──→ supervisor
                        │
                        └──不需要工具──→ __end__

- supervisor：主 Agent，负责理解问题、分派任务、汇总回答
- weather_worker：从 Agent，只负责查天气
- math_worker：从 Agent，只负责做加法
"""

from langchain_core.messages import SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import MessagesState
from langgraph.prebuilt import ToolNode


# ------------------------------ 两个工具 ------------------------------

@tool
def get_weather(city: str) -> str:
    """查询指定城市的天气"""
    return f"{city}的天气是晴天"


@tool
def add(a: int, b: int) -> int:
    """计算两个整数之和"""
    return a + b


# ------------------------------ 主 Agent ------------------------------

model = ChatOpenAI(model="qwen4-max",api_key="sk-ws-H.XHHXPPR.cdSs.MEQCID_K_Bt-c69i4FRcNBssjumY8D1t7qyVBrnnI-S9t0bwAiBoOUCLKQzYxKnj1LSVqxexYhL5v2nOLlGrBRI7HGnKfg",base_url="https://ws-fhhg18h26bdzm6oj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
                   temperature=1.5,top_p=0.9,extra_body={"enable_thinking": False})

# 主 Agent 绑定两个工具，用 tool_calls 表示“把任务交给哪个下属”
supervisor_llm = model.bind_tools([get_weather, add])

SUPERVISOR_PROMPT = SystemMessage(
    content=(
        "你是主控 Agent，有两个下属："
        "weather_worker 负责查天气，math_worker 负责做加法。"
        "必须一次只调用一个工具：先完成一件事，拿到结果后再决定下一步。"
        "收到下属的结果后，用中文简洁地回答用户。"
    )
)


def supervisor(state: MessagesState) -> dict:
    response = supervisor_llm.invoke([SUPERVISOR_PROMPT, *state["messages"]])

    if response.tool_calls:
        names = [call["name"] for call in response.tool_calls]
        print(f"[supervisor] 分派任务：{names}")
    elif response.content:
        print(f"[supervisor] 最终回答：{response.content}")

    return {"messages": [response]}


def route_supervisor(state: MessagesState) -> str:
    """主 Agent 有 tool_calls 就分派，没有就结束。"""
    calls = state["messages"][-1].tool_calls

    if not calls:
        return END
    if calls[0]["name"] == "get_weather":
        return "weather_worker"
    return "math_worker"


# ------------------------------ 两个从 Agent ------------------------------

weather_tool_node = ToolNode([get_weather])
math_tool_node = ToolNode([add])


def weather_worker(state: MessagesState) -> dict:
    print("[weather_worker] 执行天气任务")
    return weather_tool_node.invoke(state)


def math_worker(state: MessagesState) -> dict:
    print("[math_worker] 执行数学任务")
    return math_tool_node.invoke(state)


# ------------------------------ 组装图 ------------------------------

builder = StateGraph(MessagesState)

builder.add_node("supervisor", supervisor)
builder.add_node("weather_worker", weather_worker)
builder.add_node("math_worker", math_worker)

builder.add_edge(START, "supervisor")
builder.add_conditional_edges(
    "supervisor",
    route_supervisor,
    ["weather_worker", "math_worker", END],
)
builder.add_edge("weather_worker", "supervisor")
builder.add_edge("math_worker", "supervisor")

graph = builder.compile(checkpointer=InMemorySaver())
graph.get_graph().draw_mermaid_png(output_file_path="./graph10086.png")

# ------------------------------ 运行 ------------------------------

# if __name__ == "__main__":
#     config = {"configurable": {"thread_id": "1"}}

#     while True:
#         question = input("你：").strip()
#         if question in {"exit", "quit"}:
#             break

#         result = graph.invoke(
#             {"messages": [("user", question)]},
#             config=config,
#         )
#         print(f"AI：{result['messages'][-1].content}")
