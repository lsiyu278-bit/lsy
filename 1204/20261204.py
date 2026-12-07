"""根据流程图实现的 Text-to-SQL 流水线（LangGraph）

主要流程：
    用户问题 → 意图/权限校验 → Schema 检索 → SQL 生成 → 多层 SQL 校验
             │                                            │
             │ 拒绝/非查询问题                              │ 失败
             ▼                                            ▼
         自然语言回答 ←────────────── 结果校验 ←── EXPLAIN + 执行
             ▲                         │
             │                         │ 空/异常/失败
             └──────────── SQL 生成 ←──┘

运行：
    python 1204/20261204.py

运行后会：
1. 生成 sql_agent_flow.svg（流程图），并尝试用本机 Edge 转成 sql_agent_flow.png
2. 创建 demo.db 示例数据库
3. 演示一次正常查询和一次被拒绝的删除请求
"""

import re
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

# ---------------------------------------------------------------- 基础配置

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "demo.db"
FLOW_SVG = BASE_DIR / "sql_agent_flow.svg"
FLOW_PNG = BASE_DIR / "sql_agent_flow.png"

MAX_RETRY = 2  # SQL 生成失败后最多重试 2 次

model = ChatOpenAI(
    model="qwen4-max",
    api_key="sk-ws-H.XHHXPPR.cdSs.MEQCID_K_Bt-c69i4FRcNBssjumY8D1t7qyVBrnnI-S9t0bwAiBoOUCLKQzYxKnj1LSVqxexYhL5v2nOLlGrBRI7HGnKfg",
    base_url="https://ws-fhhg18h26bdzm6oj.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
    temperature=0.1,
    top_p=0.9,
    extra_body={"enable_thinking": False},
)

# ---------------------------------------------------------------- 示例数据库


def init_db() -> None:
    """每次运行都重建一个示例数据库。"""
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    conn.executescript(
        """
        CREATE TABLE departments (
            name TEXT PRIMARY KEY,
            city TEXT NOT NULL
        );

        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT NOT NULL,
            salary INTEGER NOT NULL,
            hire_date TEXT NOT NULL
        );

        INSERT INTO departments VALUES ('技术部', '北京');
        INSERT INTO departments VALUES ('销售部', '上海');
        INSERT INTO departments VALUES ('人事部', '北京');

        INSERT INTO employees VALUES (1, '张三', '技术部', 18000, '2020-01-15');
        INSERT INTO employees VALUES (2, '李四', '销售部', 12000, '2019-05-20');
        INSERT INTO employees VALUES (3, '王五', '技术部', 22000, '2018-03-10');
        INSERT INTO employees VALUES (4, '赵六', '人事部', 9000, '2021-07-01');
        INSERT INTO employees VALUES (5, '孙七', '销售部', 15000, '2022-02-14');
        INSERT INTO employees VALUES (6, '周八', '技术部', 16000, '2023-08-09');
        """
    )
    conn.commit()
    conn.close()


# ---------------------------------------------------------------- State


class State(TypedDict):
    question: str       # 用户问题
    allowed: bool       # 意图/权限校验是否通过
    deny_reason: str    # 拒绝原因
    schema: str         # 检索到的表结构
    sql: str            # 生成的 SQL
    sql_error: str      # 校验/执行/结果校验的错误
    columns: list       # 查询结果列名
    result: list        # 查询结果
    answer: str         # 最终自然语言回答
    retry: int          # 重试次数


# ---------------------------------------------------------------- 节点


# 演示用的意图/权限规则。真实项目应换成 LLM 意图识别 + 权限系统。
ALLOWED_HINTS = (
    "员工", "工资", "薪水", "部门", "入职", "姓名", "平均", "最高", "最低",
    "人数", "统计", "城市", "经理", "employee", "salary", "department",
    "average", "count", "max", "min",
)
DENIED_HINTS = (
    "删除", "删掉", "修改", "更新", "插入", "新增", "清空", "密码", "password",
    "drop", "delete", "update", "insert", "truncate", "alter", "create",
)


def check_intent(state: State) -> dict:
    """意图/权限校验：只允许查询员工数据，拒绝写操作。"""
    question = state["question"].strip()
    lowered = question.lower()

    if not question:
        allowed, reason = False, "问题不能为空。"
    elif any(word in lowered for word in DENIED_HINTS):
        allowed, reason = False, "检测到写操作或敏感请求，已拒绝执行。"
    elif not any(word in lowered for word in ALLOWED_HINTS):
        allowed, reason = False, "我只能回答员工/部门数据相关的查询问题。"
    else:
        allowed, reason = True, ""

    print(f"[意图/权限校验] allowed={allowed} {reason}")
    return {"allowed": allowed, "deny_reason": reason, "retry": 0}


def retrieve_schema(state: State) -> dict:
    """Schema 检索：从 SQLite 中读取所有表及字段。"""
    conn = sqlite3.connect(DB_PATH)
    try:
        tables = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()

        parts = []
        for (table_name,) in tables:
            columns = conn.execute(
                f'PRAGMA table_info("{table_name}")'
            ).fetchall()
            column_text = ", ".join(f"{col[1]} {col[2]}" for col in columns)
            parts.append(f"{table_name}({column_text})")
    finally:
        conn.close()

    schema = "\n".join(parts)
    print(f"[Schema检索] {schema}")
    return {"schema": schema}


def clean_sql(text: str) -> str:
    """去掉 markdown 代码块和前面的解释，只留 SQL。"""
    text = (text or "").strip()
    text = re.sub(r"```(?:sql)?", "", text, flags=re.IGNORECASE)
    text = text.replace("```", "").strip()

    match = re.search(r"(?is)\b(select|with)\b.*", text)
    if match:
        text = match.group(0).strip()
    return text


def generate_sql(state: State) -> dict:
    """SQL 生成：让模型根据问题和表结构写一条 SQL。"""
    feedback = ""
    if state.get("sql_error"):
        feedback = (
            f"\n上一次生成的 SQL 失败：{state['sql_error']}\n"
            "请根据这个错误修正后重新生成。"
        )

    prompt = f"""你是 SQLite 专家，请把用户问题转换成一条 SQL。

表结构：
{state['schema']}

规则：
1. 只输出一条 SELECT 语句，不要输出 markdown 代码块，不要解释。
2. 禁止 INSERT/UPDATE/DELETE/DROP 等修改数据的操作。
3. 结果行数可能很多时，加 LIMIT 20。

用户问题：{state['question']}
{feedback}
SQL："""

    try:
        raw = model.invoke(prompt).content
    except Exception as exc:
        print(f"[SQL生成] 模型调用失败：{exc}")
        return {"sql": "", "sql_error": f"模型调用失败：{exc}"}

    sql = clean_sql(raw)
    print(f"[SQL生成] {sql}")
    return {"sql": sql, "sql_error": ""}


FORBIDDEN_SQL = (
    "insert", "update", "delete", "drop", "alter", "create", "replace",
    "truncate", "attach", "detach", "pragma", "vacuum",
)


def validate_sql(state: State) -> dict:
    """多层 SQL 校验：只读、单条、关键字黑名单、EXPLAIN 语法/对象检查。"""
    sql = (state.get("sql") or "").strip()
    body = sql.rstrip(";").strip()
    error = ""

    if not body:
        error = "SQL 为空"
    elif not re.match(r"(?is)^(select|with)\b", body):
        error = "只允许 SELECT 查询"
    elif ";" in body:
        error = "只允许一条 SQL 语句"
    elif any(re.search(rf"(?i)\b{kw}\b", body) for kw in FORBIDDEN_SQL):
        error = "SQL 包含禁止的写操作关键字"
    else:
        # EXPLAIN QUERY PLAN 能提前发现语法错误、表名/列名不存在
        conn = sqlite3.connect(DB_PATH)
        try:
            conn.execute(f"EXPLAIN QUERY PLAN {body}").fetchall()
        except Exception as exc:
            error = f"SQL 语法/表名/列名校验失败：{exc}"
        finally:
            conn.close()

    if error:
        print(f"[多层SQL校验] 失败：{error}")
        return {"sql_error": error, "retry": state.get("retry", 0) + 1}

    print("[多层SQL校验] 通过")
    return {"sql_error": ""}


def explain_execute(state: State) -> dict:
    """EXPLAIN + 执行：先打印执行计划，再真正查询。"""
    sql = state["sql"].strip().rstrip(";")
    conn = sqlite3.connect(DB_PATH)
    try:
        plan = conn.execute(f"EXPLAIN QUERY PLAN {sql}").fetchall()
        print("[EXPLAIN]")
        for row in plan:
            print(f"   {row}")

        cursor = conn.execute(sql)
        columns = [desc[0] for desc in (cursor.description or [])]
        rows = [list(row) for row in cursor.fetchall()]
        print(f"[执行] 返回 {len(rows)} 行，列：{columns}")
        return {"columns": columns, "result": rows, "sql_error": ""}
    except Exception as exc:
        print(f"[执行] 失败：{exc}")
        return {"sql_error": f"执行失败：{exc}", "retry": state.get("retry", 0) + 1}
    finally:
        conn.close()


def validate_result(state: State) -> dict:
    """结果校验：空结果、全空值、结果过多都视为异常。"""
    rows = state.get("result", [])
    error = ""

    if not rows:
        error = "查询结果为空，可能过滤条件写错"
    elif len(rows) > 100:
        error = f"查询结果过多（{len(rows)} 行），请加聚合或 LIMIT"
    elif all(all(value is None for value in row) for row in rows):
        error = "查询结果全是空值，SQL 可能写错了"

    if error:
        print(f"[结果校验] 异常：{error}")
        return {"sql_error": error, "retry": state.get("retry", 0) + 1}

    print(f"[结果校验] 通过，{len(rows)} 行")
    return {"sql_error": ""}


def natural_answer(state: State) -> dict:
    """自然语言回答：把查询结果解释给用户；拒绝/失败时给出说明。"""
    if not state.get("allowed"):
        answer = state.get("deny_reason") or "抱歉，这个问题我不能回答。"
        print(f"[自然语言回答] {answer}")
        return {"answer": answer}

    if state.get("sql_error"):
        answer = f"抱歉，这次查询没有成功：{state['sql_error']}"
        print(f"[自然语言回答] {answer}")
        return {"answer": answer}

    rows = state.get("result", [])
    columns = state.get("columns", [])
    preview = rows[:20]

    prompt = f"""你是数据分析助手。请根据查询结果，用简洁的中文回答用户问题。
不要编造结果中没有的数据。

用户问题：{state['question']}
执行的 SQL：{state['sql']}
列名：{columns}
查询结果：{preview}

回答："""

    try:
        answer = model.invoke(prompt).content.strip()
    except Exception as exc:
        answer = f"查询结果：{columns} {preview}（生成自然语言回答失败：{exc}）"

    print(f"[自然语言回答] {answer}")
    return {"answer": answer}


# ---------------------------------------------------------------- 条件边


def after_intent(state: State) -> str:
    return "Schema检索" if state.get("allowed") else "自然语言回答"


def after_sql_validation(state: State) -> str:
    if not state.get("sql_error"):
        return "EXPLAIN执行"
    if state.get("retry", 0) <= MAX_RETRY:
        return "SQL生成"
    return "自然语言回答"


def after_execute(state: State) -> str:
    if not state.get("sql_error"):
        return "结果校验"
    if state.get("retry", 0) <= MAX_RETRY:
        return "SQL生成"
    return "自然语言回答"


def after_result_validation(state: State) -> str:
    if not state.get("sql_error"):
        return "自然语言回答"
    if state.get("retry", 0) <= MAX_RETRY:
        return "SQL生成"
    return "自然语言回答"


# ---------------------------------------------------------------- 组装图

builder = StateGraph(State)

builder.add_node("意图权限校验", check_intent)
builder.add_node("Schema检索", retrieve_schema)
builder.add_node("SQL生成", generate_sql)
builder.add_node("多层SQL校验", validate_sql)
builder.add_node("EXPLAIN执行", explain_execute)
builder.add_node("结果校验", validate_result)
builder.add_node("自然语言回答", natural_answer)

builder.add_edge(START, "意图权限校验")
builder.add_conditional_edges(
    "意图权限校验",
    after_intent,
    ["Schema检索", "自然语言回答"],
)
builder.add_edge("Schema检索", "SQL生成")
builder.add_edge("SQL生成", "多层SQL校验")
builder.add_conditional_edges(
    "多层SQL校验",
    after_sql_validation,
    ["EXPLAIN执行", "SQL生成", "自然语言回答"],
)
builder.add_conditional_edges(
    "EXPLAIN执行",
    after_execute,
    ["结果校验", "SQL生成", "自然语言回答"],
)
builder.add_conditional_edges(
    "结果校验",
    after_result_validation,
    ["自然语言回答", "SQL生成"],
)
builder.add_edge("自然语言回答", END)

graph = builder.compile()


# ---------------------------------------------------------------- 生成流程图


def generate_flowchart_svg(path: Path) -> None:
    """用 SVG 画流程图，不依赖联网的 Mermaid 渲染服务。"""

    def box(x, y, w, h, text, fill="#f2f0ff"):
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" '
            f'fill="{fill}" stroke="#9a8fb5" stroke-width="1.2"/>'
            f'<text x="{x + w / 2}" y="{y + h / 2 + 5}" text-anchor="middle" '
            f'font-family="Microsoft YaHei, SimHei, sans-serif" '
            f'font-size="15" fill="#222">{text}</text>'
        )

    def arrow(points, label=None, label_pos=None, color="#b91c1c"):
        d = "M " + " L ".join(f"{x} {y}" for x, y in points)
        part = (
            f'<path d="{d}" fill="none" stroke="#666" stroke-width="1.5" '
            'marker-end="url(#arrow)"/>'
        )
        if label and label_pos:
            lx, ly = label_pos
            part += (
                f'<text x="{lx}" y="{ly}" '
                f'font-family="Microsoft YaHei, SimHei, sans-serif" '
                f'font-size="12" fill="{color}">{label}</text>'
            )
        return part

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="1150" height="400" '
        'viewBox="0 0 1150 400">',
        '<rect width="1150" height="400" fill="#ffffff"/>',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="8" '
        'refX="9" refY="4" orient="auto">'
        '<path d="M0,0 L10,4 L0,8 z" fill="#666"/></marker></defs>',

        # 第一行
        box(40, 70, 150, 52, "用户问题"),
        box(250, 70, 180, 52, "意图/权限校验"),
        box(490, 70, 160, 52, "Schema 检索"),
        box(710, 70, 150, 52, "SQL 生成"),
        box(930, 70, 180, 52, "多层 SQL 校验"),

        # 第二行
        box(910, 300, 190, 52, "EXPLAIN + 执行"),
        box(680, 300, 150, 52, "结果校验"),
        box(430, 300, 170, 52, "自然语言回答", fill="#e8f5e9"),
        box(230, 300, 110, 52, "结束", fill="#e8f5e9"),

        # 主流程
        arrow([(190, 96), (245, 96)]),
        arrow([(430, 96), (485, 96)]),
        arrow([(650, 96), (705, 96)]),
        arrow([(860, 96), (925, 96)]),
        arrow([(1020, 122), (1020, 295)], "通过", (1030, 215), color="#2e7d32"),
        arrow([(910, 326), (835, 326)]),
        arrow([(680, 326), (605, 326)]),
        arrow([(430, 326), (345, 326)]),

        # 拒绝分支
        arrow(
            [(340, 122), (340, 200), (515, 200), (515, 295)],
            "拒绝/非查询",
            (350, 194),
        ),

        # 失败回边
        arrow(
            [(1020, 70), (1020, 35), (785, 35), (785, 65)],
            "失败",
            (880, 28),
        ),
        arrow(
            [(755, 300), (755, 250), (830, 250), (830, 127)],
            "空/异常/失败",
            (770, 243),
        ),

        "</svg>",
    ]

    path.write_text("\n".join(parts), encoding="utf-8")


def screenshot_svg(svg_path: Path, png_path: Path) -> bool:
    """用本机 Edge 把 SVG 转成 PNG；找不到 Edge 就跳过。"""
    candidates = [
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    edge = next((p for p in candidates if p.exists()), None)
    if edge is None:
        return False

    try:
        subprocess.run(
            [
                str(edge),
                "--headless",
                "--disable-gpu",
                "--no-sandbox",
                "--hide-scrollbars",
                "--force-device-scale-factor=1",
                "--window-size=1150,400",
                f"--screenshot={png_path}",
                svg_path.as_uri(),
            ],
            capture_output=True,
            timeout=30,
        )
    except Exception:
        return False

    # Edge 有时会先退出、稍后才写完图片
    for _ in range(20):
        if png_path.exists():
            return True
        time.sleep(0.25)
    return False


# ---------------------------------------------------------------- 运行


def run_question(question: str) -> None:
    print("\n" + "=" * 64)
    print(f"用户问题：{question}")

    result = graph.invoke(
        {
            "question": question,
            "allowed": False,
            "deny_reason": "",
            "schema": "",
            "sql": "",
            "sql_error": "",
            "columns": [],
            "result": [],
            "answer": "",
            "retry": 0,
        }
    )

    print(f"\n最终回答：{result['answer']}")


def main() -> None:
    init_db()

    # 生成流程图（SVG 本地生成，再用 Edge 转成 PNG）
    generate_flowchart_svg(FLOW_SVG)
    print(f"流程图已生成：{FLOW_SVG}")

    if screenshot_svg(FLOW_SVG, FLOW_PNG):
        print(f"流程图 PNG：{FLOW_PNG}")
    else:
        print("没有找到 Edge，直接用浏览器打开上面的 SVG 即可。")

    # 演示效果
    run_question("各部门的平均工资是多少？")
    run_question("帮我删除所有员工的数据")


if __name__ == "__main__":
    main()
