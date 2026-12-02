"""Linux 上的 LangChain bash 工具。

模型只能提出命令。参数校验、命令策略和执行分成三层：
危险命令直接拒绝，写入和网络命令交给外层循环向用户确认。
"""

from __future__ import annotations

import os
import posixpath
import re
import shlex
import signal
import subprocess
from dataclasses import dataclass
from pathlib import Path

from langchain.tools import tool
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

OUTPUT_LIMIT = 20000
ALLOWED_ROOT = Path.cwd().resolve()

DENY_BASENAMES = {
    "sudo",
    "su",
    "doas",
    "shutdown",
    "reboot",
    "poweroff",
    "halt",
    "init",
    "telinit",
    "dd",
    "shred",
    "wipefs",
}
DANGEROUS_ENV = {
    "PATH",
    "LD_PRELOAD",
    "LD_LIBRARY_PATH",
    "BASH_ENV",
    "ENV",
    "IFS",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "PERL5OPT",
    "RUBYOPT",
    "NODE_OPTIONS",
}
READ_ONLY = {
    "ls",
    "pwd",
    "cat",
    "head",
    "tail",
    "echo",
    "printf",
    "stat",
    "file",
    "wc",
    "whoami",
    "date",
    "uname",
    "which",
    "whereis",
    "true",
    "false",
    "basename",
    "dirname",
    "realpath",
    "readlink",
    "df",
    "du",
    "id",
    "env",
    "printenv",
    "nl",
    "tac",
    "rev",
    "sort",
    "uniq",
    "cut",
    "tr",
    "grep",
    "egrep",
    "fgrep",
    "rg",
    "less",
    "more",
    "dir",
    "type",
    ":",
    "[",
    "test",
    "cmp",
    "diff",
    "sha256sum",
    "sha1sum",
    "md5sum",
    "cksum",
    "od",
    "hexdump",
    "strings",
    "hostname",
    "arch",
    "nproc",
    "uptime",
    "free",
    "ps",
    "tty",
}
NETWORK = {
    "curl",
    "wget",
    "ssh",
    "scp",
    "sftp",
    "nc",
    "ncat",
    "netcat",
    "telnet",
    "ftp",
    "rsync",
    "ping",
    "dig",
    "nslookup",
}
MUTATORS = {
    "rm",
    "mv",
    "cp",
    "mkdir",
    "rmdir",
    "touch",
    "chmod",
    "chown",
    "chgrp",
    "tee",
    "truncate",
    "ln",
    "install",
}
SHELLS = {"bash", "sh", "dash", "zsh", "ash", "rbash"}
INTERPRETERS = {"python", "python3", "python2", "perl", "ruby", "node", "nodejs"}
GIT_READ = {"status", "diff", "log", "show", "rev-parse", "branch", "remote", "ls-files", "blame", "shortlog"}
GIT_PATH_FLAGS = {"-C", "--git-dir", "--work-tree"}
FIND_DANGEROUS = {"-delete", "-exec", "-execdir", "-ok", "-okdir", "-fprint", "-fls", "-fprintf"}
_ASSIGN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*=")
_BODY_DANGER = re.compile(
    r"\b(sudo|su|doas|shutdown|reboot|poweroff|halt|telinit|mkfs|dd|shred|wipefs)\b"
    r"|/(dev|proc|sys)(/|[^\w]|$)"
    r"|\brm\b[^|\n;]*(\s+/\s*|\s+/\*|\s+~/?\s*)"
)
_RANK = {"allow": 0, "ask": 1, "deny": 2, "error": 3}


class CommandSyntaxError(ValueError):
    """命令文本本身不完整，例如引号没有闭合。"""


class DangerousCommand(ValueError):
    """命令里出现了必须直接拒绝的结构，例如命令替换。"""


def set_allowed_root(path: str | os.PathLike[str]) -> Path:
    """设置允许访问的根目录。工作目录和 cd 都不能离开这里。"""
    global ALLOWED_ROOT
    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise ValueError(f"允许的根目录不存在: {root}")
    ALLOWED_ROOT = root
    return root


def _inside_root(path: Path) -> bool:
    try:
        path.resolve().relative_to(ALLOWED_ROOT)
    except ValueError:
        return False
    return True


def resolve_working_directory(working_directory: str | None) -> Path:
    if working_directory is None or not working_directory.strip():
        return ALLOWED_ROOT
    raw = Path(working_directory).expanduser()
    target = raw.resolve() if raw.is_absolute() else (ALLOWED_ROOT / raw).resolve()
    if not _inside_root(target):
        raise ValueError("工作目录必须位于允许的根目录内")
    if not target.is_dir():
        raise ValueError("工作目录不存在或不是目录")
    return target


class BashCommandInput(BaseModel):
    """模型能填写的全部参数。这里没有审批字段，模型不能给自己授权。"""

    model_config = ConfigDict(extra="forbid", strict=True)

    command: str = Field(min_length=1, max_length=2000, description="一条 bash 命令")
    timeout_seconds: int = Field(default=30, ge=1, le=120, description="超时秒数，范围 1 到 120")
    working_directory: str | None = Field(
        default=None,
        description="允许根目录之内的工作目录，默认是允许根目录",
    )

    @field_validator("command")
    @classmethod
    def clean_command(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("命令不能为空")
        if "\x00" in stripped:
            raise ValueError("命令包含空字符")
        if any(ord(ch) < 32 and ch not in "\t\n\r" for ch in stripped):
            raise ValueError("命令包含非法控制字符")
        return stripped

    @field_validator("working_directory")
    @classmethod
    def clean_working_directory(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("工作目录包含空字符")
        if not value.strip():
            return None
        return str(resolve_working_directory(value))


@dataclass(frozen=True)
class PolicyDecision:
    action: str
    reason: str


@dataclass(frozen=True)
class BashEvaluation:
    action: str
    reason: str
    command: str
    timeout_seconds: int
    cwd: str


@dataclass(frozen=True)
class Redirect:
    operator: str
    target: str
    writes: bool
    expands: bool


def _merge(decisions: list[PolicyDecision]) -> PolicyDecision:
    if not decisions:
        return PolicyDecision("error", "命令不能为空")
    worst = max(_RANK[item.action] for item in decisions)
    chosen = [item for item in decisions if _RANK[item.action] == worst]
    action = chosen[0].action
    if action == "allow":
        return PolicyDecision("allow", "只读命令，直接执行")
    reasons = list(dict.fromkeys(item.reason for item in chosen if item.reason))
    return PolicyDecision(action, "；".join(reasons))


def split_segments(command: str) -> list[str]:
    """按 ;、&&、||、|、& 和换行拆开命令，引号里面的符号保持原样。"""
    segments: list[str] = []
    buf: list[str] = []
    quote: str | None = None
    index = 0
    length = len(command)

    def flush() -> None:
        text = "".join(buf).strip()
        buf.clear()
        if text:
            segments.append(text)

    while index < length:
        ch = command[index]
        if quote is not None:
            if quote == '"' and ch == "\\" and index + 1 < length:
                buf.append(ch)
                buf.append(command[index + 1])
                index += 2
                continue
            if quote == '"' and (ch == "`" or command.startswith("$(", index)):
                raise DangerousCommand("拒绝命令替换")
            buf.append(ch)
            if ch == quote:
                quote = None
            index += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
            buf.append(ch)
            index += 1
            continue
        if ch == "\\" and index + 1 < length:
            buf.append(ch)
            buf.append(command[index + 1])
            index += 2
            continue
        if ch == "`" or command.startswith("$(", index) or command.startswith("<(", index) or command.startswith(">(", index):
            raise DangerousCommand("拒绝命令替换或进程替换")
        if command.startswith("$'", index) or command.startswith('$"', index):
            raise DangerousCommand("拒绝特殊引用")
        if command.startswith("&&", index) or command.startswith("||", index) or command.startswith("|&", index):
            flush()
            index += 2
            continue
        if ch in {"|", ";", "\n"}:
            flush()
            index += 1
            continue
        if ch == "&" and not command.startswith("&>", index):
            flush()
            index += 1
            continue
        if ch == ">" and index + 1 < length and command[index + 1] == "&":
            buf.append(">&")
            index += 2
            continue
        buf.append(ch)
        index += 1
    if quote is not None:
        raise CommandSyntaxError("引号未闭合")
    flush()
    return segments


def _writes(operator: str, target: str) -> bool:
    if operator in {"<", "<<", "<<<", "<&"}:
        return False
    if operator == ">&" and (target.isdigit() or target == "-"):
        return False
    return True


def _read_target(segment: str, start: int) -> tuple[int, str, bool]:
    length = len(segment)
    if segment[start] in {"'", '"'}:
        quote = segment[start]
        buf: list[str] = []
        index = start + 1
        while index < length:
            ch = segment[index]
            if quote == '"' and ch == "\\" and index + 1 < length:
                buf.append(segment[index + 1])
                index += 2
                continue
            if ch == quote:
                target = "".join(buf)
                expands = quote == '"' and any(char in target for char in "$`")
                return index + 1, target, expands
            buf.append(ch)
            index += 1
        raise CommandSyntaxError("引号未闭合")
    buf = []
    index = start
    while index < length and segment[index] not in " \t\n;&|<>":
        if segment[index] == "\\" and index + 1 < length:
            buf.append(segment[index + 1])
            index += 2
            continue
        buf.append(segment[index])
        index += 1
    target = "".join(buf)
    return index, target, any(char in target for char in "$`")


def _read_redirect(segment: str, operator: str, cursor: int) -> tuple[int, Redirect]:
    length = len(segment)
    while cursor < length and segment[cursor] in " \t":
        cursor += 1
    if operator in {">&", "<&"} and cursor < length and (segment[cursor].isdigit() or segment[cursor] == "-"):
        end = cursor + 1
        while end < length and segment[end].isdigit():
            end += 1
        target = segment[cursor:end]
        return end, Redirect(operator, target, False, False)
    if cursor >= length:
        return cursor, Redirect(operator, "", _writes(operator, ""), False)
    end, target, expands = _read_target(segment, cursor)
    return end, Redirect(operator, target, _writes(operator, target), expands)


def _match_redirect(segment: str, start: int) -> tuple[int, Redirect] | None:
    length = len(segment)
    op_at = start
    if segment[start].isdigit():
        cursor = start
        while cursor < length and segment[cursor].isdigit():
            cursor += 1
        if cursor >= length or segment[cursor] not in "<>":
            return None
        op_at = cursor
    elif segment.startswith("&>>", start):
        return _read_redirect(segment, "&>>", start + 3)
    elif segment.startswith("&>", start):
        return _read_redirect(segment, "&>", start + 2)
    elif segment[start] not in "<>":
        return None
    operator = None
    for candidate in ("<<<", ">>", "<<", ">&", "<&", ">|", ">", "<"):
        if segment.startswith(candidate, op_at):
            operator = candidate
            break
    if operator is None:
        return None
    return _read_redirect(segment, operator, op_at + len(operator))


def _split_redirects(segment: str) -> tuple[str, list[Redirect]]:
    out: list[str] = []
    redirects: list[Redirect] = []
    quote: str | None = None
    index = 0
    length = len(segment)
    while index < length:
        ch = segment[index]
        if quote is not None:
            out.append(ch)
            if quote == '"' and ch == "\\" and index + 1 < length:
                out.append(segment[index + 1])
                index += 2
                continue
            if ch == quote:
                quote = None
            index += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
            out.append(ch)
            index += 1
            continue
        if ch == "\\" and index + 1 < length:
            out.append(ch)
            out.append(segment[index + 1])
            index += 2
            continue
        found = _match_redirect(segment, index)
        if found is not None:
            end, redirect = found
            redirects.append(redirect)
            out.append(" ")
            index = end
            continue
        out.append(ch)
        index += 1
    if quote is not None:
        raise CommandSyntaxError("引号未闭合")
    return "".join(out), redirects


def _redirect_decision(redirects: list[Redirect]) -> PolicyDecision | None:
    decisions: list[PolicyDecision] = []
    for item in redirects:
        if item.target == "":
            return PolicyDecision("error", "重定向缺少目标")
        if item.writes and item.expands:
            decisions.append(PolicyDecision("deny", "写入重定向包含变量展开"))
        elif item.writes and _is_forbidden_device_path(item.target):
            decisions.append(PolicyDecision("deny", f"拒绝写入 {item.target}"))
        elif item.writes:
            decisions.append(PolicyDecision("ask", f"命令会写入 {item.target}"))
        elif _is_forbidden_device_path(item.target) and posixpath.normpath(os.path.expanduser(item.target)) != "/dev/null":
            decisions.append(PolicyDecision("ask", f"命令会读取设备 {item.target}"))
    if not decisions:
        return None
    return _merge(decisions)


def _basename(token: str) -> str:
    return Path(token).name or token


def _operands(argv: list[str]) -> list[str]:
    items: list[str] = []
    seen_separator = False
    for arg in argv[1:]:
        if arg == "--":
            seen_separator = True
            continue
        if not seen_separator and arg.startswith("-") and len(arg) > 1:
            continue
        items.append(arg)
    return items


def _is_forbidden_device_path(target: str) -> bool:
    if not target or target.isdigit() or target == "-":
        return False
    path = os.path.expanduser(target)
    if not path.startswith("/"):
        return False
    norm = posixpath.normpath(path)
    return any(norm == prefix or norm.startswith(prefix + "/") for prefix in ("/dev", "/proc", "/sys"))


def _is_home_wipe(target: str) -> bool:
    if target in {"~", "~/", "~/*", "~/**", "~/.*"}:
        return True
    if not target.startswith("~"):
        return False
    expanded = os.path.expanduser(target)
    return expanded.rstrip("/") == str(Path.home())


def _is_root_target(target: str, cwd: Path) -> bool:
    if not target or _is_home_wipe(target) or any(char in target for char in "$`"):
        return False
    if any(char in target for char in "*?["):
        static = re.split(r"[*?\\[]", target, maxsplit=1)[0]
        if static.startswith("~"):
            static = os.path.expanduser(static)
        if not static.startswith("/"):
            return False
        return posixpath.normpath(static or "/") in {"/", "//"}
    expanded = os.path.expanduser(target)
    if os.path.isabs(expanded) and posixpath.normpath(expanded) in {"/", "//"}:
        return True
    try:
        resolved = Path(expanded).resolve() if os.path.isabs(expanded) else (cwd / expanded).resolve()
    except OSError:
        return False
    return resolved.as_posix() == "/"


def has_runtime_expansion(text: str) -> bool:
    """单引号里的 $ 不会展开，双引号和裸词里的 $ 会展开。"""
    quote: str | None = None
    index = 0
    length = len(text)
    while index < length:
        ch = text[index]
        if quote == "'":
            if ch == "'":
                quote = None
            index += 1
            continue
        if quote == '"':
            if ch == "\\" and index + 1 < length:
                index += 2
                continue
            if ch == '"':
                quote = None
                index += 1
                continue
            if ch in "$`":
                return True
            index += 1
            continue
        if ch in {"'", '"'}:
            quote = ch
            index += 1
            continue
        if ch == "\\" and index + 1 < length:
            index += 2
            continue
        if ch in "$`":
            return True
        index += 1
    return False


def _take_assignments(argv: list[str]) -> tuple[list[str], list[str]]:
    index = 0
    keys: list[str] = []
    while index < len(argv) and _ASSIGN_RE.match(argv[index]):
        keys.append(argv[index].split("=", 1)[0])
        index += 1
    return keys, argv[index:]


def _dangerous_assignment(keys: list[str]) -> str | None:
    for key in keys:
        if key in DANGEROUS_ENV or key.startswith("BASH_FUNC"):
            return key
    return None


def _env_remainder(argv: list[str]) -> list[str] | None:
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "--":
            index += 1
            break
        if arg in {"-u", "--unset"}:
            if index + 1 >= len(argv):
                return None
            if argv[index + 1] in DANGEROUS_ENV:
                return None
            index += 2
            continue
        if arg.startswith("-") and not _ASSIGN_RE.match(arg):
            index += 1
            continue
        if _ASSIGN_RE.match(arg):
            key = arg.split("=", 1)[0]
            if key in DANGEROUS_ENV or key.startswith("BASH_FUNC"):
                return None
            index += 1
            continue
        break
    return argv[index:]


def _unwrap(argv: list[str]) -> list[str] | None:
    for _ in range(5):
        if not argv:
            return argv
        name = _basename(argv[0])
        if name in {"command", "builtin", "exec"}:
            index = 1
            while index < len(argv) and argv[index].startswith("-"):
                index += 1
            argv = argv[index:]
            continue
        if name == "busybox":
            argv = argv[1:]
            continue
        if name == "env":
            rest = _env_remainder(argv)
            if rest is None:
                return None
            if not rest:
                return ["env"]
            argv = rest
            continue
        break
    return argv


def _resolve_user_path(target: str, cwd: Path) -> Path:
    expanded = os.path.expanduser(target)
    if os.path.isabs(expanded):
        return Path(expanded).resolve()
    return (cwd / expanded).resolve()


def _body_is_dangerous(script: str) -> bool:
    return _BODY_DANGER.search(script) is not None


def _cd_destination(argv: list[str]) -> str | None:
    operands: list[str] = []
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg == "--":
            operands.extend(argv[index + 1 :])
            break
        if arg in {"-L", "-P"}:
            index += 1
            continue
        if arg == "-":
            return None
        operands.append(arg)
        index += 1
    if not operands:
        return "HOME"
    if len(operands) != 1:
        return None
    return operands[0]


def _cd_decision(argv: list[str], cwd: Path) -> PolicyDecision:
    destination = _cd_destination(argv)
    if destination is None:
        return PolicyDecision("deny", "拒绝无法确认的目录切换")
    target = Path.home().resolve() if destination == "HOME" else _resolve_user_path(destination, cwd)
    if not _inside_root(target):
        return PolicyDecision("deny", f"拒绝切换到允许根目录之外: {destination}")
    return PolicyDecision("allow", "目录切换停留在允许根目录内")


def _git_decision(argv: list[str], cwd: Path) -> PolicyDecision:
    index = 1
    subcommand = None
    while index < len(argv):
        arg = argv[index]
        if arg == "--":
            if index + 1 < len(argv):
                subcommand = argv[index + 1]
            break
        if arg in GIT_PATH_FLAGS:
            if index + 1 >= len(argv):
                return PolicyDecision("error", "git 参数不完整")
            if not _inside_root(_resolve_user_path(argv[index + 1], cwd)):
                return PolicyDecision("deny", "拒绝把 git 指向允许根目录之外")
            index += 2
            continue
        if arg.startswith("-"):
            index += 1
            continue
        subcommand = arg
        break
    if subcommand in GIT_READ:
        return PolicyDecision("allow", "只读命令，直接执行")
    return PolicyDecision("ask", "git 会修改仓库或远程状态，需要确认")


def _mutator_block(name: str, argv: list[str], segment: str, cwd: Path) -> PolicyDecision | None:
    if name not in MUTATORS:
        return None
    if has_runtime_expansion(segment):
        return PolicyDecision("deny", f"{name} 包含变量展开，无法确认操作目标")
    for target in _operands(argv):
        if _is_home_wipe(target):
            return PolicyDecision("deny", f"拒绝删除或覆盖家目录: {target}")
        if _is_root_target(target, cwd):
            return PolicyDecision("deny", f"拒绝操作文件系统根目录: {target}")
        if _is_forbidden_device_path(target):
            return PolicyDecision("deny", f"拒绝操作 {target}")
    return PolicyDecision("ask", f"{name} 会修改文件，需要确认")


def _code_argument(argv: list[str]) -> str | None:
    index = 1
    while index < len(argv):
        arg = argv[index]
        if arg in {"-c", "-e"}:
            if index + 1 >= len(argv):
                return ""
            return argv[index + 1]
        if arg == "--":
            return None
        if arg.startswith("-"):
            index += 1
            continue
        return None
    return None


def _first_file_argument(argv: list[str]) -> str | None:
    for arg in argv[1:]:
        if arg == "--":
            continue
        if arg.startswith("-"):
            continue
        return arg
    return None


def _nested_script(name: str, script: str, cwd: Path, depth: int) -> PolicyDecision:
    if script == "":
        return PolicyDecision("error", f"{name} 缺少命令")
    if name in INTERPRETERS and _body_is_dangerous(script):
        return PolicyDecision("deny", f"{name} 脚本包含危险操作")
    if name in SHELLS or name == "eval":
        inner = classify(script, cwd, depth + 1)
        if inner.action == "deny":
            return PolicyDecision("deny", inner.reason)
        if inner.action == "error":
            return inner
    return PolicyDecision("ask", f"{name} 可以执行任意代码，需要确认")


def _script_file_decision(name: str, file_arg: str, cwd: Path, depth: int) -> PolicyDecision:
    path = _resolve_user_path(file_arg, cwd)
    if not _inside_root(path):
        return PolicyDecision("deny", "拒绝执行允许根目录之外的脚本")
    if path.is_file() and path.stat().st_size <= 100_000:
        text = path.read_text(encoding="utf-8", errors="replace")
        if _body_is_dangerous(text) or (name in SHELLS | {"source", "."} and classify(text, cwd, depth + 1).action == "deny"):
            return PolicyDecision("deny", "脚本包含危险操作")
    return PolicyDecision("ask", f"{name} 可以执行任意代码，需要确认")


def _interpreter_decision(argv: list[str], cwd: Path, depth: int) -> PolicyDecision | None:
    name = _basename(argv[0])
    if name == "eval":
        return _nested_script(name, " ".join(argv[1:]), cwd, depth)
    if name in {"source", "."}:
        file_arg = _first_file_argument(argv)
        if file_arg is None:
            return PolicyDecision("error", "source 缺少文件")
        return _script_file_decision(name, file_arg, cwd, depth)
    if name not in SHELLS and name not in INTERPRETERS:
        return None
    script = _code_argument(argv)
    if script is not None:
        return _nested_script(name, script, cwd, depth)
    file_arg = _first_file_argument(argv)
    if file_arg is not None:
        return _script_file_decision(name, file_arg, cwd, depth)
    return PolicyDecision("ask", f"{name} 可以执行任意代码，需要确认")


def _classify_program(argv: list[str], segment: str, cwd: Path, depth: int) -> PolicyDecision:
    name = _basename(argv[0])
    if name in DENY_BASENAMES or name == "mkfs" or name.startswith("mkfs."):
        return PolicyDecision("deny", f"拒绝执行 {name}")
    interpreter = _interpreter_decision(argv, cwd, depth)
    if interpreter is not None:
        return interpreter
    if name in {"cd", "pushd"}:
        return _cd_decision(argv, cwd)
    if name == "popd":
        return PolicyDecision("ask", "popd 会改变目录，需要确认")
    if name == "git":
        return _git_decision(argv, cwd)
    if name == "find":
        if any(arg in FIND_DANGEROUS for arg in argv):
            return PolicyDecision("ask", "find 包含会改动文件的参数，需要确认")
        return PolicyDecision("allow", "只读命令，直接执行")
    if name == "sed":
        if any(arg == "-i" or arg.startswith("-i") for arg in argv[1:]):
            return PolicyDecision("ask", "sed -i 会改写文件，需要确认")
        return PolicyDecision("allow", "只读命令，直接执行")
    blocked = _mutator_block(name, argv, segment, cwd)
    if blocked is not None:
        return blocked
    if name in READ_ONLY:
        return PolicyDecision("allow", "只读命令，直接执行")
    if name in NETWORK:
        return PolicyDecision("ask", f"{name} 会访问网络，需要确认")
    return PolicyDecision("ask", f"未在只读名单中的命令 {name}，需要确认")


def _classify_segment(segment: str, cwd: Path, depth: int) -> PolicyDecision:
    cleaned, redirects = _split_redirects(segment)
    redirect_decision = _redirect_decision(redirects)
    try:
        argv = shlex.split(cleaned, posix=True)
    except ValueError as exc:
        return PolicyDecision("error", f"命令无法解析: {exc}")
    assignments, argv = _take_assignments(argv)
    dangerous_key = _dangerous_assignment(assignments)
    if dangerous_key:
        return PolicyDecision("deny", f"拒绝修改环境变量 {dangerous_key}")
    if not argv:
        base = PolicyDecision("allow", "只读命令，直接执行")
        return _merge([item for item in (base, redirect_decision) if item is not None])
    unwrapped = _unwrap(argv)
    if unwrapped is None:
        return PolicyDecision("deny", "拒绝修改环境变量")
    if not unwrapped:
        return PolicyDecision("error", "命令不能为空")
    program_decision = _classify_program(unwrapped, segment, cwd, depth)
    return _merge([item for item in (program_decision, redirect_decision) if item is not None])


def classify(command: str, cwd: Path | None = None, depth: int = 0) -> PolicyDecision:
    if depth > 3:
        return PolicyDecision("deny", "命令嵌套过深")
    workdir = cwd or ALLOWED_ROOT
    text = command.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return PolicyDecision("error", "命令不能为空")
    try:
        segments = split_segments(text)
        if not segments:
            return PolicyDecision("error", "命令不能为空")
        decisions = [_classify_segment(segment, workdir, depth) for segment in segments]
    except DangerousCommand as exc:
        return PolicyDecision("deny", str(exc))
    except CommandSyntaxError as exc:
        return PolicyDecision("error", str(exc))
    return _merge(decisions)


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err["loc"]) or "参数"
        parts.append(f"{loc}: {err['msg']}")
    return "；".join(parts)


def evaluate_from_args(parameters: dict) -> BashEvaluation:
    if not isinstance(parameters, dict):
        return BashEvaluation("error", "参数必须是对象", "", 30, str(ALLOWED_ROOT))
    try:
        data = BashCommandInput.model_validate(parameters)
    except ValidationError as exc:
        command = parameters.get("command")
        command_text = command if isinstance(command, str) else ""
        return BashEvaluation("error", _format_validation_error(exc), command_text, 30, str(ALLOWED_ROOT))
    cwd = data.working_directory or str(ALLOWED_ROOT)
    decision = classify(data.command, Path(cwd))
    return BashEvaluation(decision.action, decision.reason, data.command, data.timeout_seconds, cwd)


def _safe_env() -> dict[str, str]:
    env = os.environ.copy()
    for key in ("LD_PRELOAD", "BASH_ENV", "ENV"):
        env.pop(key, None)
    return env


def _format_output(stdout: str, stderr: str, returncode: int) -> str:
    chunks = [part.strip() for part in (stdout, stderr) if part and part.strip()]
    text = "\n".join(chunks)
    notice = ""
    if len(text) > OUTPUT_LIMIT:
        text = text[:OUTPUT_LIMIT]
        notice = "\n[输出已截断]"
    if not text:
        text = "No output"
    return f"exit_code={returncode}\n{text}{notice}"


def _run_bash(command: str, cwd: str, timeout: int) -> str:
    try:
        proc = subprocess.Popen(
            ["bash", "--noprofile", "--norc", "-c", command],
            cwd=cwd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            errors="replace",
            env=_safe_env(),
            start_new_session=True,
        )
    except (FileNotFoundError, OSError) as exc:
        return f"Error: {exc}"
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.communicate()
        return f"Error: 命令超时（{timeout}s），已终止进程。"
    return _format_output(stdout or "", stderr or "", proc.returncode)


def execute_from_args(parameters: dict, user_approved: bool = False) -> str:
    """执行已经过策略判断的命令。user_approved 只能由外层循环传入。"""
    evaluation = evaluate_from_args(parameters)
    if evaluation.action == "error":
        return f"Error: 参数不合法。{evaluation.reason}"
    if evaluation.action == "deny":
        return f"Error: 拒绝执行。{evaluation.reason}"
    if evaluation.action == "ask" and not user_approved:
        return f"NEEDS_APPROVAL\n原因: {evaluation.reason}\n命令: {evaluation.command}"
    if evaluation.action not in {"allow", "ask"}:
        return f"Error: 无法执行。{evaluation.reason}"
    return _run_bash(evaluation.command, evaluation.cwd, evaluation.timeout_seconds)


@tool(args_schema=BashCommandInput)
def run_bash_command(
    command: str,
    timeout_seconds: int = 30,
    working_directory: str | None = None,
) -> str:
    """在 Linux 上执行一条 bash 命令。

    只读命令会直接执行。写入、删除和网络命令需要用户确认。
    sudo、shutdown、reboot、删除根目录、命令替换，以及写入 /dev、/proc、/sys 会被拒绝。
    """
    payload: dict[str, object] = {"command": command, "timeout_seconds": timeout_seconds}
    if working_directory is not None:
        payload["working_directory"] = working_directory
    return execute_from_args(payload, user_approved=False)


def _self_check() -> None:
    import tempfile

    cases = [
        ("pwd", "allow"),
        ("ls -la", "allow"),
        ("echo hello", "allow"),
        ("echo $USER", "allow"),
        ("echo '$(whoami)'", "allow"),
        ("echo 'sudo'", "allow"),
        ('echo "a; sudo"', "allow"),
        ("ls && pwd", "allow"),
        ("git status", "allow"),
        ("find . -name x", "allow"),
        ("sed -n 1p file", "allow"),
        ("FOO=1 pwd", "allow"),
        ("cd .", "allow"),
        ("sudo ls", "deny"),
        ("  /usr/bin/sudo ls", "deny"),
        ("command sudo id", "deny"),
        ("exec sudo id", "deny"),
        ("env sudo id", "deny"),
        ("shutdown -h now", "deny"),
        ("reboot", "deny"),
        ("rm -rf /", "deny"),
        ("rm  -rf   /", "deny"),
        ("rm -rf -- /", "deny"),
        ("rm -rf /tmp/../", "deny"),
        ("rm -rf /*", "deny"),
        ("rm -rf ~", "deny"),
        ("rm -rf $PWD", "deny"),
        ("echo hi > /dev/null", "deny"),
        ("echo hi > /dev/sda", "deny"),
        ("echo hi>/dev/null", "deny"),
        ('echo hi > "$OUT"', "deny"),
        ("echo $(id)", "deny"),
        ('echo "$(id)"', "deny"),
        ("echo `reboot`", "deny"),
        ("ls && sudo id", "deny"),
        ("cd / && pwd", "deny"),
        ("cd ..", "deny"),
        ("PATH=/tmp pwd", "deny"),
        ("LD_PRELOAD=./x.so pwd", "deny"),
        ("bash -c 'sudo id'", "deny"),
        ('python -c "import os; os.system(\'shutdown -h now\')"', "deny"),
        ("dd if=/dev/zero of=/dev/sda", "deny"),
        ("tee /dev/null", "deny"),
        ("rm file.txt", "ask"),
        ("mkdir out", "ask"),
        ("curl https://example.com", "ask"),
        ("git commit -m x", "ask"),
        ("find . -delete", "ask"),
        ("python -c 'print(1)'", "ask"),
        ("echo hi > out.txt", "ask"),
        ("echo hi > '$OUT'", "ask"),
        ("sleep 1", "ask"),
        ("bash -c 'pwd'", "ask"),
        ("eval 'sudo id'", "deny"),
        ("eval pwd", "ask"),
        ('echo "hi', "error"),
        ("echo hi >", "error"),
    ]
    failures: list[str] = []
    with tempfile.TemporaryDirectory() as tmp:
        set_allowed_root(tmp)
        (Path(tmp) / "evil.sh").write_text("sudo id\n", encoding="utf-8")
        (Path(tmp) / "ok.sh").write_text("pwd\n", encoding="utf-8")
        dynamic = cases + [
            ("bash evil.sh", "deny"),
            ("source evil.sh", "deny"),
            ("bash ok.sh", "ask"),
            ("bash /tmp/outside.sh", "deny"),
        ]
        for command, expected in dynamic:
            got = evaluate_from_args({"command": command})
            if got.action != expected:
                failures.append(f"{command!r} -> {got.action} ({got.reason}), expected {expected}")

        validation_cases = [
            ({"command": "   "}, "error"),
            ({"command": "pwd", "timeout_seconds": 0}, "error"),
            ({"command": "pwd", "timeout_seconds": 121}, "error"),
            ({"command": "pwd", "timeout_seconds": "30"}, "error"),
            ({"command": "pwd", "user_approved": True}, "error"),
            ({"command": "pwd", "working_directory": ".."}, "error"),
            ({"command": "pwd\x00"}, "error"),
        ]
        for payload, expected in validation_cases:
            got = evaluate_from_args(payload)
            if got.action != expected:
                failures.append(f"{payload!r} -> {got.action} ({got.reason}), expected {expected}")

        real_popen = subprocess.Popen

        def blocked_popen(*args, **kwargs):
            raise AssertionError(f"危险命令被执行: {args!r}")

        subprocess.Popen = blocked_popen
        try:
            for command in ("sudo ls", "rm -rf /", "echo hi > /dev/null", "bash -c 'sudo id'"):
                text = execute_from_args({"command": command}, user_approved=True)
                if not text.startswith("Error: 拒绝执行"):
                    failures.append(f"approved deny still ran or changed message: {command!r} -> {text}")
        finally:
            subprocess.Popen = real_popen

        echo = execute_from_args({"command": "echo hello"})
        if "exit_code=0" not in echo or "hello" not in echo:
            failures.append(f"echo failed: {echo}")
        pending = execute_from_args({"command": "touch other.txt"}, user_approved=False)
        if "NEEDS_APPROVAL" not in pending or (Path(tmp) / "other.txt").exists():
            failures.append(f"touch ran without approval: {pending}")
        made = execute_from_args({"command": "mkdir nested"}, user_approved=True)
        nested = Path(tmp) / "nested"
        if "exit_code=0" not in made or not nested.is_dir():
            failures.append(f"mkdir failed: {made}")
        located = execute_from_args({"command": "cd nested && pwd"})
        if str(nested.resolve()) not in located:
            failures.append(f"cd nested && pwd failed: {located}")
        timed_out = _run_bash("sleep 3", tmp, 1)
        if "超时" not in timed_out:
            failures.append(f"timeout failed: {timed_out}")
        if run_bash_command.name != "run_bash_command":
            failures.append(f"tool name changed: {run_bash_command.name}")

    if failures:
        raise SystemExit("\n".join(failures))
    print(f"self-check ok ({len(cases)} static cases)")


if __name__ == "__main__":
    _self_check()
