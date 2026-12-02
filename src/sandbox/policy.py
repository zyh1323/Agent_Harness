"""命令执行策略。

策略层只回答“允许、询问或拒绝”，不负责弹窗，也不负责启动进程。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class PolicyDecision(str, Enum):
    """命令策略的判定结果。"""

    ALLOW = "allow"
    ASK = "ask"
    DENY = "deny"


@dataclass(frozen=True, slots=True)
class PolicyResult:
    """命令策略返回的判定及原因。"""

    decision: PolicyDecision
    reason: str
    scope_key: str


class CommandPolicy:
    """基于 argv 的保守命令策略。

    只读命令可自动运行；未知命令、解释器和 shell 都需要人工审批。
    拒绝规则优先于允许规则。
    """

    _SAFE_GIT_SUBCOMMANDS = {"rev-parse", "ls-files"}
    _READ_ONLY_GIT_SUBCOMMANDS = {
        "status",
        "diff",
        "log",
        "show",
        "rev-parse",
        "ls-files",
    }
    _SAFE_SIMPLE_COMMANDS = {"pwd", "ls", "dir"}
    _DANGEROUS_RG_OPTIONS = {
        "--pre", "--pre-glob", "-z", "--search-zip", "--hidden",
        "-u", "-uu", "-uuu", "--no-ignore", "--no-ignore-vcs",
        "-L", "--follow",
    }
    _DANGEROUS_GIT_OPTIONS = {
        "--ext-diff", "--textconv", "--no-index", "--config-env",
        "--exec-path", "--output", "-c",
    }
    _SHELLS = {"bash", "sh", "zsh", "cmd", "cmd.exe", "powershell", "pwsh"}

    def evaluate(self, argv: list[str], cwd: Path, workspace: Path) -> PolicyResult:
        """判定一次命令执行。

        Args:
            argv: 不经过 shell 的参数数组。
            cwd: 命令工作目录。
            workspace: Agent 工作区根目录。

        Returns:
            策略判定结果。
        """
        if not argv or any("\0" in part for part in argv):
            return PolicyResult(PolicyDecision.DENY, "argv 为空或包含 NUL 字符", "invalid")
        try:
            cwd.resolve().relative_to(workspace.resolve())
        except ValueError:
            return PolicyResult(PolicyDecision.DENY, "工作目录越过 workspace 边界", "path_escape")
        executable_path = Path(argv[0])
        executable = executable_path.name.lower()
        # 仅凭 basename 信任 ``/workspace/git`` 会允许仓库内同名恶意程序
        # 冒充系统工具。上游 Codex 会单独评估陌生可执行文件身份。
        if executable_path.name != argv[0]:
            return PolicyResult(
                PolicyDecision.ASK,
                "带路径的可执行文件必须人工确认",
                f"exec-path:{executable}",
            )
        normalized = executable.removesuffix(".exe")
        if executable in self._SHELLS or normalized in self._SHELLS:
            return PolicyResult(PolicyDecision.ASK, "shell 可以执行任意复合命令", f"shell:{executable}")
        if normalized == "git":
            subcommand = argv[1].lower() if len(argv) > 1 else ""
            if subcommand in self._SAFE_GIT_SUBCOMMANDS and self.git_args_are_read_only(
                subcommand, argv[2:]
            ) and not self._arguments_escape_workspace(argv[2:], cwd, workspace):
                return PolicyResult(
                    PolicyDecision.ALLOW,
                    "已知只读 Git 子命令和参数",
                    f"read:git:{subcommand}",
                )
            return PolicyResult(
                PolicyDecision.ASK,
                "Git 子命令或参数可能执行 helper、写文件或读取仓库外路径",
                f"exec:git:{subcommand or 'unknown'}",
            )
        if normalized == "rg":
            if any(
                argument in self._DANGEROUS_RG_OPTIONS
                or any(argument.startswith(option + "=") for option in self._DANGEROUS_RG_OPTIONS)
                for argument in argv[1:]
            ):
                return PolicyResult(
                    PolicyDecision.ASK,
                    "rg 参数可能执行外部程序或跟随 workspace 外的符号链接",
                    "exec:rg:unsafe-option",
                )
            if self._arguments_escape_workspace(argv[1:], cwd, workspace):
                return PolicyResult(
                    PolicyDecision.ASK,
                    "只读命令参数可能访问 workspace 之外的路径",
                    "read-outside-workspace:rg",
                )
            if self._arguments_reference_sensitive_file(argv[1:]):
                return PolicyResult(
                    PolicyDecision.ASK,
                    "命令参数可能读取凭据文件",
                    "read-sensitive:rg",
                )
            return PolicyResult(PolicyDecision.ALLOW, "已知只读命令", "read:rg")
        if normalized in self._SAFE_SIMPLE_COMMANDS:
            if self._arguments_escape_workspace(argv[1:], cwd, workspace):
                return PolicyResult(
                    PolicyDecision.ASK,
                    "只读命令参数可能访问 workspace 之外的路径",
                    f"read-outside-workspace:{normalized}",
                )
            return PolicyResult(
                PolicyDecision.ALLOW, "已知只读命令", f"read:{normalized}"
            )
        # POSIX find 支持 -exec/-delete/-fprint 等副作用，不能按命令名自动放行。
        return PolicyResult(PolicyDecision.ASK, "未知命令可能产生副作用", f"exec:{executable}")

    @classmethod
    def git_args_are_read_only(cls, operation: str, args: list[str]) -> bool:
        """判断受支持 Git 子命令的附加参数是否仍保持只读。"""
        if operation not in cls._READ_ONLY_GIT_SUBCOMMANDS:
            return False
        for argument in args:
            lowered = argument.lower()
            path_value = argument.split("=", 1)[1] if "=" in argument else argument
            candidate_path = Path(path_value)
            if candidate_path.is_absolute() or ".." in candidate_path.parts:
                return False
            if lowered in cls._DANGEROUS_GIT_OPTIONS:
                return False
            if any(
                lowered.startswith(option + "=")
                for option in cls._DANGEROUS_GIT_OPTIONS
                if option.startswith("--")
            ):
                return False
        return True

    @staticmethod
    def _arguments_escape_workspace(args: list[str], cwd: Path, workspace: Path) -> bool:
        """保守识别命令参数中的绝对路径和 ``..`` 越界。"""
        root = workspace.resolve()
        for argument in args:
            candidates = [argument]
            if "=" in argument:
                candidates.append(argument.split("=", 1)[1])
            for candidate in candidates:
                path = Path(candidate)
                should_resolve = (
                    path.is_absolute()
                    or ".." in path.parts
                    or (cwd / path).exists()
                    or (cwd / path).is_symlink()
                )
                if not should_resolve:
                    continue
                resolved = path.resolve() if path.is_absolute() else (cwd / path).resolve()
                try:
                    resolved.relative_to(root)
                except ValueError:
                    return True
        return False

    @staticmethod
    def _arguments_reference_sensitive_file(args: list[str]) -> bool:
        """识别命令参数中显式出现的常见凭据文件名。"""
        for argument in args:
            value = argument.split("=", 1)[-1]
            name = Path(value).name.casefold()
            if (
                name == ".env"
                or name.startswith(".env.") and name != ".env.example"
                or name in {"credentials", "credentials.json", "id_rsa", "id_ed25519"}
                or Path(name).suffix in {".pem", ".key", ".p12", ".pfx"}
            ):
                return True
        return False
