"""本地与 Docker 进程执行后端。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
import os
from pathlib import Path
import shutil
import signal
from typing import Protocol
from uuid import uuid4


OutputHandler = Callable[[str, str], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class ProcessResult:
    """一次进程执行的完整结果。"""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    stdout_truncated: bool = False
    stderr_truncated: bool = False


class _BoundedOutput:
    """保留固定大小的输出头尾，避免子进程耗尽 harness 内存。"""

    def __init__(self, limit: int = 1_000_000, preserve_tail: int = 65_536) -> None:
        self.limit = max(limit, 1)
        self.tail_limit = min(max(preserve_tail, 0), self.limit // 2)
        self.head_limit = self.limit - self.tail_limit
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0

    @property
    def truncated(self) -> bool:
        """是否丢弃过输出字节。"""
        return self.total > len(self.head) + len(self.tail)

    def append(self, chunk: bytes) -> None:
        """追加字节并保持有界存储。"""
        self.total += len(chunk)
        if not self.tail and len(self.head) + len(chunk) <= self.limit:
            self.head.extend(chunk)
            return
        if not self.tail:
            initial = bytes(self.head) + chunk
            self.head = bytearray(initial[: self.head_limit])
            self.tail = (
                bytearray(initial[-self.tail_limit :])
                if self.tail_limit
                else bytearray()
            )
            return
        if self.tail_limit:
            self.tail = bytearray((bytes(self.tail) + chunk)[-self.tail_limit :])

    def text(self) -> str:
        """解码当前头尾并插入截断标记。"""
        head = bytes(self.head).decode(errors="replace")
        if not self.truncated:
            return head
        removed = self.total - len(self.head) - len(self.tail)
        tail = bytes(self.tail).decode(errors="replace")
        return f"{head}\n... 进程输出已截断 {removed} 个字节 ...\n{tail}"


class ProcessExecutor(Protocol):
    """ShellTool 依赖的进程执行协议。"""

    async def execute(
        self,
        argv: list[str],
        cwd: Path,
        workspace: Path,
        timeout_seconds: float,
        on_output: OutputHandler | None = None,
    ) -> ProcessResult:
        """执行一个不经过 shell 的命令。"""
        ...


async def _run_process(
    argv: list[str],
    cwd: Path,
    timeout_seconds: float,
    env: dict[str, str] | None = None,
    on_output: OutputHandler | None = None,
    process_group: bool = False,
) -> ProcessResult:
    """以可取消、可超时的方式执行子进程。

    Args:
        argv: 可执行文件及参数。
        cwd: 工作目录。
        timeout_seconds: 超时秒数。
        env: 可选环境变量。
        on_output: stdout/stderr 增量回调。

    Returns:
        进程退出码和标准输出。
    """
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=process_group and os.name != "nt",
        creationflags=(
            0x00000200
            if process_group and os.name == "nt"
            else 0
        ),
    )
    stdout_parts = _BoundedOutput()
    stderr_parts = _BoundedOutput()
    streamed_bytes = {"stdout": 0, "stderr": 0}
    stream_limit = 1_000_000
    stream_truncation_reported = {"stdout": False, "stderr": False}

    async def drain(reader: asyncio.StreamReader | None, channel: str, target: _BoundedOutput) -> None:
        """持续读取单个进程输出流。"""
        if reader is None:
            return
        decoder = __import__("codecs").getincrementaldecoder("utf-8")(
            errors="replace"
        )
        while True:
            chunk = await reader.read(4096)
            if not chunk:
                remainder = decoder.decode(b"", final=True)
                if remainder and on_output is not None:
                    await on_output(channel, remainder)
                return
            target.append(chunk)
            if on_output is not None:
                remaining = max(stream_limit - streamed_bytes[channel], 0)
                if remaining:
                    visible = chunk[:remaining]
                    streamed_bytes[channel] += len(visible)
                    decoded = decoder.decode(visible, final=False)
                    if decoded:
                        await on_output(channel, decoded)
                if len(chunk) > remaining and not stream_truncation_reported[channel]:
                    stream_truncation_reported[channel] = True
                    await on_output(channel, "\n... 流式输出已达到 1000000 字节上限 ...\n")

    readers = [
        asyncio.create_task(drain(process.stdout, "stdout", stdout_parts)),
        asyncio.create_task(drain(process.stderr, "stderr", stderr_parts)),
    ]
    timed_out = False

    async def terminate_process() -> None:
        """终止直接进程及其进程组，并有界等待管道关闭。"""
        if process.returncode is None:
            try:
                if process_group and os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                elif process_group and os.name == "nt":
                    killer = await asyncio.create_subprocess_exec(
                        "taskkill", "/PID", str(process.pid), "/T", "/F",
                        stdin=asyncio.subprocess.DEVNULL,
                        stdout=asyncio.subprocess.DEVNULL,
                        stderr=asyncio.subprocess.DEVNULL,
                    )
                    await asyncio.wait_for(killer.wait(), 5)
                else:
                    process.kill()
            except (OSError, ProcessLookupError, TimeoutError):
                if process.returncode is None:
                    process.kill()
        try:
            await asyncio.wait_for(process.wait(), 5)
        except TimeoutError:
            pass

    try:
        await asyncio.wait_for(process.wait(), timeout_seconds)
    except TimeoutError:
        timed_out = True
        await terminate_process()
    except asyncio.CancelledError:
        await terminate_process()
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
        raise
    try:
        await asyncio.wait_for(
            asyncio.gather(*readers, return_exceptions=True), 5
        )
    except TimeoutError:
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, return_exceptions=True)
    return ProcessResult(
        -1 if timed_out else int(process.returncode or 0),
        stdout_parts.text(),
        stderr_parts.text(),
        timed_out=timed_out,
        stdout_truncated=stdout_parts.truncated,
        stderr_truncated=stderr_parts.truncated,
    )


class LocalExecutor:
    """直接以当前操作系统用户运行命令的后端。

    该后端不是安全沙箱，只适合受信任或一次性的开发环境。
    """

    async def execute(
        self,
        argv: list[str],
        cwd: Path,
        workspace: Path,
        timeout_seconds: float,
        on_output: OutputHandler | None = None,
    ) -> ProcessResult:
        """在本机执行命令，并过滤敏感环境变量。

        Args:
            argv: 可执行文件及参数。
            cwd: 工作目录。
            workspace: 工作区根目录。
            timeout_seconds: 超时秒数。
            on_output: stdout/stderr 增量回调。

        Returns:
            进程结果。
        """
        allowed = {
            "PATH", "PATHEXT", "SYSTEMROOT", "WINDIR", "TEMP", "TMP",
            "COMSPEC", "LANG", "LC_ALL", "PYTHONPATH", "VIRTUAL_ENV",
        }
        environment = {key: value for key, value in os.environ.items() if key.upper() in allowed}
        executable = argv[0]
        if Path(executable).name == executable:
            resolved = shutil.which(executable, path=environment.get("PATH"))
            if resolved is None:
                raise FileNotFoundError(f"找不到可执行文件：{executable}")
            resolved_path = Path(resolved).resolve()
            try:
                resolved_path.relative_to(workspace.resolve())
            except ValueError:
                pass
            else:
                raise PermissionError(
                    f"拒绝执行工作区内冒充系统命令的文件：{resolved_path}"
                )
            argv = [str(resolved_path), *argv[1:]]
        return await _run_process(
            argv,
            cwd,
            timeout_seconds,
            environment,
            on_output,
            process_group=True,
        )


class DockerExecutor:
    """在一次性、默认断网的 Docker 容器中执行命令。"""

    def __init__(self, image: str = "python:3.12-slim", network_enabled: bool = False) -> None:
        """初始化 Docker 后端。

        Args:
            image: 容器镜像名称。
            network_enabled: 是否允许容器访问网络。
        """
        self.image = image
        self.network_enabled = network_enabled

    async def execute(
        self,
        argv: list[str],
        cwd: Path,
        workspace: Path,
        timeout_seconds: float,
        on_output: OutputHandler | None = None,
    ) -> ProcessResult:
        """把 workspace 绑定到一次性容器并执行命令。

        Args:
            argv: 容器内可执行文件及参数。
            cwd: 宿主机上的工作目录。
            workspace: 宿主机上的工作区根目录。
            timeout_seconds: 超时秒数。
            on_output: stdout/stderr 增量回调。

        Returns:
            容器进程结果。
        """
        relative_cwd = cwd.resolve().relative_to(workspace.resolve()).as_posix()
        container_cwd = "/workspace" if relative_cwd == "." else f"/workspace/{relative_cwd}"
        container_name = f"pyharness-{uuid4().hex}"
        docker_argv = [
            "docker", "run", "--rm", "--init", "--name", container_name
        ]
        if not self.network_enabled:
            docker_argv.extend(["--network", "none"])
        mount_source = str(workspace.resolve())
        docker_argv.extend([
            "--volume", f"{mount_source}:/workspace",
            "--workdir", container_cwd,
            self.image,
            *argv,
        ])
        try:
            return await _run_process(
                docker_argv,
                workspace,
                timeout_seconds,
                on_output=on_output,
                process_group=True,
            )
        finally:
            try:
                cleanup = await asyncio.create_subprocess_exec(
                    "docker", "rm", "-f", container_name,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                try:
                    await asyncio.wait_for(cleanup.wait(), 10)
                except TimeoutError:
                    cleanup.kill()
            except OSError:
                pass
