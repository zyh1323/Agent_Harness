"""统一的人工审批通道。"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from enum import Enum
import time
from typing import Any
from uuid import uuid4


class ApprovalPolicy(str, Enum):
    """会话采用的审批策略。"""

    ON_REQUEST = "on_request"
    NEVER = "never"
    ALWAYS = "always"


class ApprovalsReviewer(str, Enum):
    """审批请求的实际审查者。"""

    USER = "user"
    AUTO_REVIEW = "auto_review"


class PermissionMode(str, Enum):
    """面向 CLI 用户的三种高层权限模式。"""

    ASK = "ask"
    AUTO = "auto"
    FULL = "full"

    @property
    def approval_policy(self) -> ApprovalPolicy:
        """返回该模式对应的底层审批策略。"""
        return (
            ApprovalPolicy.NEVER
            if self is PermissionMode.FULL
            else ApprovalPolicy.ON_REQUEST
        )

    @property
    def approvals_reviewer(self) -> ApprovalsReviewer:
        """返回该模式对应的审批审查者。"""
        return (
            ApprovalsReviewer.AUTO_REVIEW
            if self is PermissionMode.AUTO
            else ApprovalsReviewer.USER
        )

    @property
    def danger_full_access(self) -> bool:
        """返回是否应同时关闭审批与工作区边界。"""
        return self is PermissionMode.FULL


class ApprovalDecision(str, Enum):
    """用户对审批请求的答复。"""

    ACCEPT = "accept"
    ACCEPT_FOR_SESSION = "accept_for_session"
    DECLINE = "decline"
    ABORT = "abort"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True, slots=True)
class ApprovalRequest:
    """发送给交互层的审批请求。"""

    id: str
    session_id: str
    turn_id: str
    action: str
    details: dict[str, Any]
    reason: str
    scope_key: str
    review_context: dict[str, Any] | None = None


ApprovalHandler = Callable[[ApprovalRequest], Awaitable[ApprovalDecision]]
ApprovalEventHandler = Callable[[str, dict[str, Any]], Awaitable[None]]


class ApprovalBroker:
    """集中管理审批请求、会话级授权和异步答复。"""

    def __init__(
        self,
        policy: ApprovalPolicy,
        event_handler: ApprovalEventHandler,
        handler: ApprovalHandler | None = None,
        allow_external_resolution: bool = False,
        grant_ttl_seconds: float = 3600.0,
        max_session_grants: int = 128,
    ) -> None:
        """初始化审批中心。

        Args:
            policy: 会话审批策略。
            event_handler: 审批生命周期事件回调。
            handler: 可选的直接交互处理器；为空时由外部调用 ``resolve``。
            grant_ttl_seconds: 会话级授权的最长有效秒数。
            max_session_grants: 单个审批中心最多保留的会话级授权数。
        """
        if grant_ttl_seconds <= 0:
            raise ValueError("会话级授权有效期必须大于 0 秒")
        if max_session_grants < 1:
            raise ValueError("会话级授权数量上限必须至少为 1")
        self.policy = policy
        self._event_handler = event_handler
        self._handler = handler
        self._allow_external_resolution = allow_external_resolution
        self._pending: dict[str, asyncio.Future[ApprovalDecision]] = {}
        self._session_grants: dict[str, float] = {}
        self._grant_ttl_seconds = grant_ttl_seconds
        self._max_session_grants = max_session_grants
        self._request_lock = asyncio.Lock()

    async def request(
        self,
        *,
        session_id: str,
        turn_id: str,
        action: str,
        details: dict[str, Any],
        reason: str,
        scope_key: str,
        review_context: dict[str, Any] | None = None,
    ) -> ApprovalDecision:
        """请求用户批准一项高风险操作。

        Args:
            session_id: 当前会话标识。
            turn_id: 当前回合标识。
            action: 操作名称。
            details: 展示给用户的结构化参数。
            reason: 需要审批的原因。
            scope_key: 会话级授权的缓存键。
            review_context: 只交给当前审查者的临时证据，不写入事件流。

        Returns:
            用户或策略给出的审批决定。
        """
        if self.policy is ApprovalPolicy.NEVER:
            return ApprovalDecision.DECLINE
        async with self._request_lock:
            return await self._request_serialized(
                session_id=session_id,
                turn_id=turn_id,
                action=action,
                details=details,
                reason=reason,
                scope_key=scope_key,
                review_context=review_context,
            )

    async def _request_serialized(
        self,
        *,
        session_id: str,
        turn_id: str,
        action: str,
        details: dict[str, Any],
        reason: str,
        scope_key: str,
        review_context: dict[str, Any] | None,
    ) -> ApprovalDecision:
        """串行处理一次审批，避免多个终端输入互相争用。"""
        now = time.monotonic()
        self._prune_expired_grants(now)
        if self._session_grants.get(scope_key, 0) > now:
            return ApprovalDecision.ACCEPT
        request = ApprovalRequest(
            f"approval_{uuid4().hex}", session_id, turn_id, action,
            details, reason, scope_key, review_context,
        )
        audit_request = asdict(request)
        audit_request.pop("review_context", None)
        await self._event_handler("approval.requested", audit_request)
        if self._handler is not None:
            try:
                decision = await self._handler(request)
            except Exception:
                decision = ApprovalDecision.UNAVAILABLE
            if not isinstance(decision, ApprovalDecision):
                decision = ApprovalDecision.UNAVAILABLE
        elif self._allow_external_resolution:
            future = asyncio.get_running_loop().create_future()
            self._pending[request.id] = future
            try:
                decision = await future
            finally:
                self._pending.pop(request.id, None)
        else:
            decision = ApprovalDecision.UNAVAILABLE
        if decision is ApprovalDecision.ACCEPT_FOR_SESSION:
            self._session_grants.pop(scope_key, None)
            self._session_grants[scope_key] = (
                time.monotonic() + self._grant_ttl_seconds
            )
            while len(self._session_grants) > self._max_session_grants:
                oldest = next(iter(self._session_grants))
                self._session_grants.pop(oldest, None)
        await self._event_handler(
            "approval.resolved",
            {"approval_id": request.id, "decision": decision.value},
        )
        return decision

    def revoke_session_grants(self, scope_key: str | None = None) -> int:
        """撤销一个或全部会话级授权，并返回撤销数量。"""
        if scope_key is None:
            count = len(self._session_grants)
            self._session_grants.clear()
            return count
        return int(self._session_grants.pop(scope_key, None) is not None)

    def _prune_expired_grants(self, now: float | None = None) -> None:
        """清除超过有效期的会话级授权。"""
        current = time.monotonic() if now is None else now
        expired = [
            key
            for key, expires_at in self._session_grants.items()
            if expires_at <= current
        ]
        for key in expired:
            self._session_grants.pop(key, None)

    def resolve(self, approval_id: str, decision: ApprovalDecision) -> None:
        """答复一个正在等待的审批请求。

        Args:
            approval_id: 审批请求标识。
            decision: 用户决定。

        Raises:
            KeyError: 请求不存在或已经结束时抛出。
        """
        future = self._pending.get(approval_id)
        if future is None:
            raise KeyError(f"审批请求不存在或已结束：{approval_id}")
        future.set_result(decision)

