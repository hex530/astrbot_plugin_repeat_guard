# -*- coding: utf-8 -*-
"""astrbot_plugin_repeat_guard —— 复读闸

模型偶尔会把上一条回复原封不动再抄一遍。这道闸在「发送前」拦一次：
如果这条回复跟本会话最近发出去的某条完全一样（忽略空白差异），
就按配置处理：让它重新生成一次 / 直接丢掉不发 / 只记日志放行。

四个钩子：
1. on_llm_request       缓存本轮请求的上下文、提示词，供重生成时复用
2. on_decorating_result 发送前做比对，命中就按 action 处理
3. 会话隔离            每个 umo 单独记最近发过的回复，互不影响
4. 只认纯文本          消息链里带图片、@、语音等组件时直接跳过，不插手

作者：夕小柠
"""

from __future__ import annotations

import asyncio
import re

import astrbot.api.message_components as Comp
from astrbot.api import AstrBotConfig, logger
from astrbot.api.event import AstrMessageEvent, filter
from astrbot.api.provider import ProviderRequest
from astrbot.api.star import Context, Star, register

PLUGIN_NAME = "astrbot_plugin_repeat_guard"
PLUGIN_VERSION = "1.0.0"

DEFAULT_HINT = (
    "（系统提示：你刚才这条回复和上一次说的一模一样，读起来像复读机。"
    "这次请换一种说法，不要再重复上一句，可以换个角度、换个语气或者多问一句。）"
)


def _norm(text: str) -> str:
    """只抹掉空白差异，其余逐字比。"""
    return re.sub(r"\s+", "", str(text or ""))


@register(
    PLUGIN_NAME,
    "夕小柠",
    "复读闸：发送前拦下与上一条一模一样的回复，可重生成、可丢弃",
    PLUGIN_VERSION,
)
class RepeatGuardPlugin(Star):
    def __init__(self, context: Context, config: AstrBotConfig):
        super().__init__(context)
        self.config = config
        # umo -> 最近发出去的回复（规范化后的文本）
        self._recent: dict[str, list[str]] = {}
        # umo -> 本轮请求的上下文缓存，重生成时用
        self._req_cache: dict[str, dict] = {}

    # ------------------------------------------------------------------
    # 配置读取
    # ------------------------------------------------------------------
    def _cfg(self, key: str, default):
        try:
            value = self.config.get(key, default)
        except Exception:
            return default
        return default if value is None else value

    def _enabled(self) -> bool:
        return bool(self._cfg("enable", True))

    def _remember(self, umo: str, text: str) -> None:
        keep = max(1, int(self._cfg("lookback", 1)) + 2)
        bucket = self._recent.setdefault(umo, [])
        bucket.insert(0, text)
        del bucket[keep:]

    # ------------------------------------------------------------------
    # 1. 记下本轮请求，供重生成用
    # ------------------------------------------------------------------
    @filter.on_llm_request()
    async def on_llm_request(self, event: AstrMessageEvent, req: ProviderRequest):
        if not self._enabled():
            return
        try:
            umo = event.unified_msg_origin
            contexts = getattr(req, "contexts", None) or []
            self._req_cache[umo] = {
                "prompt": getattr(req, "prompt", "") or "",
                "contexts": list(contexts),
                "system_prompt": getattr(req, "system_prompt", "") or "",
            }
        except Exception as e:
            logger.warning(f"[repeat_guard] 缓存请求失败: {e}")

    # ------------------------------------------------------------------
    # 2. 发送前比对
    # ------------------------------------------------------------------
    @filter.on_decorating_result()
    async def on_decorating_result(self, event: AstrMessageEvent):
        if not self._enabled():
            return
        try:
            result = event.get_result()
            if result is None or not result.chain:
                return
            plain_parts = [c for c in result.chain if isinstance(c, Comp.Plain)]
            # 带图片 / @ / 语音等组件时不插手
            if len(plain_parts) != len(result.chain):
                return
            text = "".join(str(p.text or "") for p in plain_parts)
            key = _norm(text)
            min_chars = int(self._cfg("min_chars", 8))
            if len(key) < min_chars:
                return

            umo = event.unified_msg_origin
            lookback = max(1, int(self._cfg("lookback", 1)))
            recent = self._recent.get(umo, [])
            if key not in recent[:lookback]:
                self._remember(umo, key)
                return

            action = str(self._cfg("action", "retry") or "retry").strip().lower()
            logger.warning(
                f"[repeat_guard] 命中复读 umo={umo} action={action} text={key[:40]}"
            )

            if action == "log":
                self._remember(umo, key)
                return

            if action == "retry":
                fresh = await self._regenerate(umo)
                fresh_key = _norm(fresh)
                if fresh_key and fresh_key != key:
                    result.chain = [Comp.Plain(str(fresh).strip())]
                    self._remember(umo, fresh_key)
                    logger.info(f"[repeat_guard] 已重新生成: {fresh_key[:40]}")
                    return
                logger.warning("[repeat_guard] 重生成仍是复读或失败，改为丢弃")

            # block / retry 失败 / 配置写错，一律走丢弃
            result.chain = []
        except Exception as e:
            logger.error(f"[repeat_guard] 处理失败: {e}")

    # ------------------------------------------------------------------
    # 3. 用本轮上下文重新生成一次
    # ------------------------------------------------------------------
    async def _regenerate(self, umo: str) -> str:
        cache = self._req_cache.get(umo)
        if not cache or not cache.get("prompt"):
            logger.warning("[repeat_guard] 没有缓存的请求，无法重生成")
            return ""
        try:
            provider = self.context.get_using_provider(umo)
        except Exception as e:
            logger.warning(f"[repeat_guard] 取模型失败: {e}")
            return ""
        if provider is None:
            logger.warning("[repeat_guard] 当前没有可用模型，无法重生成")
            return ""

        hint = str(self._cfg("retry_hint", DEFAULT_HINT) or DEFAULT_HINT)
        system_prompt = (cache.get("system_prompt") or "").strip()
        system_prompt = f"{system_prompt}\n\n{hint}".strip() if system_prompt else hint
        timeout = int(self._cfg("retry_timeout", 30))
        try:
            resp = await asyncio.wait_for(
                provider.text_chat(
                    prompt=cache["prompt"],
                    contexts=list(cache.get("contexts") or []),
                    system_prompt=system_prompt,
                ),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            logger.warning(f"[repeat_guard] 重生成超时（{timeout}s）")
            return ""
        except Exception as e:
            logger.warning(f"[repeat_guard] 重生成失败: {e}")
            return ""
        return str(getattr(resp, "completion_text", "") or "")
