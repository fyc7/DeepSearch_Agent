# deepresearch/tools/fetch_tool.py
# -*- coding: utf-8 -*-
"""
抓取工具：给一个 URL，抓网页正文；如果是 PDF，抽取前几页文本。

包含：
- 智能中文编码识别（HTTP charset / meta charset / utf-8 / gb18030），避免 GBK 老站全页乱码
- 内容质检（JS 空壳 / 乱码 / 反爬拦截页检测），触发 HybridFetcher 自动回退
- JinaReaderFetcher 协议前缀规范化与相对路径拦截
"""
from __future__ import annotations

import asyncio
import os
import re
from typing import List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup

from ..schemas import Document


DEFAULT_BROWSER_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/123.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "zh-CN,zh;q=0.9,en;q=0.8",
    "Cache-Control": "no-cache",
    "Pragma": "no-cache",
    "DNT": "1",
    "Upgrade-Insecure-Requests": "1",
}

ANTIBOT_MARKERS = (
    "just a moment...",
    "enable javascript and cookies",
    "checking your browser",
    "access denied",
    "attention required! | cloudflare",
    "请开启javascript",
    "安全验证",
)


def _clean_text(text: str) -> str:
    # 简单清洗：去多余空白
    text = re.sub(r"\s+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def _decode_html_bytes(resp: httpx.Response) -> str:
    """
    智能解码 HTML 字节流：
    1) 优先读取 Content-Type header 和 HTML 前 4KB 的 <meta charset=...>
    2) 将 gbk/gb2312 自动提升为超集 gb18030
    3) 按候选编码依次尝试无损解码（0 个 \\ufffd 替换符优先），根治中文老站乱码
    """
    raw = resp.content or b""
    if not raw:
        return ""

    declared: List[str] = []
    ct = (resp.headers.get("content-type") or "").lower()
    m_ct = re.search(r"charset=([a-zA-Z0-9_-]+)", ct)
    if m_ct:
        declared.append(m_ct.group(1).lower())

    head_ascii = raw[:4096].decode("ascii", errors="ignore")
    m_meta = re.search(r"charset=['\"]?\s*([a-zA-Z0-9_-]+)", head_ascii, flags=re.IGNORECASE)
    if m_meta:
        declared.append(m_meta.group(1).lower())

    if resp.encoding:
        declared.append(resp.encoding.lower())

    candidates: List[str] = []
    for enc in declared + ["utf-8", "gb18030"]:
        norm = "gb18030" if enc in ("gbk", "gb2312", "gb-2312", "gb_2312") else enc
        if norm and norm not in candidates:
            candidates.append(norm)

    best_text = ""
    best_bad = len(raw) + 1
    for enc in candidates:
        try:
            decoded = raw.decode(enc)
            if "\ufffd" not in decoded:
                return decoded
        except Exception:
            try:
                decoded = raw.decode(enc, errors="replace")
                bad = decoded.count("\ufffd")
                if bad < best_bad:
                    best_bad = bad
                    best_text = decoded
            except Exception:
                continue

    return best_text or raw.decode("utf-8", errors="replace")


def _is_low_quality_content(content: str, min_chars: int = 80) -> Tuple[bool, str]:
    """
    质检抓取正文：识别 JS 空壳、高乱码率或反爬拦截页，供 HybridFetcher 触发回退。
    """
    txt = (content or "").strip()
    if not txt:
        return True, "empty_body"
    bad_cnt = txt.count("\ufffd")
    if bad_cnt >= 3 and (bad_cnt / max(1, len(txt))) > 0.02:
        return True, f"mojibake({bad_cnt})"
    low = txt.lower()
    if len(txt) < 600 and any(m in low for m in ANTIBOT_MARKERS):
        return True, "antibot_shell"
    if len(txt) < min_chars:
        return True, f"short_shell({len(txt)}c)"
    return False, "ok"


def _chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    """将文本按窗口切块，供 query 定向抽取使用。"""
    if not text:
        return []
    chunk_size = max(200, chunk_size)
    overlap = max(0, min(overlap, chunk_size // 2))
    chunks: List[str] = []
    step = chunk_size - overlap
    for i in range(0, len(text), step):
        piece = text[i : i + chunk_size]
        if piece:
            chunks.append(piece)
        if i + chunk_size >= len(text):
            break
    return chunks


def _keyword_score(query: str, passage: str) -> int:
    """非常轻量的词命中打分，避免额外依赖。"""
    if not query or not passage:
        return 0
    terms = [t.strip().lower() for t in re.split(r"[\s,;，。！？:：()\[\]{}\"'`]+", query) if t.strip()]
    if not terms:
        return 0
    p = passage.lower()
    return sum(1 for t in terms if len(t) >= 2 and t in p)


def _extract_query_passages(
    text: str,
    query: Optional[str],
    top_k: int = 3,
    chunk_size: int = 800,
    overlap: int = 120,
) -> str:
    """按 query 抽取最相关段落；无 query 时返回原文。"""
    if not query or not query.strip() or not text:
        return text

    chunks = _chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    if not chunks:
        return text

    scored = [(_keyword_score(query, c), idx, c) for idx, c in enumerate(chunks)]
    scored.sort(key=lambda x: (x[0], -x[1]), reverse=True)
    picked = [c for s, _, c in scored[: max(1, top_k)] if s > 0]
    if not picked:
        return text

    merged = "\n\n".join(picked)
    return _clean_text(merged)


def _build_headers(url: str, user_agent: Optional[str] = None) -> dict:
    headers = dict(DEFAULT_BROWSER_HEADERS)
    if user_agent:
        headers["User-Agent"] = user_agent

    parsed = urlparse(url)
    if parsed.scheme and parsed.netloc:
        origin = f"{parsed.scheme}://{parsed.netloc}"
        headers["Referer"] = origin
        headers["Origin"] = origin
    return headers


class SimpleFetcher:
    """
    简易网页抓取工具，支持 HTML 和 PDF。
    """
    def __init__(self, timeout_s: float = 20.0, max_chars: int = 12000):
        self.timeout_s = timeout_s
        self.max_chars = max_chars
        self.max_retries = max(1, int(os.getenv("FETCH_RETRIES", "2")))

    async def fetch(self, url: str, query: Optional[str] = None) -> Document:
        parsed = urlparse((url or "").strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"invalid_url_scheme: {url[:60]}")

        timeout = httpx.Timeout(connect=min(10.0, self.timeout_s), read=self.timeout_s, write=self.timeout_s, pool=self.timeout_s)
        headers = _build_headers(url)

        last_exc: Optional[Exception] = None
        resp = None
        async with httpx.AsyncClient(timeout=timeout, follow_redirects=True, http2=True) as client:
            for attempt in range(1, self.max_retries + 1):
                try:
                    resp = await client.get(url, headers=headers)
                    resp.raise_for_status()
                    break
                except httpx.HTTPStatusError as exc:
                    last_exc = exc
                    if exc.response is not None and exc.response.status_code in {403, 429} and attempt < self.max_retries:
                        await asyncio.sleep(0.8 * attempt)
                        continue
                    raise
                except httpx.RequestError as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        await asyncio.sleep(0.8 * attempt)
                        continue
                    raise

            if resp is None:
                if last_exc is not None:
                    raise last_exc
                raise RuntimeError(f"fetch failed without response: {url}")

            content_type = (resp.headers.get("content-type") or "").lower()

            # 1) PDF：用 pypdf 提取前几页文本
            if "pdf" in content_type or url.lower().endswith(".pdf"):
                return await self._parse_pdf(url, resp.content)

            # 2) HTML：智能编码解码 + BeautifulSoup 提取纯文本
            html = _decode_html_bytes(resp)
            soup = BeautifulSoup(html, "html.parser")

            # 去掉脚本/样式等
            for tag in soup(["script", "style", "noscript"]):
                tag.decompose()

            title = None
            if soup.title and soup.title.string:
                title = soup.title.string.strip()

            text = soup.get_text("\n")
            text = _clean_text(text)
            if len(text) > self.max_chars:
                text = text[: self.max_chars] + "\n\n[内容截断]"

            text = _extract_query_passages(
                text,
                query=query,
                top_k=int(os.getenv("FETCH_QUERY_TOPK", "3")),
                chunk_size=int(os.getenv("FETCH_QUERY_CHUNK_SIZE", "800")),
                overlap=int(os.getenv("FETCH_QUERY_CHUNK_OVERLAP", "120")),
            )
            return Document(url=url, title=title, content=text)

    async def _parse_pdf(self, url: str, data: bytes) -> Document:
        import importlib

        PdfReader = None
        for module_name in ("pypdf", "PyPDF2"):
            try:
                module = importlib.import_module(module_name)
                PdfReader = getattr(module, "PdfReader", None)
                if PdfReader is not None:
                    break
            except Exception:
                continue
        if PdfReader is None:
            raise RuntimeError("未安装 PDF 解析依赖，请安装 pypdf（推荐）或 PyPDF2")

        reader = PdfReader(_BytesIO(data))
        texts = []
        max_pages = min(5, len(reader.pages))  # baseline：只取前 5 页，先够用
        for i in range(max_pages):
            page = reader.pages[i]
            t = page.extract_text() or ""
            texts.append(t)

        content = _clean_text("\n\n".join(texts))
        if len(content) > self.max_chars:
            content = content[: self.max_chars] + "\n\n[内容截断]"

        return Document(url=url, title="PDF Document", content=content)


class JinaReaderFetcher:
    """
    使用 Jina Reader 抓取网页正文。

    原理：请求 https://r.jina.ai/<target-url>（保留完整 http:// 或 https:// 协议前缀）
    """

    def __init__(
        self,
        timeout_s: float = 30.0,
        max_chars: int = 12000,
        base_url: str = "https://r.jina.ai/",
        api_key: Optional[str] = None,
        engine: str = "direct",
        return_format: str = "text",
        token_budget: int = 50000,
        extra_headers: Optional[dict] = None,
    ):
        self.timeout_s = timeout_s
        self.max_chars = max_chars
        # 兼容旧配置 https://r.jina.ai/http://，统一归一化为网关前缀，避免把 http:// 截成 http:/
        cleaned_base = (base_url or "https://r.jina.ai/").strip()
        cleaned_base = re.sub(r"/https?:/+$", "/", cleaned_base, flags=re.IGNORECASE)
        self.base_url = cleaned_base.rstrip("/") + "/"
        self.api_key = api_key
        self.engine = engine
        self.return_format = return_format
        self.token_budget = token_budget
        self.extra_headers = extra_headers or {}

    async def fetch(self, url: str, query: Optional[str] = None) -> Document:
        target = (url or "").strip()
        parsed = urlparse(target)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"invalid_url_scheme: {target[:60]}")

        reader_url = f"{self.base_url}{target}"
        headers = {
            **_build_headers(url, user_agent=(
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/123.0.0.0 Safari/537.36"
            )),
            "X-Engine": self.engine,
            "X-Return-Format": self.return_format,
            "X-Timeout": str(int(self.timeout_s)),
            "X-Token-Budget": str(int(self.token_budget)),
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)

        async with httpx.AsyncClient(timeout=self.timeout_s, follow_redirects=True) as client:
            resp = await client.get(reader_url, headers=headers)
            resp.raise_for_status()
            text = _clean_text(resp.text)

        if len(text) > self.max_chars:
            text = text[: self.max_chars] + "\n\n[内容截断]"

        text = _extract_query_passages(
            text,
            query=query,
            top_k=int(os.getenv("FETCH_QUERY_TOPK", "3")),
            chunk_size=int(os.getenv("FETCH_QUERY_CHUNK_SIZE", "800")),
            overlap=int(os.getenv("FETCH_QUERY_CHUNK_OVERLAP", "120")),
        )

        return Document(url=url, title=f"JinaReader: {url}", content=text)


class HybridFetcher:
    """
    带内容质检回退的混合抓取器：
    按顺序尝试 Simple -> Jina(direct) -> Jina(browser)。
    若前一个后端虽返回 HTTP 200 但正文触发“空壳/乱码/反爬拦截”质检，
    自动继续尝试下一个后端，彻底避免 JS 空壳假成功直接过关。
    """

    def __init__(self, fetchers: List[object], min_content_chars: int = 80):
        self.fetchers = fetchers
        self.min_content_chars = min_content_chars

    async def fetch(self, url: str, query: Optional[str] = None) -> Document:
        last_exc: Optional[Exception] = None
        best_fallback: Optional[Document] = None
        for f in self.fetchers:
            try:
                doc = await f.fetch(url, query=query)
            except Exception as exc:
                last_exc = exc
                continue

            is_low, _reason = _is_low_quality_content(doc.content or "", min_chars=self.min_content_chars)
            if not is_low:
                return doc

            # 空壳/低质量结果先暂存为保底，再继续尝试后续渲染后端
            if best_fallback is None or len(doc.content or "") > len(best_fallback.content or ""):
                best_fallback = doc

        if best_fallback is not None:
            return best_fallback
        if last_exc is not None:
            raise last_exc
        raise RuntimeError("HybridFetcher 未配置任何可用 fetcher")


def build_fetcher():
    """
    工厂方法：默认使用带质检回退的 HybridFetcher。
    """
    timeout_s = float(os.getenv("FETCH_TIMEOUT_S", "20"))
    max_chars = int(os.getenv("FETCH_MAX_CHARS", "12000"))

    mode = os.getenv("FETCH_READER", "").strip().lower()
    fetch_mode = os.getenv("FETCH_MODE", "hybrid").strip().lower()  # simple | jina | hybrid
    use_jina = os.getenv("USE_JINA_READER", "0").strip().lower() in {"1", "true", "yes"}

    base_url = os.getenv("JINA_READER_BASE_URL", "https://r.jina.ai/").strip()
    api_key = os.getenv("JINA_API_KEY", "").strip() or None
    min_chars = int(os.getenv("FETCH_MIN_CONTENT_CHARS", "80"))

    if fetch_mode == "jina" or mode == "jina" or use_jina:
        return JinaReaderFetcher(
            timeout_s=timeout_s,
            max_chars=max_chars,
            base_url=base_url,
            api_key=api_key,
            engine=os.getenv("JINA_ENGINE", "direct").strip() or "direct",
            return_format=os.getenv("JINA_RETURN_FORMAT", "text").strip() or "text",
            token_budget=int(os.getenv("JINA_TOKEN_BUDGET", "50000")),
        )

    if fetch_mode == "simple" or mode == "simple":
        return SimpleFetcher(timeout_s=timeout_s, max_chars=max_chars)

    simple = SimpleFetcher(timeout_s=timeout_s, max_chars=max_chars)
    jina_direct = JinaReaderFetcher(
        timeout_s=max(timeout_s, 20.0),
        max_chars=max_chars,
        base_url=base_url,
        api_key=api_key,
        engine="direct",
        return_format="text",
        token_budget=int(os.getenv("JINA_TOKEN_BUDGET", "50000")),
    )
    jina_browser = JinaReaderFetcher(
        timeout_s=max(timeout_s, 20.0),
        max_chars=max_chars,
        base_url=base_url,
        api_key=api_key,
        engine="browser",
        return_format="text",
        token_budget=int(os.getenv("JINA_BROWSER_TOKEN_BUDGET", "80000")),
    )
    return HybridFetcher([simple, jina_direct, jina_browser], min_content_chars=min_chars)


class _BytesIO:
    """避免引入 io.BytesIO 让新手困惑（其实就是 BytesIO 的最小替代）"""
    def __init__(self, data: bytes):
        import io
        self._bio = io.BytesIO(data)

    def read(self, *args, **kwargs):
        return self._bio.read(*args, **kwargs)

    def seek(self, *args, **kwargs):
        return self._bio.seek(*args, **kwargs)

    def tell(self):
        return self._bio.tell()


if __name__ == "__main__":
    async def _demo() -> None:
        fetcher = SimpleFetcher()
        test_url = "https://www.python.org/"
        try:
            doc = await fetcher.fetch(test_url)
        except Exception as exc:
            print(f"fetch failed: {exc}")
            return

        print(f"fetched url: {doc.url}")
        print(f"title: {doc.title}")
        preview = (doc.content or "")[:200].replace("\n", " ")
        print(f"content preview (200 chars): {preview}")

    asyncio.run(_demo())
