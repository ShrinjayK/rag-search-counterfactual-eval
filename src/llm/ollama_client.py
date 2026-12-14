# src/llm/ollama_client.py
import hashlib
import sqlite3
import time
from pathlib import Path
import requests
from pydantic import BaseModel, Field, ValidationError


class QueryRewrite(BaseModel):
    core_product: str = Field(description="Primary product noun phrase")
    must_have_attributes: list[str] = Field(
        description="Explicit specs, sizes, materials, or compatibility constraints"
    )
    excluded_terms: list[str] = Field(
        description="Features or accessories the user explicitly excludes (e.g. 'without keychain' -> ['keychain'])"
    )
    semantic_expansions: list[str] = Field(
        description="2 concise catalog-style search descriptions capturing user intent"
    )


class CachedOllamaRewriter:
    def __init__(
        self,
        db_path: str = "data/cache/llm_rewrites.sqlite",
        base_url: str = "http://localhost:11434",
        model: str = "qwen3:4b",
        prompt_version: str = "v1",
        temperature: float = 0.0,
        max_tokens: int = 220,
        think: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.prompt_version = prompt_version
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.think = think
        self.session = requests.Session()
        self.schema = QueryRewrite.model_json_schema()

        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS rewrite_cache (
                cache_key TEXT PRIMARY KEY,
                query TEXT,
                response_json TEXT,
                latency_ms REAL,
                prompt_tokens INTEGER,
                completion_tokens INTEGER
            )
            """)
        self.conn.commit()
        self._pending_writes = 0

    def _build_prompt(self, query: str) -> str:
        return (
            "Decompose this e-commerce search query into structured JSON search facets.\n"
            "Rules:\n"
            "1. Keep exact brand names, part numbers, and measurements in core_product or must_have_attributes.\n"
            "2. Put explicitly unwanted features (after 'without', 'no', 'non-') in excluded_terms ONLY if they are product features (not part of a book/song/decal title).\n"
            "3. Provide 2 concise catalog-style keyword phrases in semantic_expansions.\n"
            f"Query: {query}"
        )

    def rewrite(self, query: str) -> tuple[QueryRewrite, float, int, int, bool]:
        """Returns (QueryRewrite, latency_ms, prompt_tokens, completion_tokens, cache_hit)."""
        prompt = self._build_prompt(query)
        raw_key = f"{self.model}:{self.prompt_version}:{self.think}:{prompt}"
        key = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()

        row = self.conn.execute(
            "SELECT response_json, latency_ms, prompt_tokens, completion_tokens "
            "FROM rewrite_cache WHERE cache_key = ?",
            (key,),
        ).fetchone()
        if row is not None:
            parsed = QueryRewrite.model_validate_json(row[0])
            return parsed, float(row[1]), int(row[2]), int(row[3]), True

        t0 = time.perf_counter()
        resp = self.session.post(
            f"{self.base_url}/api/generate",
            json={
                "model": self.model,
                "prompt": prompt,
                "stream": False,
                "think": self.think,
                "format": self.schema,
                "options": {
                    "temperature": self.temperature,
                    "num_predict": self.max_tokens,
                },
            },
            timeout=60,
        )
        resp.raise_for_status()
        payload = resp.json()
        latency_ms = (
            float(payload.get("total_duration", (time.perf_counter() - t0) * 1e9)) / 1e6
        )
        prompt_tokens = int(payload.get("prompt_eval_count", 0))
        completion_tokens = int(payload.get("eval_count", 0))

        try:
            parsed = QueryRewrite.model_validate_json(payload.get("response", ""))
        except ValidationError:
            # Safe fallback if token cap truncates a rare pathological string
            parsed = QueryRewrite(
                core_product=query,
                must_have_attributes=[],
                excluded_terms=[],
                semantic_expansions=[query],
            )

        self.conn.execute(
            "INSERT OR REPLACE INTO rewrite_cache VALUES (?, ?, ?, ?, ?, ?)",
            (
                key,
                query,
                parsed.model_dump_json(),
                latency_ms,
                prompt_tokens,
                completion_tokens,
            ),
        )
        self._pending_writes += 1
        if self._pending_writes >= 25:
            self.conn.commit()
            self._pending_writes = 0

        return parsed, latency_ms, prompt_tokens, completion_tokens, False

    def flush(self) -> None:
        self.conn.commit()
        self._pending_writes = 0
