# SPDX-License-Identifier: MIT OR Apache-2.0
"""Epic E11: Deterministic content-hash disk cache for audio renders and analysis."""

from __future__ import annotations

import functools
import hashlib
import io
import json
import os
import uuid
import zipfile
from pathlib import Path
from typing import Any, Callable

import numpy as np

CACHE_SCHEMA_VERSION = "e11_v1"
_CHUNK_BYTES = 1024 * 1024  # 1 MiB chunked file SHA-256
_FILE_SHA256_MEMO: dict[tuple[str, int, int], str] = {}


def default_cache_dir() -> Path:
    """Resolve CueDeck render cache directory (respecting CUEDECK_RENDER_CACHE_DIR)."""
    env_dir = os.environ.get("CUEDECK_RENDER_CACHE_DIR")
    if env_dir:
        return Path(env_dir)
    base = Path(os.environ.get("LOCALAPPDATA") or (Path.home() / ".cache"))
    return base / "CueDeck" / "render-cache"


def file_sha256(path: str | os.PathLike[str]) -> str:
    """Chunked 1 MB file SHA-256 with in-process (resolved_path, size, mtime_ns) memoization."""
    resolved = Path(path).resolve()
    st = resolved.stat()
    memo_key = (str(resolved), int(st.st_size), int(st.st_mtime_ns))
    cached = _FILE_SHA256_MEMO.get(memo_key)
    if cached is not None:
        return cached

    h = hashlib.sha256()
    with resolved.open("rb") as fh:
        while True:
            buf = fh.read(_CHUNK_BYTES)
            if not buf:
                break
            h.update(buf)
    digest = h.hexdigest()
    _FILE_SHA256_MEMO[memo_key] = digest
    return digest


def array_sha256(arr: np.ndarray) -> str:
    """Deterministic SHA-256 over dtype, shape, and contiguous C-order byte buffer."""
    a = np.asarray(arr)
    c_arr = a if a.flags["C_CONTIGUOUS"] else np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(c_arr.dtype.str.encode("utf-8"))
    h.update(repr(tuple(int(d) for d in c_arr.shape)).encode("utf-8"))
    h.update(memoryview(c_arr))
    return h.hexdigest()


def config_sha256(cfg_dict: Any) -> str:
    """Deterministic SHA-256 over canonical sorted-key JSON representation."""
    payload = json.dumps(cfg_dict, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash_arg(val: Any) -> Any:
    if isinstance(val, np.ndarray):
        return {"__ndarray__": array_sha256(val)}
    if isinstance(val, Path):
        return {"__path__": file_sha256(val)} if val.exists() and val.is_file() else str(val)
    if isinstance(val, (list, tuple)):
        return [_hash_arg(v) for v in val]
    if isinstance(val, dict):
        return {str(k): _hash_arg(v) for k, v in sorted(val.items(), key=lambda kv: str(kv[0]))}
    return val


def _atomic_write_bytes(target: Path, data: bytes) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.parent / f"{target.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp"
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
        os.replace(tmp, target)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


class RenderCache:
    """Content-addressed atomic disk cache for NumPy arrays, `.npz` bundles, and JSON."""

    def __init__(self, cache_dir: str | os.PathLike[str] | None = None, version_tag: str = "1") -> None:
        self.cache_dir = Path(cache_dir) if cache_dir is not None else default_cache_dir()
        self.version_tag = str(version_tag)
        self.stats: dict[str, int] = {"hits": 0, "misses": 0}
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._sync_cache_config()

    def _sync_cache_config(self) -> None:
        cfg_path = self.cache_dir / "cache_config.json"
        expected = {"schema_version": CACHE_SCHEMA_VERSION, "version_tag": self.version_tag}
        stale = False
        if cfg_path.exists():
            try:
                cur = json.loads(cfg_path.read_text(encoding="utf-8"))
                if cur != expected:
                    stale = True
            except (OSError, ValueError, json.JSONDecodeError):
                stale = True
        if stale:
            for item in self.cache_dir.iterdir():
                if item.is_file() and item.suffix in {".npy", ".npz", ".json", ".tmp"} and item.name != "cache_config.json":
                    item.unlink(missing_ok=True)
        _atomic_write_bytes(cfg_path, json.dumps(expected, sort_keys=True).encode("utf-8"))

    def _entry_path(self, key: str, ext: str, namespace: str = "default") -> Path:
        full_key = config_sha256(
            {
                "schema": CACHE_SCHEMA_VERSION,
                "version_tag": self.version_tag,
                "namespace": namespace,
                "key": str(key),
            }
        )
        return self.cache_dir / f"{full_key}{ext}"

    def get_or_compute_array(
        self, key: str, fn: Callable[[], np.ndarray], namespace: str = "arr"
    ) -> np.ndarray:
        path = self._entry_path(key, ".npy", namespace=namespace)
        if path.exists():
            try:
                arr = np.load(path, allow_pickle=False)
                self.stats["hits"] += 1
                return arr
            except (EOFError, ValueError, OSError, zipfile.BadZipFile):
                path.unlink(missing_ok=True)

        self.stats["misses"] += 1
        arr = np.asarray(fn())
        buf = io.BytesIO()
        np.save(buf, arr, allow_pickle=False)
        _atomic_write_bytes(path, buf.getvalue())
        return arr

    def get_or_compute_npz(
        self, key: str, fn: Callable[[], dict[str, np.ndarray]], namespace: str = "npz"
    ) -> dict[str, np.ndarray]:
        path = self._entry_path(key, ".npz", namespace=namespace)
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as zf:
                    out = {k: np.array(zf[k], copy=True) for k in zf.files}
                self.stats["hits"] += 1
                return out
            except (EOFError, ValueError, OSError, zipfile.BadZipFile):
                path.unlink(missing_ok=True)

        self.stats["misses"] += 1
        data = {str(k): np.asarray(v) for k, v in fn().items()}
        buf = io.BytesIO()
        np.savez(buf, **data)
        _atomic_write_bytes(path, buf.getvalue())
        return data

    def get_or_compute_json(
        self, key: str, fn: Callable[[], Any], namespace: str = "json"
    ) -> Any:
        path = self._entry_path(key, ".json", namespace=namespace)
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                self.stats["hits"] += 1
                return data
            except (OSError, ValueError, json.JSONDecodeError):
                path.unlink(missing_ok=True)

        self.stats["misses"] += 1
        data = fn()
        _atomic_write_bytes(path, json.dumps(data, sort_keys=True).encode("utf-8"))
        return data


def cached_by_content_hash(
    version_tag: str = "1",
    cache_dir: str | os.PathLike[str] | None = None,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator caching pure deterministic functions of arrays, paths, and JSON configs."""

    def _decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        cache = RenderCache(cache_dir=cache_dir, version_tag=version_tag)

        @functools.wraps(func)
        def _wrapper(*args: Any, **kwargs: Any) -> Any:
            key = config_sha256(
                {
                    "func": f"{func.__module__}.{func.__qualname__}",
                    "version_tag": version_tag,
                    "args": [_hash_arg(a) for a in args],
                    "kwargs": {str(k): _hash_arg(v) for k, v in sorted(kwargs.items())},
                }
            )
            # Probe existing npz/npy/json entry or compute and store by return type
            for ext in (".npy", ".npz", ".json"):
                candidate_path = cache._entry_path(key, ext, namespace="fn")
                if candidate_path.exists():
                    if ext == ".npy":
                        return cache.get_or_compute_array(key, lambda: func(*args, **kwargs), namespace="fn")
                    if ext == ".npz":
                        return cache.get_or_compute_npz(key, lambda: func(*args, **kwargs), namespace="fn")
                    return cache.get_or_compute_json(key, lambda: func(*args, **kwargs), namespace="fn")

            res = func(*args, **kwargs)
            if isinstance(res, np.ndarray):
                cache.stats["misses"] += 1
                buf = io.BytesIO()
                np.save(buf, res, allow_pickle=False)
                _atomic_write_bytes(cache._entry_path(key, ".npy", namespace="fn"), buf.getvalue())
                return res
            if isinstance(res, dict) and res and all(isinstance(v, np.ndarray) for v in res.values()):
                cache.stats["misses"] += 1
                buf = io.BytesIO()
                np.savez(buf, **{str(k): np.asarray(v) for k, v in res.items()})
                _atomic_write_bytes(cache._entry_path(key, ".npz", namespace="fn"), buf.getvalue())
                return res
            cache.stats["misses"] += 1
            _atomic_write_bytes(
                cache._entry_path(key, ".json", namespace="fn"),
                json.dumps(res, sort_keys=True).encode("utf-8"),
            )
            return res

        _wrapper.cache = cache  # type: ignore[attr-defined]
        return _wrapper

    return _decorator
