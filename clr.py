"""Cognitive Load Reducer with stable fingerprints and a bounded cache."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from hashlib import sha256
from typing import Any, Callable, Dict, Hashable, Optional, Tuple
import json
import math


_MISS = object()


class CLR:
    def __init__(
        self,
        verify: bool = True,
        cache: bool = True,
        cache_limit: Optional[int] = 256,
        strict_fingerprint: bool = True,
    ) -> None:
        if cache_limit is not None:
            if isinstance(cache_limit, bool) or not isinstance(cache_limit, int):
                raise TypeError("cache_limit must be an int or None")
            if cache_limit < 0:
                raise ValueError("cache_limit cannot be negative")

        self.verify = bool(verify)
        self.cache_enabled = bool(cache)
        self.cache_limit = cache_limit
        self.strict_fingerprint = bool(strict_fingerprint)
        self._cache = OrderedDict()
        self._stats = {
            "hits": 0,
            "misses": 0,
            "computations": 0,
            "recomputations": 0,
            "verify_failures": 0,
            "errors": 0,
            "evictions": 0,
            "invalidations": 0,
        }

    @staticmethod
    def _validate_json(data: Any, path: str = "root") -> None:
        """Accept only stable, JSON-native data."""
        if data is None or type(data) in (str, bool, int):
            return

        if type(data) is float:
            if not math.isfinite(data):
                raise ValueError("NaN and Infinity are not accepted at " + path)
            return

        if type(data) is list:
            for i, value in enumerate(data):
                CLR._validate_json(value, "{}[{}]".format(path, i))
            return

        if type(data) is dict:
            for key, value in data.items():
                if type(key) is not str:
                    raise TypeError("JSON object key must be str at " + path)
                CLR._validate_json(value, "{}.{}".format(path, key))
            return

        raise TypeError(
            "Unsupported data type at {}: {}".format(path, type(data).__name__)
        )

    def fingerprint(self, data: Any) -> str:
        """Create a SHA-256 digest from canonical JSON."""
        try:
            if self.strict_fingerprint:
                self._validate_json(data)

            raw = json.dumps(
                data,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("CLR fingerprint error: {}".format(exc)) from exc

        return sha256(raw.encode("utf-8")).hexdigest()

    def get(
        self,
        key: Hashable,
        inputs: Any,
        compute: Optional[Callable] = None,
    ) -> Any:
        if not self.cache_enabled:
            return _MISS

        input_hash = self.fingerprint(inputs)
        entry = self._cache.get(key)

        if entry is None or entry["input_hash"] != input_hash:
            return _MISS

        if compute is not None and entry["compute_ref"] is not compute:
            return _MISS

        self._cache.move_to_end(key)
        return deepcopy(entry["result"])

    def save(
        self,
        key: Hashable,
        inputs: Any,
        result: Any,
        compute: Optional[Callable] = None,
    ) -> None:
        if not self.cache_enabled or self.cache_limit == 0:
            return

        entry = {
            "input_hash": self.fingerprint(inputs),
            "result": deepcopy(result),
            "compute_ref": compute,
        }
        self._cache[key] = entry
        self._cache.move_to_end(key)

        if self.cache_limit is not None:
            while len(self._cache) > self.cache_limit:
                self._cache.popitem(last=False)
                self._stats["evictions"] += 1

    def run(
        self,
        key: Hashable,
        inputs: Any,
        compute: Callable[[Any], Any],
    ) -> Tuple[Any, str]:
        input_hash = self.fingerprint(inputs)

        if self.cache_enabled:
            entry = self._cache.get(key)
            if (
                entry is not None
                and entry["input_hash"] == input_hash
                and entry["compute_ref"] is compute
            ):
                self._cache.move_to_end(key)
                self._stats["hits"] += 1
                return deepcopy(entry["result"]), "CACHE"

        self._stats["misses"] += 1
        result = compute(inputs)
        self._stats["computations"] += 1

        if self.cache_enabled and self.cache_limit != 0:
            self._cache[key] = {
                "input_hash": input_hash,
                "result": deepcopy(result),
                "compute_ref": compute,
            }
            self._cache.move_to_end(key)

            if self.cache_limit is not None:
                while len(self._cache) > self.cache_limit:
                    self._cache.popitem(last=False)
                    self._stats["evictions"] += 1

        return result, "COMPUTED"

    @staticmethod
    def delta(
        old_state: Dict[str, Any],
        new_state: Dict[str, Any],
    ) -> Dict[str, Dict[str, Any]]:
        if not isinstance(old_state, dict) or not isinstance(new_state, dict):
            raise TypeError("delta requires two dicts")

        changes = {}
        all_keys = set(old_state) | set(new_state)

        for key in all_keys:
            old_exists = key in old_state
            new_exists = key in new_state
            old_value = old_state.get(key)
            new_value = new_state.get(key)

            if not old_exists or not new_exists or old_value != new_value:
                changes[key] = {
                    "old": old_value,
                    "new": new_value,
                    "added": not old_exists,
                    "removed": not new_exists,
                    "changed": old_exists and new_exists,
                }

        return changes

    @staticmethod
    def _path_key(key: Any) -> str:
        """Create an unambiguous path component for a dictionary key."""
        if type(key) is str:
            if key.isidentifier():
                return "." + key
            return "[" + json.dumps(key, ensure_ascii=False) + "]"

        return "[{}:{}]".format(type(key).__name__, repr(key))

    @staticmethod
    def deep_delta(
        old: Any,
        new: Any,
        path: str = "",
        _seen: Optional[set] = None,
    ) -> Dict[str, Any]:
        if _seen is None:
            _seen = set()

        changes = {}

        if type(old) is not type(new):
            changes[path or "root"] = {
                "old": old,
                "new": new,
                "type_changed": True,
            }
            return changes

        if isinstance(old, dict):
            pair = (id(old), id(new))
            if pair in _seen:
                return changes
            _seen.add(pair)

            all_keys = set(old) | set(new)
            for key in all_keys:
                key_path = path + CLR._path_key(key)
                if key not in old:
                    changes[key_path] = {"old": None, "new": new[key], "added": True}
                elif key not in new:
                    changes[key_path] = {"old": old[key], "new": None, "removed": True}
                else:
                    changes.update(
                        CLR.deep_delta(old[key], new[key], key_path, _seen)
                    )
            return changes

        if isinstance(old, (list, tuple)):
            pair = (id(old), id(new))
            if pair in _seen:
                return changes
            _seen.add(pair)

            for i in range(max(len(old), len(new))):
                item_path = "{}[{}]".format(path, i)
                if i >= len(old):
                    changes[item_path] = {
                        "old": None,
                        "new": new[i],
                        "added": True,
                    }
                elif i >= len(new):
                    changes[item_path] = {
                        "old": old[i],
                        "new": None,
                        "removed": True,
                    }
                else:
                    changes.update(
                        CLR.deep_delta(old[i], new[i], item_path, _seen)
                    )
            return changes

        if old != new:
            changes[path or "root"] = {"old": old, "new": new}

        return changes

    @staticmethod
    def prune(data: Any, allowed_keys) -> Any:
        if not isinstance(data, dict):
            return data

        allowed = set(allowed_keys)
        return {key: value for key, value in data.items() if key in allowed}

    def invalidate(self, key: Optional[Hashable] = None) -> None:
        if key is None:
            count = len(self._cache)
            self._cache.clear()
        else:
            count = 1 if key in self._cache else 0
            self._cache.pop(key, None)

        self._stats["invalidations"] += count

    def verify_result(
        self,
        result: Any,
        validator: Optional[Callable[[Any], bool]] = None,
    ) -> bool:
        if not self.verify or validator is None:
            return True

        try:
            return bool(validator(result))
        except Exception:
            return False

    def process(
        self,
        key: Hashable,
        inputs: Any,
        compute: Callable[[Any], Any],
        validator: Optional[Callable[[Any], bool]] = None,
        *,
        raise_on_error: bool = True,
    ) -> Dict[str, Any]:
        try:
            result, source = self.run(key, inputs, compute)
        except Exception as exc:
            self._stats["errors"] += 1
            if raise_on_error:
                raise
            return {
                "result": None,
                "source": "ERROR",
                "verified": False,
                "error": str(exc),
            }

        if not self.verify:
            return {
                "result": result,
                "source": source,
                "verified": None,
                "verification": "SKIPPED",
            }

        if self.verify_result(result, validator):
            return {
                "result": result,
                "source": source,
                "verified": True,
                "verification": "PASSED",
            }

        self._stats["verify_failures"] += 1
        self.invalidate(key)

        try:
            result = compute(inputs)
            self._stats["computations"] += 1
            self._stats["recomputations"] += 1
        except Exception as exc:
            self._stats["errors"] += 1
            if raise_on_error:
                raise
            return {
                "result": None,
                "source": "ERROR",
                "verified": False,
                "error": str(exc),
            }

        if not self.verify_result(result, validator):
            self._stats["verify_failures"] += 1
            message = "CLR: result failed validation after recomputation"
            if raise_on_error:
                raise ValueError(message)
            return {
                "result": result,
                "source": "ERROR",
                "verified": False,
                "error": message,
            }

        self.save(key, inputs, result, compute)
        return {
            "result": result,
            "source": "RECOMPUTED",
            "verified": True,
            "verification": "PASSED",
        }

    def cache_stats(self) -> Dict[str, Any]:
        total = self._stats["hits"] + self._stats["misses"]
        stats = dict(self._stats)
        stats.update(
            {
                "size": len(self._cache),
                "limit": self.cache_limit,
                "enabled": self.cache_enabled,
                "hit_rate": self._stats["hits"] / total if total else 0.0,
            }
        )
        return stats

    def cache_size(self) -> int:
        return len(self._cache)

    def reset_stats(self) -> None:
        for key in self._stats:
            self._stats[key] = 0
