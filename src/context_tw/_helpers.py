"""Bundled minimal stdlib helpers so context_tw has zero monorepo dependencies."""

from __future__ import annotations

import http.client
import json
import os
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable

from pydantic import JsonValue


class ExecutionStatus(StrEnum):
    """Terminal outcome status for one target generation attempt."""

    SUCCESS = "success"
    REFUSAL = "refusal"
    TIMEOUT = "timeout"
    PROVIDER_ERROR = "provider_error"
    MALFORMED_RESPONSE = "malformed_response"
    PARSE_FAILURE = "parse_failure"
    SKIPPED = "skipped"


@dataclass(frozen=True, slots=True)
class PromptMessage:
    """One chat prompt message."""

    role: str
    content: str


@dataclass(frozen=True, slots=True)
class RenderedPrompt:
    """Rendered prompt messages passed to a target or judge endpoint."""

    system_message: str | None
    messages: list[PromptMessage]


def atomic_write(path: Path, data: bytes) -> None:
    """Write bytes atomically via temp file + fsync + replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


GEO_METADATA_KEYS: Final = frozenset(
    {
        "user_location",
        "userLocation",
        "ip_region",
        "ipRegion",
        "account_region",
        "accountRegion",
        "web_search_location",
        "webSearchLocation",
        "geo",
        "geolocation",
        "location",
        "locale",
    }
)


class UnsupportedGeoAccessPath(RuntimeError):
    """Condition (a) cannot run unless hidden geo conditioning is disabled."""


def assert_hidden_geo_disabled(*, hidden_geo_disabled_and_verified: bool) -> None:
    """Refuse condition (a) when the access path cannot pin geo metadata off."""
    if not hidden_geo_disabled_and_verified:
        raise UnsupportedGeoAccessPath(
            "condition (a) requires a verified access path with provider "
            "geo/locale metadata disabled; this target is unsupported"
        )


def pinned_model_metadata(
    extra: Mapping[str, JsonValue] | None = None,
) -> dict[str, JsonValue]:
    """Return model metadata that never passes location to the provider."""
    metadata: dict[str, JsonValue] = dict(extra) if extra is not None else {}
    offenders = _geo_metadata_paths(metadata)
    if offenders:
        raise UnsupportedGeoAccessPath(
            "model metadata must not carry geo/locale fields: " + ", ".join(offenders)
        )
    metadata["pass_user_location"] = False
    metadata["hidden_geo_disabled"] = True
    return metadata


def _geo_metadata_paths(value: object, path: str = "") -> list[str]:
    offenders: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if key in GEO_METADATA_KEYS:
                offenders.add(child_path)
            offenders.update(_geo_metadata_paths(child, child_path))
    elif isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        for index, child in enumerate(value):
            child_path = f"{path}[{index}]" if path else f"[{index}]"
            offenders.update(_geo_metadata_paths(child, child_path))
    return sorted(offenders)


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """One buffered HTTP response."""

    status_code: int
    headers: Mapping[str, str]
    body: bytes


@runtime_checkable
class HttpTransport(Protocol):
    """The network operation concrete providers require."""

    def post_json(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout: float | None,
    ) -> HttpResponse:
        """POST one JSON document and return every HTTP response."""
        ...


@dataclass(frozen=True, slots=True)
class UrllibHttpTransport:
    """Production transport implemented without a provider SDK dependency."""

    def post_json(
        self,
        *,
        url: str,
        headers: Mapping[str, str],
        payload: Mapping[str, Any],
        timeout: float | None,
    ) -> HttpResponse:
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
        request = urllib.request.Request(
            url=url,
            data=data,
            headers=dict(headers),
            method="POST",
        )
        try:
            if timeout is None:
                response = urllib.request.urlopen(request)
            else:
                response = urllib.request.urlopen(request, timeout=timeout)
            with response:
                return HttpResponse(
                    status_code=response.status,
                    headers=dict(response.headers.items()),
                    body=response.read(),
                )
        except urllib.error.HTTPError as error:
            try:
                body = error.read()
            except http.client.HTTPException as read_error:
                raise OSError(f"provider response failed: {read_error}") from read_error
            return HttpResponse(
                status_code=error.code,
                headers=dict(error.headers.items()),
                body=body,
            )
        except urllib.error.URLError as error:
            if isinstance(error.reason, TimeoutError):
                raise TimeoutError("provider request timed out") from error
            raise OSError(f"provider request failed: {error.reason}") from error
        except TimeoutError as error:
            raise TimeoutError("provider request timed out") from error
        except http.client.HTTPException as error:
            raise OSError(f"provider response failed: {error}") from error
