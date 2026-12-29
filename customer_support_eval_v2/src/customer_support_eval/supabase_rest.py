from __future__ import annotations

import httpx
from typing import Any


class SupabaseRestError(RuntimeError):
    pass


class SupabaseRest:
    def __init__(self, url: str, service_role_key: str, timeout: float = 30.0):
        self.base_url = url.rstrip("/") + "/rest/v1"
        self.client = httpx.Client(
            timeout=timeout,
            headers={
                "apikey": service_role_key,
                "Authorization": f"Bearer {service_role_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )

    def close(self) -> None:
        self.client.close()

    def _request(self, method: str, path: str, *, params: list[tuple[str, str]] | None = None,
                 json_body: Any = None, prefer: str | None = None) -> Any:
        headers = {}
        if prefer:
            headers["Prefer"] = prefer
        response = self.client.request(method, f"{self.base_url}/{path}", params=params,
                                       json=json_body, headers=headers)
        if response.is_error:
            raise SupabaseRestError(
                f"Supabase {method} {path} failed ({response.status_code}): {response.text[:1200]}"
            )
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError:
            return response.text

    def select(self, table: str, filters: dict[str, str] | None = None, columns: str = "*",
               order: str | None = None, limit: int | None = None) -> list[dict[str, Any]]:
        params: list[tuple[str, str]] = [("select", columns)]
        params.extend((k, v) for k, v in (filters or {}).items())
        if order:
            params.append(("order", order))
        if limit is not None:
            params.append(("limit", str(limit)))
        result = self._request("GET", table, params=params)
        return result if isinstance(result, list) else []

    def insert(self, table: str, body: dict[str, Any]) -> dict[str, Any]:
        result = self._request("POST", table, json_body=body, prefer="return=representation")
        if isinstance(result, list) and result:
            return result[0]
        if isinstance(result, dict):
            return result
        raise SupabaseRestError(f"Insert into {table} returned no representation.")
