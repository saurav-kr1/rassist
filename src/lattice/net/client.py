import logging
from collections.abc import Callable

import httpx

from tenacity import (
    Retrying,
    before_sleep_log,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential_jitter
)

from lattice.errors import (
    PermanentHTTPError,
    TransientHTTPError
)

from lattice.net.cache import (
    ResponseCache,
    make_key
)

logger = logging.getLogger(__name__)

_backoff = wait_exponential_jitter(
    initial=1,
    max=10
)

def parse_retry_after(
    response: httpx.Response
) -> float | None:

    value = response.headers.get("Retry-After")

    try:
        return float(value) if value else None

    except ValueError:
        return None

def default_wait(retry_state) -> float:
    error = retry_state.outcome.exception()

    if (
        isinstance(error, TransientHTTPError)
        and error.retry_after
    ):
        return min(error.retry_after, 30)

    return _backoff(retry_state)

class BaseClient:
    def __init__(
        self,
        base_url: str,
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 20.0,
        cache: ResponseCache | None = None,
        ttl_seconds: float = 7 * 24 * 3600,
        max_attempts: int = 3,
        wait: Callable = default_wait,
        transport: httpx.BaseTransport | None = None
    ) -> None:

        self.base_url = base_url
        self.cache = cache
        self.ttl_seconds = ttl_seconds
        self.max_attempts = max_attempts
        self.wait = wait

        self._http = httpx.Client(
            base_url=base_url,
            headers=headers or {},
            timeout=httpx.Timeout(
                timeout,
                connect=5.0
            ),
            transport=transport
        )

    def _get_once(
        self,
        path: str,
        params: dict | None
    ) -> dict:

        try:
            response = self._http.get(
                path,
                params=params
            )

        except httpx.TransportError as error:
            raise TransientHTTPError(
                f"network problem: {error}"
            ) from error

        status = response.status_code

        if status == 429 or status >= 500:
            raise TransientHTTPError(
                f"HTTP {status}",
                status=status,
                retry_after=parse_retry_after(response)
            )

        if status != 200:
            raise PermanentHTTPError(
                f"HTTP {status}",
                status=status
            )

        return response.json()
    def get_json(
        self,
        path: str,
        params: dict | None = None,
        *,
        use_cache: bool = True
    ) -> dict:

        key = make_key(
            self.base_url,
            path,
            params
        )

        if use_cache and self.cache is not None:
            cached = self.cache.get(
                key,
                self.ttl_seconds
            )

            if cached is not None:
                logger.debug("Cache hit %s", path)
                return cached

            logger.debug("Cache miss %s", path)

        retrying = Retrying(
            stop=stop_after_attempt(
                self.max_attempts
            ),
            wait=self.wait,
            retry=retry_if_exception_type(
                TransientHTTPError
            ),
            before_sleep=before_sleep_log(
                logger,
                logging.WARNING
            ),
            reraise=True
        )

        data = retrying(
            self._get_once,
            path,
            params
        )

        if self.cache is not None:
            self.cache.set(key, data)

        return data

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "BaseClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()