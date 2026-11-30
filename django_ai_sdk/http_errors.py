from __future__ import annotations

import httpx
import httpx2

# Libraries call out for us on either httpx or its httpx2 fork, so catch both.
HTTP_ERRORS: tuple[type[Exception], ...] = (httpx.HTTPError, httpx2.HTTPError)
