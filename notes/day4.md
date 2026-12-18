# Day 4 - Reliable HTTP: timeouts, retries, cache

1 Why must every request have a timeout?
ans: without one a hung server can freeze the program forever. We wait 5 s to connect and 20 s overall, then treat it as a failure.

2 Which errors do we retry and which not? Why?
ans: retry transient ones (network error, 429, 5xx) because trying again later can succeed. Do not retry permanent ones (400, 401, 403, 404) because the same request will fail the same way and only wastes quota.

3 What is exponential backoff with jitter?
ans: wait longer after each failure (1 s, 2 s, 4 s ... capped at 10 s) plus a small random amount, so many clients don't all retry at the same moment. If the server sends Retry-After we wait that long instead (max 30 s).

4 How does the cache key work, and why sort the params?
ans: the key is a SHA-256 hash of the URL and params written as JSON with sorted keys. Sorting makes {a,b} and {b,a} give the same key, so the same question always hits the same cache entry.

5 Why are errors never cached?
ans: an error is usually temporary. If we cached it we would keep returning the failure for 7 days even after the server recovered.

6 Why does BaseClient accept a `transport` argument?
ans: dependency injection for tests. Passing httpx.MockTransport lets tests fake any server answer (200, 503, 429 ...) without internet or an API key.

Exercises done:
- tests for parse_retry_after (number, missing, invalid text)
- `lattice cache-clear` deletes all cached responses and prints how many
- `lattice search ... --no-cache` skips the cache; search prints the time taken
