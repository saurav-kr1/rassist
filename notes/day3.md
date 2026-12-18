# Day 3 - OpenAlex search command

1 What is an HTTP status code, and which ones matter to us?
ans: a 3-digit number the server sends back to say how the request went. 200 = OK, 401/403 = key missing or wrong, 404 = not found, 429 = too many requests, 5xx = server problem.

2 Why does the API key go in an Authorization header and not in the code?
ans: the key is a secret that belongs in .env (never committed). The header sends it with each request; the code only reads it from settings, so the same code works for anyone with their own key.

3 Why do we convert OpenAlex's JSON into our Paper model instead of using the dict directly?
ans: every source returns a different shape. Converting into one Paper model at the edge (the adapter) means the rest of Lattice only knows one shape, and pydantic checks the data on the way in.

4 Why catch httpx errors and raise SourceUnavailable instead?
ans: the CLI should not need to know about httpx. It catches one Lattice error and prints one clean "Error:" line with exit code 1, instead of a long traceback.

5 What do argparse sub-commands give us?
ans: a separate command (lattice search ...) with its own arguments and help, so more commands (cache-clear, later zotero, matrix ...) can be added cleanly.

Exercise done: `lattice search "query" --year-from 2020` sends filter=from_publication_date:2020-01-01 to OpenAlex.
