"""Container entry point; use the platform-provided PORT (Cloud Run)."""

import os

import uvicorn


def main():
    port = int(os.environ.get("PORT", "8000"))
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535.")
    uvicorn.run(
        "api:app",
        host=os.environ.get("DOCQA_HOST", "127.0.0.1"),
        port=port,
        workers=1,
        proxy_headers=False,
        access_log=False,
        limit_concurrency=8,
        timeout_keep_alive=5,
        timeout_graceful_shutdown=10,
    )


if __name__ == "__main__":
    main()
