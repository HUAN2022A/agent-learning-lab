"""Run the FastAPI service locally."""

import uvicorn


def main() -> None:
    """Start a local development server."""
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
