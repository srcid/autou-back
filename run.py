from uvicorn import run

from src.config import settings

if __name__ == "__main__":
    if settings.FASTAPI_PRODUCTION:
        run("src.app:app", host="0.0.0.0", port=settings.PORT, reload=False)
    else:
        run(
            "src.app:app",
            host="0.0.0.0",
            port=settings.PORT,
            reload=True,
            reload_dirs=["src"],
        )
