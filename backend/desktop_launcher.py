import os
import webbrowser

import uvicorn


def main() -> None:
    host = "127.0.0.1"
    port = int(os.environ.get("MEMORY_LAYER_PORT", "8000"))
    webbrowser.open(f"http://{host}:{port}")
    uvicorn.run("app.main:app", host=host, port=port, log_level="info")


if __name__ == "__main__":
    main()
