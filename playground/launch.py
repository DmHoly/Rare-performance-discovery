"""Local launcher: open the lab only after Uvicorn has bound the port."""
import threading
import time
import webbrowser
import uvicorn

def main():
    server = uvicorn.Server(uvicorn.Config("playground.app:app", host="127.0.0.1", port=8000))
    done = threading.Event()
    def open_browser():
        while not done.is_set():
            if server.started:
                webbrowser.open("http://127.0.0.1:8000/lab")
                return
            done.wait(.1)
    thread = threading.Thread(target=open_browser, daemon=True)
    thread.start()
    try:
        server.run()
    finally:
        done.set()
    return 0 if server.started else 1

if __name__ == "__main__":
    raise SystemExit(main())
