"""Run:  uvicorn server:app --port 8000   (open http://localhost:8000)"""
import os

from fastapi import FastAPI, WebSocket
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import CFG
from models import Models
from session import Session

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(HERE, "static")
INDEX_FILE = os.path.join(STATIC_DIR, "index.html") if os.path.isdir(STATIC_DIR) else os.path.join(HERE, "index.html")
app = FastAPI()
models = Models(CFG)          # heavy models loaded once, shared by sessions
if os.path.isdir(STATIC_DIR):
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def index():
    return FileResponse(INDEX_FILE)


@app.websocket("/ws")
async def ws_endpoint(ws: WebSocket):
    await ws.accept()
    await Session(ws, CFG, models).run()
