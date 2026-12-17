
import sqlite3
from pathlib import Path
from langgraph.checkpoint.sqlite import SqliteSaver


BASE_DIR = Path(__file__).resolve().parent.parent

MEMORY_DIR = BASE_DIR / "memory"

MEMORY_DIR.mkdir(parents=True, exist_ok=True)

DB_PATH = MEMORY_DIR / "checkpoints.sqlite"

connection = sqlite3.connect(
    str(DB_PATH),
    check_same_thread=False
)

memory = SqliteSaver(connection)

