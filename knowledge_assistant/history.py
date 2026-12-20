"""SQLite conversation storage."""
import json
from pathlib import Path
import sqlite3
from uuid import uuid4


class ChatHistory:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, title TEXT NOT NULL,
                updated TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
            db.execute("""CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
                payload TEXT NOT NULL)""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=10)

    def create(self):
        ident = uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO conversations(id,title) VALUES (?,?)", (ident, "New conversation"))
        return ident

    def list_conversations(self):
        with self.connect() as db:
            return db.execute("SELECT id,title FROM conversations ORDER BY updated DESC, rowid DESC").fetchall()

    def messages(self, ident):
        with self.connect() as db:
            rows = db.execute("SELECT payload FROM messages WHERE conversation_id=? ORDER BY id", (ident,))
            return [json.loads(row[0]) for row in rows]

    def append(self, ident, messages):
        with self.connect() as db:
            for message in messages:
                db.execute("INSERT INTO messages(conversation_id,payload) VALUES (?,?)",
                           (ident, json.dumps(message, ensure_ascii=False)))
                if message["role"] == "user":
                    db.execute("UPDATE conversations SET title=? WHERE id=? AND title='New conversation'",
                               (message["text"][:60], ident))
            db.execute("UPDATE conversations SET updated=CURRENT_TIMESTAMP WHERE id=?", (ident,))
