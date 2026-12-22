"""Владелец: Михаил Невский. Профиль, история и долговременная память."""
import json
from uuid import uuid4
from ..models import Profile


class MemoryAgent:
    def __init__(self, store):
        self.store = store

    def set_profile(self, user_id: str, profile: Profile):
        with self.store.connect() as db:
            db.execute("INSERT OR REPLACE INTO profiles VALUES (?, ?)", (user_id, profile.model_dump_json()))

    def get_profile(self, user_id: str):
        with self.store.connect() as db:
            row = db.execute('SELECT data FROM profiles WHERE user_id=?', (user_id,)).fetchone()
        return Profile.model_validate_json(row['data']) if row else Profile()

    def load(self, state):
        with self.store.connect() as db:
            row = db.execute("SELECT data FROM profiles WHERE user_id=?", (state["user_id"],)).fetchone()
            history = db.execute("SELECT question, result FROM runs WHERE user_id=? AND session_id=? ORDER BY rowid DESC LIMIT 5",
                                 (state["user_id"], state["session_id"])).fetchall()
        return {"profile": json.loads(row["data"]) if row else {},
                "history": [{"question": r["question"], "answer": json.loads(r["result"])["answer"]} for r in reversed(history)],
                "trace": state["trace"] + [{"agent": "memory", "event": "context_loaded", "history_count": len(history)}]}

    def conversation(self, user_id, session_id):
        with self.store.connect() as db:
            rows = db.execute(
                "SELECT question, result FROM runs WHERE user_id=? AND session_id=? ORDER BY rowid",
                (user_id, session_id),
            ).fetchall()
        return [{"question": row["question"], "answer": json.loads(row["result"])["answer"]}
                for row in rows]

    def save(self, state):
        run_id = str(uuid4())
        trace = state["trace"] + [{"agent": "memory", "event": "run_saved", "run_id": run_id}]
        with self.store.connect() as db:
            db.execute("INSERT INTO runs(id,user_id,session_id,question,result) VALUES (?,?,?,?,?)",
                       (run_id, state["user_id"], state["session_id"], state["question"], json.dumps({**state, "trace": trace}, ensure_ascii=False)))
        return {"trace": trace}

    def forget(self, user_id):
        with self.store.connect() as db:
            db.execute("DELETE FROM profiles WHERE user_id=?", (user_id,))
            db.execute("DELETE FROM runs WHERE user_id=?", (user_id,))
