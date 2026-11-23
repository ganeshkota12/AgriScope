from contextlib import contextmanager
from pathlib import Path
import hashlib
import os
import sqlite3
import uuid


def _load_backend_env():
    env_path = Path(__file__).resolve().with_name(".env")
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"").strip("'"))


_load_backend_env()


class AgriScopeDatabase:
    def __init__(self, path=None):
        configured = path or os.getenv("AGRISCOPE_DATABASE_PATH")
        if configured:
            database_path = Path(configured).expanduser()
            if not database_path.is_absolute():
                database_path = Path(__file__).resolve().parent / database_path
        else:
            database_path = Path(__file__).resolve().with_name("agriscope.sqlite3")
        self.path = database_path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connection(self):
        conn = sqlite3.connect(str(self.path), timeout=15)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def initialize(self):
        with self.connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS users (
                    email TEXT PRIMARY KEY COLLATE NOCASE,
                    id TEXT NOT NULL UNIQUE,
                    name TEXT NOT NULL,
                    password_hash TEXT NOT NULL,
                    phone TEXT,
                    age INTEGER,
                    college TEXT,
                    member_since TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS sessions (
                    token_hash TEXT PRIMARY KEY,
                    email TEXT NOT NULL REFERENCES users(email) ON DELETE CASCADE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                );

                CREATE TABLE IF NOT EXISTS saved_comparisons (
                    id TEXT PRIMARY KEY,
                    email TEXT NOT NULL REFERENCES users(email) ON DELETE CASCADE,
                    crop TEXT NOT NULL,
                    season TEXT NOT NULL,
                    year INTEGER NOT NULL,
                    district_a TEXT NOT NULL,
                    district_b TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(email, crop, season, year, district_a, district_b)
                );

                CREATE INDEX IF NOT EXISTS idx_sessions_email ON sessions(email);
                CREATE INDEX IF NOT EXISTS idx_comparisons_email_created
                    ON saved_comparisons(email, created_at);
            """)

    @staticmethod
    def _token_hash(token):
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    def get_user(self, email):
        with self.connection() as conn:
            row = conn.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        return dict(row) if row else None

    def create_user(self, user):
        try:
            with self.connection() as conn:
                conn.execute(
                    """INSERT INTO users
                       (email, id, name, password_hash, phone, age, college, member_since)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        user["email"], user["id"], user["name"], user["password_hash"],
                        user.get("phone"), user.get("age"), user.get("college"),
                        user["memberSince"],
                    ),
                )
        except sqlite3.IntegrityError:
            return False
        return True

    def update_user(self, email, name, phone, age, college):
        with self.connection() as conn:
            conn.execute(
                "UPDATE users SET name=?, phone=?, age=?, college=? WHERE email=?",
                (name, phone, age, college, email),
            )
        return self.get_user(email)

    def create_session(self, token, email):
        with self.connection() as conn:
            conn.execute(
                "INSERT INTO sessions (token_hash, email) VALUES (?, ?)",
                (self._token_hash(token), email),
            )

    def user_for_token(self, token):
        with self.connection() as conn:
            row = conn.execute(
                """SELECT users.* FROM users
                   JOIN sessions ON sessions.email = users.email
                   WHERE sessions.token_hash = ?""",
                (self._token_hash(token),),
            ).fetchone()
        return dict(row) if row else None

    def list_comparisons(self, email):
        with self.connection() as conn:
            rows = conn.execute(
                """SELECT id, crop, season, year, district_a, district_b
                   FROM saved_comparisons
                   WHERE email = ?
                   ORDER BY created_at DESC, rowid DESC""",
                (email,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_comparison(self, email, values, limit=10):
        with self.connection() as conn:
            conn.execute("BEGIN IMMEDIATE")
            fields = ("crop", "season", "year", "district_a", "district_b")
            existing = conn.execute(
                """SELECT id, crop, season, year, district_a, district_b
                   FROM saved_comparisons
                   WHERE email=? AND crop=? AND season=? AND year=?
                     AND district_a=? AND district_b=?""",
                (email, *(values[field] for field in fields)),
            ).fetchone()
            if existing:
                return "existing", dict(existing)

            count = conn.execute(
                "SELECT COUNT(*) FROM saved_comparisons WHERE email=?", (email,)
            ).fetchone()[0]
            if count >= limit:
                return "limit", None

            item = {"id": str(uuid.uuid4()), **{field: values[field] for field in fields}}
            conn.execute(
                """INSERT INTO saved_comparisons
                   (id, email, crop, season, year, district_a, district_b)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (
                    item["id"], email, item["crop"], item["season"], item["year"],
                    item["district_a"], item["district_b"],
                ),
            )
            return "created", item

    def delete_comparison(self, email, item_id):
        with self.connection() as conn:
            cursor = conn.execute(
                "DELETE FROM saved_comparisons WHERE email=? AND id=?",
                (email, item_id),
            )
            return cursor.rowcount > 0
