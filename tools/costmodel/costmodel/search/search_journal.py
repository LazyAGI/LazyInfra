"""Single-writer search journal. The SQLite transaction also owns the live frontier."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sqlite3
import zlib

from ..common.contracts import digest, dumps, loads
from .frontier import Frontier


def _compare(left, right):
    # Fractional bounds, nested decisions and missing scores use the search frontier's tuple order.
    a, b = loads(left), loads(right)
    return (a > b) - (a < b)


class Journal:
    """Durable search state with a POSIX advisory lock for its single writer."""

    def __init__(self, path):
        import fcntl

        path = Path(path).resolve()
        # Keep the ownership lock separate from SQLite's file-region locks.
        self.owner = path.with_name(path.name + ".owner").open("a+b")
        self.db = None
        try:
            fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.db = sqlite3.connect(path, isolation_level=None, timeout=0)
            self.db.create_collation("branch", _compare)
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA temp_store=MEMORY")
            self.db.executescript("""
                CREATE TABLE IF NOT EXISTS objects (
                    key TEXT PRIMARY KEY, content BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS frontier (
                    id INTEGER PRIMARY KEY, priority TEXT COLLATE branch, key TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS heads ON frontier(priority, id);
                CREATE TABLE IF NOT EXISTS log (
                    tx INTEGER PRIMARY KEY, kind TEXT, note TEXT, delta TEXT, seal TEXT
                );
                CREATE TABLE IF NOT EXISTS checkpoint (
                    singleton INTEGER PRIMARY KEY CHECK(singleton=1), tx INTEGER, refs TEXT
                );
            """)
            self.tx = 0
            self.refs = {}
            self.replayed = []
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.db is not None:
            self.db.close()
        self.owner.close()

    @contextmanager
    def transaction(self):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            yield
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise

    def put(self, value):
        raw = dumps(value).encode()
        key = sha256(raw).hexdigest()
        if not self.db.execute("SELECT 1 FROM objects WHERE key=?", (key,)).fetchone():
            self.db.execute("INSERT INTO objects VALUES(?,?)", (key, zlib.compress(raw, 1)))
        return key

    def get(self, key):
        row = self.db.execute("SELECT content FROM objects WHERE key=?", (key,)).fetchone()
        if row is None:
            raise ValueError("missing journal object " + key)
        raw = zlib.decompress(row[0])
        if sha256(raw).hexdigest() != key:
            raise ValueError("damaged journal object " + key)
        return loads(raw.decode())

    def frontier_stamp(self):
        stamp = sha256()
        for row in self.db.execute("SELECT id, priority, key FROM frontier ORDER BY id"):
            stamp.update(dumps(row).encode())
        return stamp.hexdigest()

    def append(self, kind, note, fields):
        refs = {name: self.put(value) for name, value in fields.items()}
        refs["frontier_stamp"] = self.frontier_stamp()
        delta = {name: key for name, key in refs.items() if key != self.refs.get(name)}
        tx = self.tx + 1
        self.db.execute("INSERT INTO log VALUES(?,?,?,?,?)",
                        (tx, kind, dumps(note), dumps(delta), digest((tx, refs))))
        self.tx, self.refs = tx, refs

    def checkpoint(self):
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?)",
                        (self.tx, dumps(self.refs)))
        return self.tx

    def restore(self):
        checkpoint = self.db.execute("SELECT tx, refs FROM checkpoint").fetchone()
        if checkpoint is None:
            if self.db.execute("SELECT 1 FROM log LIMIT 1").fetchone():
                raise ValueError("missing checkpoint")
            return None
        tx, raw = checkpoint
        refs = dict(loads(raw))
        seal = self.db.execute("SELECT seal FROM log WHERE tx=?", (tx,)).fetchone()
        if seal != (digest((tx, refs)),):
            raise ValueError("invalid checkpoint")
        self.replayed = []
        for number, delta, seal in self.db.execute(
                "SELECT tx, delta, seal FROM log WHERE tx>? ORDER BY tx", (tx,)):
            refs.update(loads(delta))
            if number != tx + 1 or digest((number, refs)) != seal:
                raise ValueError("invalid committed transaction")
            self.replayed.append(number)
            tx = number
        if self.frontier_stamp() != refs["frontier_stamp"]:
            raise ValueError("frontier does not match committed transactions")
        self.tx, self.refs = tx, refs
        return {name: self.get(key) for name, key in refs.items() if name != "frontier_stamp"}

    def audit(self):
        for tx, kind, note, delta, seal in self.db.execute("SELECT * FROM log ORDER BY tx"):
            yield tx, kind, loads(note), loads(delta), seal


class StoredFrontier(Frontier):
    """The leading memory window is mirrored on disk; remaining rows stay in SQLite."""
    def __init__(self, journal, seed, memory, spill):
        self.journal = journal
        self.seed = seed
        self.memory, self.spill = memory, spill
        self.db = journal.db
        self._refresh()

    def _refresh(self):
        rows = self.db.execute("SELECT id,key FROM frontier ORDER BY priority,id LIMIT ?",
                               (self.memory,))
        self.hot = tuple((i, self.journal.get(key)) for i, key in rows)

    def __len__(self):
        return self.db.execute("SELECT COUNT(*) FROM frontier").fetchone()[0]

    @property
    def spilled(self):
        return len(self) - len(self.hot)

    def accepts(self, old, new):
        return self.spill is None or len(self) - 1 + len(new) <= self.memory + self.spill

    def _priority(self, entry):
        # Both shapes coexist briefly in the index during the seed-to-bound switch.
        return dumps((self.seed, self._key(entry)))

    def finish_seed(self):
        if self.seed:
            self.seed = False
            for i, key in self.db.execute("SELECT id,key FROM frontier ORDER BY id"):
                priority = self._priority(self.journal.get(key))
                self.db.execute("UPDATE frontier SET priority=? WHERE id=?", (priority, i))
            self._refresh()

    def extend(self, items):
        if not self.db.in_transaction:
            raise RuntimeError("frontier mutation outside a transaction")
        for entry in items:
            self.db.execute("INSERT INTO frontier(priority,key) VALUES(?,?)",
                            (self._priority(entry), self.journal.put(entry)))
        self._refresh()

    def peek(self):
        return self.hot[0][1]

    def snapshot(self):
        return tuple(self.journal.get(key) for key, in self.db.execute(
            "SELECT key FROM frontier ORDER BY priority,id"))

    def exchange(self, old, new, reserve=None):
        if not self.db.in_transaction or old is not self.peek():
            raise ValueError("lost frontier ownership")
        if reserve and not reserve(old, new):
            return False
        self.db.execute("DELETE FROM frontier WHERE id=?", (self.hot[0][0],))
        self.extend(new)
        return True
