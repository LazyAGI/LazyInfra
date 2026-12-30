"""Single-writer search journal. The SQLite transaction also owns the live frontier."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import sqlite3
import zlib

from ..common.contracts import check, digest, dumps, loads
from .frontier import Frontier


def _compare(left, right):
    # Fractional bounds, nested decisions and missing scores use the search frontier's tuple order.
    a, b = loads(left), loads(right)
    return (a > b) - (a < b)


class Journal:
    """Durable search state with a POSIX advisory lock for its single writer."""

    def __init__(self, path, *, shared_reads=False):
        self.path = Path(path).resolve() if path is not None else None
        self.owner = None
        self.db = None
        try:
            if self.path is not None:
                import fcntl

                # Keep the ownership lock separate from SQLite's file-region locks.
                self.owner = self.path.with_name(self.path.name + ".owner").open("a+b")
                fcntl.flock(self.owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.db = sqlite3.connect(self.path or "", isolation_level=None, timeout=0,
                                      check_same_thread=not shared_reads)
            self.db.create_collation("branch", _compare)
            self.db.execute("PRAGMA synchronous=FULL")
            self.db.execute("PRAGMA temp_store=MEMORY")
            # Staged and durable copies are read sequentially. Bound the two
            # independent page caches even when a result spans many blocks.
            self.db.execute("PRAGMA cache_size=-384")
            if not self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table'").fetchone():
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
            self.db = None
        if self.owner is not None:
            self.owner.close()

    @contextmanager
    def transaction(self):
        if self.db.in_transaction:
            # Stage a history entry inside the owner's larger transaction.
            yield
            return
        self.db.execute("BEGIN IMMEDIATE")
        prior = self.tx, self.refs
        try:
            with self.db:
                yield
        except BaseException:
            self.tx, self.refs = prior
            raise

    def put(self, value):
        return self.put_bytes(dumps(value).encode())

    def put_bytes(self, raw):
        key = sha256(raw).hexdigest()
        if not self.db.execute("SELECT 1 FROM objects WHERE key=?", (key,)).fetchone():
            self.db.execute("INSERT INTO objects VALUES(?,?)", (key, zlib.compress(raw, 1)))
        return key

    def get(self, key):
        return loads(self.get_bytes(key))

    def get_bytes(self, key, *, limit=0):
        query = "SELECT content FROM objects WHERE key=?"
        row = self.db.execute(query, (key,)).fetchone()
        check(row is not None, "missing journal object " + key)
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(row[0], limit)
        except zlib.error as exc:
            raise ValueError("damaged journal object " + key) from exc
        check(decoder.eof and not decoder.unused_data and sha256(raw).hexdigest() == key,
              "damaged journal object " + key)
        return raw

    def frontier_stamp(self, candidate=None):
        stamp = sha256()
        if candidate is None:
            rows = self.db.execute("SELECT id, priority, key FROM frontier ORDER BY id")
        else:
            rows = self.db.execute("SELECT id, priority, key FROM saved_frontier WHERE candidate=? ORDER BY id",
                                   (candidate,))
        for row in rows:
            stamp.update(dumps(row).encode())
        return stamp.hexdigest()

    def append(self, kind, note, fields):
        refs = {name: self.put(value) for name, value in fields.items()}
        refs["frontier_stamp"] = self.frontier_stamp()
        delta = {name: key for name, key in refs.items() if key != self.refs.get(name)}
        delta.update(dict.fromkeys(self.refs.keys() - refs.keys()))
        tx = self.tx + 1
        self.db.execute("INSERT INTO log VALUES(?,?,?,?,?)",
                        (tx, kind, dumps(note), dumps(delta), digest((tx, refs))))
        self.tx, self.refs = tx, refs

    def checkpoint(self):
        self.db.execute("INSERT OR REPLACE INTO checkpoint VALUES(1,?,?)",
                        (self.tx, dumps(self.refs)))
        return self.tx

    def before_settle(self, key):
        """Pin the last good prefix. Copy queue references inside SQLite only."""
        # Opening an older journal for inspection must not upgrade its schema.
        self.db.execute("""CREATE TABLE IF NOT EXISTS settlement (
            candidate TEXT PRIMARY KEY, tx INTEGER, refs TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS saved_frontier (
            candidate TEXT, id INTEGER, priority TEXT, key TEXT, PRIMARY KEY(candidate, id))""")
        self.db.execute("INSERT OR REPLACE INTO settlement VALUES(?,?,?)",
                        (key, self.tx, dumps(self.refs)))
        self.db.execute("DELETE FROM saved_frontier WHERE candidate=?", (key,))
        self.db.execute("INSERT INTO saved_frontier SELECT ?,id,priority,key FROM frontier", (key,))

    def boundary(self, key):
        row = self.db.execute("SELECT tx,refs FROM settlement WHERE candidate=?", (key,)).fetchone()
        check(row is not None, "missing settlement boundary")
        tx, raw = row
        refs = loads(raw)
        seal = self.db.execute("SELECT seal FROM log WHERE tx=?", (tx,)).fetchone()
        check(seal == (digest((tx, refs)),), "invalid settlement boundary")
        check(self.frontier_stamp(key) == refs["frontier_stamp"], "damaged settlement frontier")
        return refs

    def dispute(self, key):
        """Restore controller data without truncating the append-only audit log."""
        refs = self.boundary(key)
        self.db.execute("DELETE FROM frontier")
        self.db.execute("INSERT INTO frontier SELECT id,priority,key FROM saved_frontier WHERE candidate=?", (key,))
        return {name: self.get(value) for name, value in refs.items() if name != "frontier_stamp"}

    def restore(self):
        checkpoint = self.db.execute("SELECT tx, refs FROM checkpoint").fetchone()
        if checkpoint is None:
            check(not self.db.execute("""SELECT 1 FROM log UNION ALL SELECT 1 FROM frontier
                                         UNION ALL SELECT 1 FROM objects LIMIT 1""").fetchone(),
                  "missing checkpoint")
            return None
        boundary, raw = checkpoint
        refs = {}
        tx = 0
        self.replayed = []
        for number, delta, seal in self.db.execute(
                "SELECT tx, delta, seal FROM log ORDER BY tx"):
            for name, key in loads(delta).items():
                if key is None:
                    del refs[name]
                else:
                    refs[name] = key
            check(number == tx + 1 and digest((number, refs)) == seal, "invalid committed transaction")
            if number == boundary:
                check(refs == loads(raw), "invalid checkpoint")
            if number > boundary:
                self.replayed.append(number)
            tx = number
        check(0 < boundary <= tx, "missing checkpoint transaction")
        check(self.frontier_stamp() == refs["frontier_stamp"], "frontier does not match committed transactions")
        for key, in self.db.execute("SELECT DISTINCT key FROM frontier"):
            self.get_bytes(key)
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
            check(self.db.in_transaction, "frontier mutation outside a transaction")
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
        check(self.db.in_transaction, "lost frontier ownership")
        return super().exchange(old, new, reserve)

    def _pop(self):
        self.db.execute("DELETE FROM frontier WHERE id=?", (self.hot[0][0],))
