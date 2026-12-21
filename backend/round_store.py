"""Durable round metadata and opaque masked submissions for MediFed AI.

SQLite is suitable for a local hackathon demo only. This module does not
provide cryptographic security or perform model aggregation.
"""
from __future__ import annotations
import json, sqlite3, uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

class RoundStoreError(Exception): pass
class ConflictError(RoundStoreError): pass
class NotFoundError(RoundStoreError): pass

def _now(): return datetime.now(timezone.utc)
def _iso(value): return value.astimezone(timezone.utc).isoformat()

class RoundStore:
    def __init__(self, database_path: str | Path, hospitals: Iterable[str]):
        supplied = tuple(hospitals)
        self.database_path = str(database_path)
        self._memory_uri = f"file:medifed_round_store_{uuid.uuid4().hex}?mode=memory&cache=shared" if self.database_path == ":memory:" else None
        self._anchor = None
        self.hospitals = tuple(sorted(set(supplied)))
        if not self.hospitals or len(self.hospitals) != len(supplied):
            raise ValueError('Hospitals must be a non-empty unique collection')
        if any(not h or len(h) > 64 for h in self.hospitals):
            raise ValueError('Invalid hospital identifier')
        if self.database_path != ':memory:': Path(self.database_path).parent.mkdir(parents=True, exist_ok=True)
        if self._memory_uri:
            self._anchor = sqlite3.connect(self._memory_uri, uri=True, timeout=15, isolation_level=None)
        self._initialize()

    def _connect(self):
        target = self._memory_uri or self.database_path
        db = sqlite3.connect(target, uri=bool(self._memory_uri), timeout=15, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON')
        db.execute('PRAGMA busy_timeout=15000')
        if self.database_path != ':memory:':
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('PRAGMA synchronous=FULL')
        return db

    def _initialize(self):
        with self._connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS rounds (
              round_number INTEGER NOT NULL, attempt_id TEXT NOT NULL,
              status TEXT NOT NULL CHECK(status IN ('COLLECTING','COMPLETED','ABORTED')),
              created_at TEXT NOT NULL, deadline_at TEXT NOT NULL,
              completed_at TEXT, aborted_at TEXT, abort_reason TEXT,
              PRIMARY KEY(round_number, attempt_id));
            CREATE INDEX IF NOT EXISTS idx_rounds_latest ON rounds(round_number, created_at);
            CREATE TABLE IF NOT EXISTS submissions (
              round_number INTEGER NOT NULL, attempt_id TEXT NOT NULL,
              hospital_id TEXT NOT NULL, payload_json TEXT NOT NULL, submitted_at TEXT NOT NULL,
              PRIMARY KEY(round_number, attempt_id, hospital_id),
              FOREIGN KEY(round_number, attempt_id) REFERENCES rounds(round_number, attempt_id));
            ''')

    def get_round(self, round_number: int, attempt_id: str | None = None):
        with self._connect() as db:
            if attempt_id:
                row = db.execute('SELECT * FROM rounds WHERE round_number=? AND attempt_id=?', (round_number, attempt_id)).fetchone()
            else:
                row = db.execute('SELECT * FROM rounds WHERE round_number=? ORDER BY created_at DESC LIMIT 1', (round_number,)).fetchone()
            if row is None: raise NotFoundError(f'Round {round_number} not found')
            hospitals = [r[0] for r in db.execute('SELECT hospital_id FROM submissions WHERE round_number=? AND attempt_id=? ORDER BY hospital_id', (round_number,row['attempt_id']))]
        return {**dict(row), 'participating_hospitals': hospitals, 'received_count': len(hospitals), 'required_count': len(self.hospitals)}

    def latest_round(self):
        with self._connect() as db:
            row = db.execute('SELECT round_number,attempt_id FROM rounds ORDER BY round_number DESC,created_at DESC LIMIT 1').fetchone()
        return self.get_round(row['round_number'], row['attempt_id']) if row else None

    def create_round(self, round_number: int, timeout_seconds: int = 120):
        if round_number < 1 or timeout_seconds < 1: raise ValueError('round_number and timeout_seconds must be positive')
        previous = self.get_round(round_number) if self._round_exists(round_number) else None
        if previous and previous['status'] != 'ABORTED':
            raise ConflictError(f"Round {round_number} already has status {previous['status']}")
        now = _now(); attempt_id = str(uuid.uuid4())
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                db.execute('INSERT INTO rounds(round_number,attempt_id,status,created_at,deadline_at) VALUES(?,?,?,?,?)', (round_number,attempt_id,'COLLECTING',_iso(now),_iso(now+timedelta(seconds=timeout_seconds))))
                db.commit()
            except Exception: db.rollback(); raise
        return self.get_round(round_number, attempt_id)

    def _round_exists(self, n):
        with self._connect() as db: return db.execute('SELECT 1 FROM rounds WHERE round_number=? LIMIT 1',(n,)).fetchone() is not None

    def submit(self, round_number, attempt_id, hospital_id, opaque_payload):
        if hospital_id not in self.hospitals: raise ValueError('Unknown hospital')
        if not isinstance(opaque_payload,dict): raise ValueError('opaque_payload must be a dictionary')
        encoded=json.dumps(opaque_payload,allow_nan=False,separators=(',',':')); now=_now()
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                row=db.execute('SELECT * FROM rounds WHERE round_number=? AND attempt_id=?',(round_number,attempt_id)).fetchone()
                if row is None: raise NotFoundError('Round attempt not found')
                if row['status']!='COLLECTING': raise ConflictError(f"Round is {row['status']}")
                if now>=datetime.fromisoformat(row['deadline_at']): raise ConflictError('Round deadline passed; abort it before retrying')
                old=db.execute('SELECT payload_json FROM submissions WHERE round_number=? AND attempt_id=? AND hospital_id=?',(round_number,attempt_id,hospital_id)).fetchone()
                if old:
                    if old['payload_json']==encoded: db.commit(); return self.get_round(round_number,attempt_id)|{'duplicate':True}
                    raise ConflictError('Hospital already submitted a different payload')
                db.execute('INSERT INTO submissions VALUES(?,?,?,?,?)',(round_number,attempt_id,hospital_id,encoded,_iso(now)))
                db.commit()
            except Exception: db.rollback(); raise
        return self.get_round(round_number,attempt_id)|{'duplicate':False}

    def submissions_for_aggregation(self, round_number, attempt_id):
        with self._connect() as db:
            rows=db.execute('SELECT hospital_id,payload_json FROM submissions WHERE round_number=? AND attempt_id=? ORDER BY hospital_id',(round_number,attempt_id)).fetchall()
        return {r['hospital_id']:json.loads(r['payload_json']) for r in rows}

    def mark_completed(self, round_number, attempt_id):
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                row=db.execute('SELECT status FROM rounds WHERE round_number=? AND attempt_id=?',(round_number,attempt_id)).fetchone()
                if row is None: raise NotFoundError('Round attempt not found')
                if row['status']!='COLLECTING': raise ConflictError(f"Round is {row['status']}")
                got={r[0] for r in db.execute('SELECT hospital_id FROM submissions WHERE round_number=? AND attempt_id=?',(round_number,attempt_id))}
                if got!=set(self.hospitals): raise ConflictError('Cannot complete an incomplete round')
                db.execute("UPDATE rounds SET status='COMPLETED',completed_at=? WHERE round_number=? AND attempt_id=?",(_iso(_now()),round_number,attempt_id)); db.commit()
            except Exception: db.rollback(); raise
        return self.get_round(round_number,attempt_id)

    def abort(self, round_number, attempt_id, reason):
        reason=reason.strip()
        if not reason or len(reason)>500: raise ValueError('Abort reason must be 1..500 characters')
        with self._connect() as db:
            db.execute('BEGIN IMMEDIATE')
            try:
                row=db.execute('SELECT status FROM rounds WHERE round_number=? AND attempt_id=?',(round_number,attempt_id)).fetchone()
                if row is None: raise NotFoundError('Round attempt not found')
                if row['status']!='COLLECTING': raise ConflictError(f"Round is {row['status']}")
                db.execute("UPDATE rounds SET status='ABORTED',aborted_at=?,abort_reason=? WHERE round_number=? AND attempt_id=?",(_iso(_now()),reason,round_number,attempt_id)); db.commit()
            except Exception: db.rollback(); raise
        return self.get_round(round_number,attempt_id)

    def submissions_for_audit(self, round_number, attempt_id):
        with self._connect() as db:
            rows=db.execute('SELECT hospital_id,submitted_at FROM submissions WHERE round_number=? AND attempt_id=? ORDER BY hospital_id',(round_number,attempt_id)).fetchall()
        return [dict(r) for r in rows]
