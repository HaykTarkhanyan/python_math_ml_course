"""All the SQL of the app. An interview, and what was said in it: `turns` when it goes question by question, `lines` when it is live."""
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

TABLES = """
CREATE TABLE IF NOT EXISTS interviews (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),     -- long and random: nobody can guess it
    topic        text NOT NULL,
    language     text NOT NULL CHECK (language IN ('hy', 'en')),
    question_ids text[] NOT NULL,                                -- the plan, chosen at the start
    started_at   timestamptz NOT NULL DEFAULT now(),
    finished_at  timestamptz
);
CREATE TABLE IF NOT EXISTS turns (
    interview_id uuid NOT NULL REFERENCES interviews ON DELETE CASCADE,
    position     int  NOT NULL,                                  -- 1, 2, 3 ...
    question_id  text NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('question', 'follow_up')),
    asked        text NOT NULL,
    answer       text,                                           -- NULL = we are waiting for it
    answered_at  timestamptz,
    PRIMARY KEY (interview_id, position)
);
CREATE TABLE IF NOT EXISTS lines (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    interview_id uuid NOT NULL REFERENCES interviews ON DELETE CASCADE,
    who          text NOT NULL CHECK (who IN ('interviewer', 'candidate')),
    text         text NOT NULL,
    question_id  text,                                           -- the question they were talking about
    said_at      timestamptz NOT NULL DEFAULT now()
);
"""


class AlreadyAnswered(Exception):
    """The same answer arrived twice, for example after a double click."""


class Database:
    def __init__(self, url):
        if not url:
            raise RuntimeError("DATABASE_URL is not set (on your laptop: in .env)")
        # a few open connections, shared by everybody. A free database falls asleep, so each one is checked before use
        self.pool = ConnectionPool(url, min_size=1, max_size=5, check=ConnectionPool.check_connection,
                                   kwargs={"row_factory": dict_row}, open=False)

    def open(self):
        self.pool.open(wait=True, timeout=30)                    # a wrong address stops the start, not the first visitor
        with self.pool.connection() as db:
            db.execute(TABLES)

    def close(self):
        self.pool.close()

    def start_interview(self, topic, language, question_ids, first_turn=None):
        with self.pool.connection() as db:                       # both rows are saved, or neither
            interview = db.execute("""
                INSERT INTO interviews (topic, language, question_ids)
                VALUES (%s, %s, %s)
                RETURNING id
            """, (topic, language, question_ids)).fetchone()
            if first_turn:
                add_turn(db, interview["id"], 1, first_turn)
        return interview["id"]

    def read_interview(self, interview_id):
        with self.pool.connection() as db:
            interview = db.execute("""
                SELECT * FROM interviews
                WHERE id = %s
            """, (interview_id,)).fetchone()
            if interview is None:
                return None
            interview["turns"] = db.execute("""
                SELECT * FROM turns
                WHERE interview_id = %s
                ORDER BY position
            """, (interview_id,)).fetchall()
            interview["lines"] = db.execute("""
                SELECT who, text, question_id FROM lines
                WHERE interview_id = %s
                ORDER BY id
            """, (interview_id,)).fetchall()
        return interview

    def add_line(self, interview_id, who, text, question_id):
        with self.pool.connection() as db:
            db.execute("""
                INSERT INTO lines (interview_id, who, text, question_id)
                VALUES (%s, %s, %s, %s)
            """, (interview_id, who, text, question_id))

    def finish(self, interview_id):
        with self.pool.connection() as db:
            finish(db, interview_id)

    def save_answer(self, interview_id, position, answer, next_turn):
        """Save the answer and what comes next: a new turn, or the end."""
        with self.pool.connection() as db:
            # 1. the answer, but only if there is none yet
            saved = db.execute("""
                UPDATE turns
                SET answer = %s, answered_at = now()
                WHERE interview_id = %s AND position = %s AND answer IS NULL
            """, (answer, interview_id, position))
            if saved.rowcount == 0:
                raise AlreadyAnswered

            # 2. what comes next
            if next_turn:
                add_turn(db, interview_id, position + 1, next_turn)
            else:
                finish(db, interview_id)


def finish(db, interview_id):
    db.execute("""
        UPDATE interviews
        SET finished_at = now()
        WHERE id = %s
    """, (interview_id,))


def add_turn(db, interview_id, position, turn):
    db.execute("""
        INSERT INTO turns (interview_id, position, question_id, kind, asked)
        VALUES (%s, %s, %s, %s, %s)
    """, (interview_id, position, turn["question_id"], turn["kind"], turn["asked"]))
