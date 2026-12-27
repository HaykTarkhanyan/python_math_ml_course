"""All the SQL of the app: people, the jobs they prepare for, their interviews, how the answers were judged, and what it all cost."""
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

TABLES = """
CREATE TABLE IF NOT EXISTS users (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    google_id    text NOT NULL UNIQUE,                           -- Google's number for this person. We never ask for the email address
    name         text NOT NULL,
    language     text NOT NULL DEFAULT 'hy' CHECK (language IN ('hy', 'en')),
    joined_at    timestamptz                                     -- when the class code was right. NULL = not yet
);
CREATE TABLE IF NOT EXISTS jobs (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id      uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    about        text NOT NULL,                                  -- the company, as pasted
    description  text NOT NULL,                                  -- the job, as pasted
    plan         jsonb NOT NULL,                                 -- what our model made of the two: see jobs.py
    added_at     timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS interviews (
    id           uuid PRIMARY KEY DEFAULT gen_random_uuid(),     -- long and random: nobody can guess it
    user_id      uuid NOT NULL REFERENCES users ON DELETE CASCADE,
    kind         text NOT NULL CHECK (kind IN ('live', 'voice', 'typed')),
    language     text NOT NULL CHECK (language IN ('hy', 'en')),
    questions    jsonb NOT NULL,                                 -- a copy: the bank may change, this interview does not
    job          jsonb,                                          -- a copy too. NULL = no particular job
    started_at   timestamptz NOT NULL DEFAULT now(),
    finished_at  timestamptz
);
CREATE TABLE IF NOT EXISTS turns (                               -- what was said, question by question
    interview_id uuid NOT NULL REFERENCES interviews ON DELETE CASCADE,
    position     int  NOT NULL,                                  -- 1, 2, 3 ...
    question_id  text NOT NULL,
    kind         text NOT NULL CHECK (kind IN ('question', 'follow_up')),
    asked        text NOT NULL,
    answer       text,                                           -- NULL = we are waiting for it
    answered_at  timestamptz,
    PRIMARY KEY (interview_id, position)
);
CREATE TABLE IF NOT EXISTS lines (                               -- what was said, live
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    interview_id uuid NOT NULL REFERENCES interviews ON DELETE CASCADE,
    who          text NOT NULL CHECK (who IN ('interviewer', 'candidate')),
    text         text NOT NULL,
    question_id  text,                                           -- the question they were talking about
    said_at      timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE IF NOT EXISTS checks (                              -- which points of a good answer were there
    interview_id uuid NOT NULL REFERENCES interviews ON DELETE CASCADE,
    question_id  text NOT NULL,
    points       jsonb NOT NULL,                                 -- [{verdict, quote, objected}], one for each point
    advice       text NOT NULL,
    checked_at   timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (interview_id, question_id)
);
CREATE TABLE IF NOT EXISTS costs (
    id           bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    payer        text NOT NULL,                                  -- not a user's id: whoever deletes the account does not get a new allowance
    what         text NOT NULL,
    most         float8 NOT NULL,                                -- set aside before the call
    dollars      float8 NOT NULL DEFAULT 0,                      -- the real price, known after it
    running      boolean NOT NULL DEFAULT true,
    paid_at      timestamptz NOT NULL DEFAULT now()
);
ALTER TABLE costs ADD COLUMN IF NOT EXISTS                       -- which interview it was for. NULL = the plan of a job, or before 28 December 2026
    interview_id uuid REFERENCES interviews ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS interviews_of_a_user ON interviews (user_id, started_at);
CREATE INDEX IF NOT EXISTS costs_by_time ON costs (paid_at);
"""
COUNTED = "CASE WHEN running THEN greatest(most, dollars) ELSE dollars END"          # a call that is still running counts in full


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
            db.execute("UPDATE costs SET running = false WHERE running")          # calls that a restart has cut off

    def close(self):
        self.pool.close()

    # three small helpers, so that every method below is only its SQL
    def one(self, sql, values=()):
        with self.pool.connection() as db:
            return db.execute(sql, values).fetchone()

    def many(self, sql, values=()):
        with self.pool.connection() as db:
            return db.execute(sql, values).fetchall()

    def do(self, sql, values=()):
        """Returns how many rows it changed."""
        with self.pool.connection() as db:
            return db.execute(sql, values).rowcount

    # ------------------------------------------------------------ people
    def sign_in(self, google_id, name):
        """The person with this Google account. The first time, a new one."""
        return self.one("""
            INSERT INTO users (google_id, name)
            VALUES (%s, %s)
            ON CONFLICT (google_id) DO UPDATE SET name = excluded.name
            RETURNING *
        """, (google_id, name))

    def read_user(self, user_id):
        return self.one("SELECT * FROM users WHERE id = %s", (user_id,))

    def join(self, user_id):
        self.do("UPDATE users SET joined_at = now() WHERE id = %s", (user_id,))

    def set_language(self, user_id, language):
        self.do("UPDATE users SET language = %s WHERE id = %s", (language, user_id))

    def delete_user(self, user_id):
        self.do("DELETE FROM users WHERE id = %s", (user_id,))   # and with it everything they have said: ON DELETE CASCADE

    # ------------------------------------------------------------ jobs
    def add_job(self, user_id, about, description, plan):
        return self.one("""
            INSERT INTO jobs (user_id, about, description, plan)
            VALUES (%s, %s, %s, %s)
            RETURNING id
        """, (user_id, about, description, Jsonb(plan)))["id"]

    def read_jobs(self, user_id):
        return self.many("""
            SELECT id, about, description, plan FROM jobs
            WHERE user_id = %s
            ORDER BY added_at DESC
        """, (user_id,))

    def delete_job(self, user_id, job_id):
        return self.do("DELETE FROM jobs WHERE id = %s AND user_id = %s", (job_id, user_id))

    # ------------------------------------------------------------ interviews
    def start_interview(self, user_id, kind, language, questions, job, first_turn=None):
        with self.pool.connection() as db:                       # both rows are saved, or neither
            interview = db.execute("""
                INSERT INTO interviews (user_id, kind, language, questions, job)
                VALUES (%s, %s, %s, %s, %s)
                RETURNING id
            """, (user_id, kind, language, Jsonb(questions), job and Jsonb(job))).fetchone()
            if first_turn:
                add_turn(db, interview["id"], 1, first_turn)
        return interview["id"]

    def read_interview(self, user_id, interview_id):
        """Only for the person whose interview it is. For everybody else it does not exist."""
        with self.pool.connection() as db:
            interview = db.execute("""
                SELECT * FROM interviews
                WHERE id = %s AND user_id = %s
            """, (interview_id, user_id)).fetchone()
            if interview is None:
                return None
            for table, order in (("turns", "position"), ("lines", "id"), ("checks", "checked_at")):
                interview[table] = db.execute(f"""
                    SELECT * FROM {table}
                    WHERE interview_id = %s
                    ORDER BY {order}
                """, (interview_id,)).fetchall()
        return interview

    def read_interviews(self, user_id):
        """The history: every interview in which something was said, the newest first."""
        return self.many("""
            SELECT id, kind, language, questions, job, started_at, finished_at,
                   (SELECT json_object_agg(question_id, points) FROM checks WHERE interview_id = interviews.id) AS checks
            FROM interviews
            WHERE user_id = %s
              AND (EXISTS (SELECT FROM turns WHERE interview_id = interviews.id AND answer IS NOT NULL)
                   OR EXISTS (SELECT FROM lines WHERE interview_id = interviews.id AND who = 'candidate'))
            ORDER BY started_at DESC
        """, (user_id,))

    def delete_interview(self, user_id, interview_id):
        return self.do("DELETE FROM interviews WHERE id = %s AND user_id = %s", (interview_id, user_id))

    def finish(self, interview_id):
        with self.pool.connection() as db:
            finish(db, interview_id)

    def add_line(self, interview_id, who, text, question_id):
        self.do("""
            INSERT INTO lines (interview_id, who, text, question_id)
            VALUES (%s, %s, %s, %s)
        """, (interview_id, who, text, question_id))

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

    # ------------------------------------------------------------ how the answers were judged
    def save_check(self, interview_id, question_id, points, advice):
        self.do("""
            INSERT INTO checks (interview_id, question_id, points, advice)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT DO NOTHING
        """, (interview_id, question_id, Jsonb(points), advice))

    def object_to(self, interview_id, question_id, point, objected):
        """The candidate says: I did say this. The model's own verdict stays next to it."""
        return self.do("""
            UPDATE checks
            SET points = jsonb_set(points, ARRAY[%s::text, 'objected'], to_jsonb(%s::boolean))
            WHERE interview_id = %s AND question_id = %s AND %s < jsonb_array_length(points)
        """, (str(point), objected, interview_id, question_id, point))

    def latest_checks(self, user_id):
        """For every question this person has answered: how it went the last time, and how often it was asked."""
        return self.many("""
            SELECT DISTINCT ON (question_id) question_id, interview_id, points,
                   count(*) OVER (PARTITION BY question_id) AS times
            FROM checks JOIN interviews ON interviews.id = interview_id
            WHERE user_id = %s
            ORDER BY question_id, checked_at DESC
        """, (user_id,))

    # ------------------------------------------------------------ money
    def spent(self, payer):
        """Dollars: what everybody has spent today, and what this person has spent this month (UTC)."""
        with self.pool.connection() as db:
            return spent(db, payer)

    def cost_of(self, interview_id):
        """Dollars for everything in this interview. None: it was held before costs knew their interview."""
        return self.one("SELECT sum(dollars) AS dollars FROM costs WHERE interview_id = %s", (interview_id,))["dollars"]

    def set_aside(self, payer, what, most, allowed, interview_id=None):
        """`allowed(today, this_month)` looks at what was spent and raises if this call would be too much."""
        with self.pool.connection() as db:
            db.execute("SELECT pg_advisory_xact_lock(1)")        # one at a time: 30 people must not all see the same last cent
            allowed(*spent(db, payer))
            return db.execute("""
                INSERT INTO costs (payer, what, most, interview_id)
                VALUES (%s, %s, %s, %s)
                RETURNING id
            """, (payer, what, most, interview_id)).fetchone()["id"]

    def set_cost(self, cost_id, dollars, running):
        self.do("UPDATE costs SET dollars = %s, running = %s WHERE id = %s", (dollars, running, cost_id))


def spent(db, payer):
    row = db.execute(f"""
        SELECT coalesce(sum({COUNTED}) FILTER (WHERE paid_at >= date_trunc('day', now(), 'UTC')), 0) AS today,
               coalesce(sum({COUNTED}) FILTER (WHERE payer = %s), 0) AS this_month
        FROM costs
        WHERE paid_at >= date_trunc('month', now(), 'UTC')
    """, (payer,)).fetchone()
    return row["today"], row["this_month"]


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
