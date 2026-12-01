"""SQLite persistence with short, per-operation transactions across API workers."""
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import json
import sqlite3
from zoneinfo import ZoneInfo
from app import config


def utc_now():return datetime.now(timezone.utc).isoformat(timespec='microseconds')


LOG_FIELDS={'stress','mood','fatigue','tension_share','steps','calories','distance','active_mins',
            'lightly_active_minutes','moderately_active_minutes','very_active_minutes','sedentary_minutes',
            'bpm','bpm_std','bpm_max','resting_hr','rmssd','nremhr','full_sleep_breathing_rate',
            'steps_coverage','calories_coverage','distance_coverage','bpm_coverage','sleep_efficiency',
            'subjective_at','wearable_metadata_json'}


class Database:
    def __init__(self,path=None):self.path=Path(path or config.DB_PATH)

    @contextmanager
    def connection(self,write=False):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        con=sqlite3.connect(str(self.path),timeout=30,isolation_level=None)
        con.row_factory=sqlite3.Row
        con.execute('PRAGMA foreign_keys=ON');con.execute('PRAGMA busy_timeout=30000')
        try:
            if write:con.execute('BEGIN IMMEDIATE')
            yield con
            if write:con.commit()
        except Exception:
            if write:con.rollback()
            raise
        finally:con.close()

    def initialize(self):
        with self.connection() as c:
            c.execute('PRAGMA journal_mode=WAL')
            c.executescript('''
            CREATE TABLE IF NOT EXISTS users(user_id TEXT PRIMARY KEY,created_at TEXT NOT NULL,timezone TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS daily_logs(
              user_id TEXT NOT NULL REFERENCES users(user_id),date TEXT NOT NULL,
              stress REAL,mood REAL,fatigue REAL,tension_share REAL,steps REAL,calories REAL,distance REAL,active_mins REAL,
              lightly_active_minutes REAL,moderately_active_minutes REAL,very_active_minutes REAL,sedentary_minutes REAL,
              bpm REAL,bpm_std REAL,bpm_max REAL,resting_hr REAL,rmssd REAL,nremhr REAL,full_sleep_breathing_rate REAL,
              steps_coverage REAL,calories_coverage REAL,distance_coverage REAL,bpm_coverage REAL,
              sleep_efficiency REAL,outcome_recorded_at TEXT,subjective_at TEXT,wearable_metadata_json TEXT,updated_at TEXT NOT NULL,
              PRIMARY KEY(user_id,date));
            CREATE TABLE IF NOT EXISTS predictions(
              id INTEGER PRIMARY KEY AUTOINCREMENT,user_id TEXT NOT NULL REFERENCES users(user_id),date TEXT NOT NULL,
              model_version TEXT NOT NULL,predicted_se REAL NOT NULL,interval_low REAL NOT NULL,interval_high REAL NOT NULL,
              prob_poor REAL NOT NULL,modalities_present TEXT NOT NULL,created_at TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS predictions_user_date ON predictions(user_id,date,id);
            CREATE TABLE IF NOT EXISTS model_registry(version TEXT PRIMARY KEY,artifact_path TEXT NOT NULL,metrics_json TEXT NOT NULL,
              is_active INTEGER NOT NULL DEFAULT 0 CHECK(is_active IN(0,1)),created_at TEXT NOT NULL);
            CREATE UNIQUE INDEX IF NOT EXISTS one_active_model ON model_registry(is_active) WHERE is_active=1;
            ''')
            if 'outcome_recorded_at' not in {r['name'] for r in c.execute('PRAGMA table_info(daily_logs)')}:
                c.execute('ALTER TABLE daily_logs ADD COLUMN outcome_recorded_at TEXT')
                c.execute('UPDATE daily_logs SET outcome_recorded_at=updated_at WHERE sleep_efficiency IS NOT NULL')

    def user(self,user_id,tz=None):
        if tz is not None:ZoneInfo(tz)
        with self.connection(write=True) as c:
            c.execute('INSERT OR IGNORE INTO users VALUES(?,?,?)',(user_id,utc_now(),tz or 'UTC'))
            row=dict(c.execute('SELECT * FROM users WHERE user_id=?',(user_id,)).fetchone())
            if tz is not None and row['timezone']!=tz:raise ValueError('Use the registered user timezone')
            return row

    def upsert_log(self,user_id,date,values,tz=None):
        self.user(user_id,tz)
        if set(values)-LOG_FIELDS:raise ValueError('Unknown log fields: '+str(sorted(set(values)-LOG_FIELDS)))
        with self.connection(write=True) as c:
            c.execute('INSERT OR IGNORE INTO daily_logs(user_id,date,updated_at) VALUES(?,?,?)',(user_id,str(date),utc_now()))
            if values:
                fields=list(values)
                c.execute('UPDATE daily_logs SET '+','.join(f'{f}=?' for f in fields)+',updated_at=? WHERE user_id=? AND date=?',
                          [values[f] for f in fields]+[utc_now(),user_id,str(date)])
                if values.get('sleep_efficiency') is not None:
                    c.execute('UPDATE daily_logs SET outcome_recorded_at=COALESCE(outcome_recorded_at,?) WHERE user_id=? AND date=?',
                              (utc_now(),user_id,str(date)))

    def logs(self,user_id,through=None):
        with self.connection() as c:
            sql='SELECT * FROM daily_logs WHERE user_id=?';args=[user_id]
            if through is not None:sql+=' AND date<=?';args.append(str(through))
            return [dict(r) for r in c.execute(sql+' ORDER BY date',args)]

    def save_prediction(self,user_id,date,forecast):
        with self.connection(write=True) as c:
            cur=c.execute('''INSERT INTO predictions(user_id,date,model_version,predicted_se,interval_low,interval_high,
                         prob_poor,modalities_present,created_at) VALUES(?,?,?,?,?,?,?,?,?)''',
                         (user_id,str(date),forecast['model_version'],forecast['predicted_se'],*forecast['interval90'],
                          forecast['prob_se_below_threshold'],json.dumps(forecast['modalities_used']),utc_now()))
            return cur.lastrowid

    def scored_predictions(self,user_id):
        with self.connection() as c:
            return [dict(r) for r in c.execute('''
              SELECT p.*,l.sleep_efficiency FROM daily_logs l JOIN predictions p ON p.id=(
                SELECT MAX(p2.id) FROM predictions p2 WHERE p2.user_id=l.user_id AND p2.date=l.date AND p2.created_at<l.outcome_recorded_at)
              WHERE l.user_id=? AND l.sleep_efficiency IS NOT NULL ORDER BY l.date,p.id''',(user_id,))]
