"""Immutable model/report bundles; SQLite atomically switches the active pair."""
from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
from uuid import uuid4

import joblib

from app import config
from app.db import Database,utc_now

MODEL_PATH = config.MODELS_DIR / "current_model.joblib"
REPORT_PATH = config.RESULTS_DIR / "last_train_report.json"
_DEFAULT_MODEL_PATH = MODEL_PATH


def database_path():
    # Isolate legacy callers which override artifact paths (including API tests).
    return MODEL_PATH.parent/'registry.sqlite' if MODEL_PATH!=_DEFAULT_MODEL_PATH else config.DB_PATH


def store():
    db=Database(database_path());db.initialize();return db


def _atomic_write(path,writer):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fd,name=tempfile.mkstemp(prefix='.'+path.name+'.',suffix='.tmp',dir=path.parent);os.close(fd)
    try:
        writer(Path(name))
        # Windows FlushFileBuffers requires a writable file descriptor.
        with open(name,'r+b') as f:os.fsync(f.fileno())
        os.replace(name,path)
    finally:
        if os.path.exists(name):os.unlink(name)


def save(model,report,*,database=None,models_dir=None,compatibility=True):
    db=database or store();db.initialize();version=uuid4().hex
    artifact=Path(models_dir or MODEL_PATH.parent)/'versions'/version/'bundle.joblib'
    metrics={**report,'model_version':version,'saved_at':utc_now()}
    encoded=json.dumps(metrics,default=float,allow_nan=False)
    _atomic_write(artifact,lambda p:joblib.dump({'version':version,'model':model,'report':metrics},p))
    try:
        with db.connection(write=True) as c:
            c.execute('UPDATE model_registry SET is_active=0 WHERE is_active=1')
            c.execute('INSERT INTO model_registry VALUES(?,?,?,?,?)',(version,str(artifact.resolve()),encoded,1,metrics['saved_at']))
    except Exception:
        artifact.unlink(missing_ok=True)
        raise
    if compatibility:
        # Historical research aliases; API reads always use the committed bundle.
        _atomic_write(MODEL_PATH,lambda p:joblib.dump(model,p))
        _atomic_write(REPORT_PATH,lambda p:p.write_text(encoded,encoding='utf-8'))
    return metrics


def load_active(database=None):
    db=database or store()
    with db.connection() as c:row=c.execute('SELECT * FROM model_registry WHERE is_active=1').fetchone()
    if row is None:return None
    record=dict(row);bundle=joblib.load(record['artifact_path']);report=json.loads(record['metrics_json'])
    if bundle['version']!=record['version'] or bundle['report']!=report:
        raise RuntimeError('Model/report bundle does not match the active registry version')
    return bundle['model'],report,record['version']


def load_model(database=None):
    active=load_active(database)
    if active:return active[0]
    return joblib.load(MODEL_PATH) if database is None and MODEL_PATH.exists() else None


def load_report(database=None):
    active=load_active(database)
    if active:return active[1]
    return json.loads(REPORT_PATH.read_text()) if database is None and REPORT_PATH.exists() else None
