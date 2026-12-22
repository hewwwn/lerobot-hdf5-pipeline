-- Metadata store for the robot episode pipeline.
-- One schema for SQLite and PostgreSQL. `id INTEGER PRIMARY KEY` is SQLite's
-- auto-increment key; pipeline/catalog.py rewrites it to an identity column
-- for PostgreSQL. Sizes are BIGINT: raw videos and episode files can pass 2 GB.

CREATE TABLE IF NOT EXISTS dataset (
    id              INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    source_repo     TEXT NOT NULL,          -- e.g. lerobot/koch_pick_place_5_lego
    source_revision TEXT NOT NULL,          -- git sha of the source dataset
    license         TEXT,
    fps             REAL NOT NULL,
    registered_at   TEXT NOT NULL
);

-- Every raw file as it sits on the NAS, with its checksum at ingest time.
CREATE TABLE IF NOT EXISTS raw_file (
    id            INTEGER PRIMARY KEY,
    dataset_id    INTEGER NOT NULL REFERENCES dataset(id),
    path          TEXT NOT NULL,            -- relative to the raw dataset root
    sha256        TEXT NOT NULL,
    bytes         BIGINT NOT NULL,
    registered_at TEXT NOT NULL,
    UNIQUE (dataset_id, path)
);

CREATE TABLE IF NOT EXISTS episode (
    id            INTEGER PRIMARY KEY,
    dataset_id    INTEGER NOT NULL REFERENCES dataset(id),
    episode_index INTEGER NOT NULL,
    length        INTEGER NOT NULL,         -- frames according to the source metadata
    task          TEXT,
    source_json   TEXT NOT NULL,            -- which raw files / time ranges hold this episode
    UNIQUE (dataset_id, episode_index)
);

-- A dataset version is one set of conversion settings. Episodes are converted
-- into a version; older versions stay on disk until they are retired.
CREATE TABLE IF NOT EXISTS dataset_version (
    id                INTEGER PRIMARY KEY,
    dataset_id        INTEGER NOT NULL REFERENCES dataset(id),
    version           TEXT NOT NULL,        -- e.g. v1, v2
    converter_version TEXT NOT NULL,
    params_json       TEXT NOT NULL,        -- image codec, chunking, derived fields
    created_at        TEXT NOT NULL,
    max_invalid_fraction REAL NOT NULL DEFAULT 0.05,  -- share of episodes that may be quarantined
    status            TEXT NOT NULL DEFAULT 'building',   -- building | held | complete | retired
    manifest_sha256   TEXT,                 -- set when the version is complete
    UNIQUE (dataset_id, version)
);

-- One converted HDF5 file per (episode, version). This row is the unit of
-- retry and backfill: status moves pending -> ok | failed.
CREATE TABLE IF NOT EXISTS episode_file (
    id                 INTEGER PRIMARY KEY,
    episode_id         INTEGER NOT NULL REFERENCES episode(id),
    dataset_version_id INTEGER NOT NULL REFERENCES dataset_version(id),
    path               TEXT,
    sha256             TEXT,
    bytes              BIGINT,
    status             TEXT NOT NULL DEFAULT 'pending',  -- pending | running | ok | invalid | failed | corrupt
    attempts           INTEGER NOT NULL DEFAULT 0,
    last_error         TEXT,
    input_sha256       TEXT,                -- hash of the raw inputs used, for staleness checks
    content_sha256     TEXT,                -- hash of state+action, for duplicate detection
    updated_at         TEXT NOT NULL,
    UNIQUE (episode_id, dataset_version_id)
);

CREATE TABLE IF NOT EXISTS validation_result (
    id              INTEGER PRIMARY KEY,
    episode_file_id INTEGER NOT NULL REFERENCES episode_file(id),
    check_name      TEXT NOT NULL,
    passed          INTEGER NOT NULL,       -- 1 = passed, 0 = failed
    severity        TEXT NOT NULL,          -- error | warning
    detail_json     TEXT NOT NULL,
    checked_at      TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS pipeline_run (
    id          INTEGER PRIMARY KEY,
    command     TEXT NOT NULL,
    params_json TEXT NOT NULL,
    git_commit  TEXT,
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    status      TEXT NOT NULL DEFAULT 'running'
);

CREATE TABLE IF NOT EXISTS run_event (
    id          INTEGER PRIMARY KEY,
    run_id      INTEGER NOT NULL REFERENCES pipeline_run(id),
    episode_id  INTEGER REFERENCES episode(id),
    step        TEXT NOT NULL,
    status      TEXT NOT NULL,
    duration_ms INTEGER,
    message     TEXT,
    at          TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_episode_file_status ON episode_file (dataset_version_id, status);
CREATE INDEX IF NOT EXISTS idx_validation_file ON validation_result (episode_file_id);
CREATE INDEX IF NOT EXISTS idx_run_event_run ON run_event (run_id);
