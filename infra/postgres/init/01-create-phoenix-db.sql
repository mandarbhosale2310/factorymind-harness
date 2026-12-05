-- Runs once on first Postgres container start.
-- Phoenix gets its own database; the harness (checkpointer, audit log) uses POSTGRES_DB.
CREATE DATABASE phoenix;
