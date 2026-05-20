"""Database migrations package.

Schema versioning for DuckDB (OHLCV/signals) and SQLite (documents).
Migrations run automatically on first connection via ``CREATE TABLE IF NOT EXISTS``
DDL in each storage module.  This package is reserved for future additive
migrations when columns or indexes need to be added to existing tables.
"""
