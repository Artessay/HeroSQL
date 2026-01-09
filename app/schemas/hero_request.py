"""Pydantic v2 schema for the process endpoint request body.
All fields must be non-empty strings with reasonable maximum lengths.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, ConfigDict


class HeroRequest(BaseModel):
    """Input payload for /hero.

    db_name: name of the database (non-empty, max 128 chars)
    question: natural language question (non-empty, max 4096 chars)
    sql: SQL text to be executed or analyzed (non-empty, max 8192 chars)
    """

    db_name: str = Field(min_length=1, max_length=128)
    question: str = Field(min_length=1, max_length=4096)
    sql: str = Field(min_length=1, max_length=8192)

    # Strip leading/trailing whitespace to reduce accidental validation failures
    model_config = ConfigDict(str_strip_whitespace=True)
