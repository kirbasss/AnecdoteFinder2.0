"""add feed session collection feedback

Revision ID: 0002_feed_collection
Revises: 0001_create_bootstrap_tables
Create Date: 2026-09-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002_feed_collection"
down_revision = "0001_create_bootstrap_tables"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "feed_sessions",
        sa.Column(
            "collection_feedback",
            postgresql.ENUM(
                "VIEW",
                "LIKE",
                "DISLIKE",
                name="interaction_event_type",
                create_type=False,
            ),
            nullable=True,
        ),
    )


def downgrade() -> None:
    op.drop_column("feed_sessions", "collection_feedback")
