"""add user settings last mailing sent at

Revision ID: 0003_settings_mailing
Revises: 0002_feed_collection
Create Date: 2026-09-03
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0003_settings_mailing"
down_revision = "0002_feed_collection"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "user_settings",
        sa.Column("last_mailing_sent_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("user_settings", "last_mailing_sent_at")
