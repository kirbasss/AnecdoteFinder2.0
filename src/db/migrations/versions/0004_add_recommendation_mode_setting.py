"""add recommendation mode setting

Revision ID: 0004_recommendation_mode
Revises: 0003_settings_mailing
Create Date: 2026-09-04
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_recommendation_mode"
down_revision = "0003_settings_mailing"
branch_labels = None
depends_on = None

recommendation_mode_enum = sa.Enum(
    "MIXED",
    "PERSONALIZED",
    "RANDOM",
    name="recommendation_mode",
)


def upgrade() -> None:
    bind = op.get_bind()
    recommendation_mode_enum.create(bind, checkfirst=True)
    op.add_column(
        "user_settings",
        sa.Column(
            "recommendation_mode",
            recommendation_mode_enum,
            server_default="MIXED",
            nullable=False,
        ),
    )
    op.alter_column("user_settings", "recommendation_mode", server_default=None)


def downgrade() -> None:
    op.drop_column("user_settings", "recommendation_mode")
    recommendation_mode_enum.drop(op.get_bind(), checkfirst=True)
