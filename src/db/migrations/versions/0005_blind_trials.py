"""Persist frozen recommendation lists and blind votes."""

import sqlalchemy as sa
from alembic import op

revision = "0005_blind_trials"
down_revision = "0004_recommendation_mode"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "blind_trials",
        sa.Column("id", sa.Integer, primary_key=True),
        sa.Column("user_id", sa.Integer, sa.ForeignKey("users.id", ondelete="CASCADE"), index=True),
        sa.Column("version", sa.String, nullable=False),
        sa.Column("baseline", sa.JSON, nullable=False),
        sa.Column("ranked", sa.JSON, nullable=False),
        sa.Column("presentation", sa.JSON, nullable=False),
        sa.Column("votes", sa.JSON, nullable=False),
        sa.Column("completed", sa.Boolean, nullable=False),
        sa.Column(
            "created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
        sa.Column(
            "updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False
        ),
    )


def downgrade() -> None:
    op.drop_table("blind_trials")
