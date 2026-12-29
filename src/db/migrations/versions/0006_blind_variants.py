"""Keep all ordered lists for multi-configuration blind trials."""

import sqlalchemy as sa
from alembic import op

revision = "0006_blind_variants"
down_revision = "0005_blind_trials"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("blind_trials", sa.Column("variants", sa.JSON, nullable=True))


def downgrade() -> None:
    op.drop_column("blind_trials", "variants")
