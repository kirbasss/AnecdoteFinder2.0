"""create bootstrap tables

Revision ID: 0001_create_bootstrap_tables
Revises:
Create Date: 2026-09-01
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_create_bootstrap_tables"
down_revision = None
branch_labels = None
depends_on = None


feed_session_type = postgresql.ENUM(
    "SEARCH",
    "SIMILAR",
    "RECOMMENDATION",
    "LIKED",
    "DISLIKED",
    "COLLECTION_SEARCH",
    name="feed_session_type",
    create_type=False,
)
interaction_event_type = postgresql.ENUM(
    "VIEW",
    "LIKE",
    "DISLIKE",
    name="interaction_event_type",
    create_type=False,
)
interaction_context_type = postgresql.ENUM(
    "SEARCH",
    "SIMILAR",
    "RECOMMENDATION",
    "LIKED_COLLECTION",
    "DISLIKED_COLLECTION",
    name="interaction_context_type",
    create_type=False,
)
mailing_frequency = postgresql.ENUM(
    "DAILY",
    "TWICE_DAILY",
    "WEEKLY",
    name="mailing_frequency",
    create_type=False,
)


def upgrade() -> None:
    bind = op.get_bind()
    feed_session_type.create(bind, checkfirst=True)
    interaction_event_type.create(bind, checkfirst=True)
    interaction_context_type.create(bind, checkfirst=True)
    mailing_frequency.create(bind, checkfirst=True)

    op.create_table(
        "users",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("telegram_user_id", sa.BigInteger(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_users")),
    )
    op.create_index(op.f("ix_users_telegram_user_id"), "users", ["telegram_user_id"], unique=True)

    op.create_table(
        "jokes",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("source", sa.String(length=255), nullable=True),
        sa.Column("is_active", sa.Boolean(), server_default=sa.text("true"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_jokes")),
    )

    op.create_table(
        "user_settings",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column(
            "mailing_enabled",
            sa.Boolean(),
            server_default=sa.text("false"),
            nullable=False,
        ),
        sa.Column("mailing_frequency", mailing_frequency, nullable=False),
        sa.Column("mailing_time", sa.Time(timezone=False), nullable=False),
        sa.Column("view_repeat_days", sa.Integer(), nullable=True),
        sa.Column("dislike_repeat_days", sa.Integer(), nullable=True),
        sa.Column(
            "notifications_enabled",
            sa.Boolean(),
            server_default=sa.text("true"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_user_settings_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_user_settings")),
    )
    op.create_index(op.f("ix_user_settings_user_id"), "user_settings", ["user_id"], unique=True)

    op.create_table(
        "interactions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("joke_id", sa.Integer(), nullable=False),
        sa.Column("event_type", interaction_event_type, nullable=False),
        sa.Column("context_type", interaction_context_type, nullable=False),
        sa.Column("context_id", sa.String(length=64), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["joke_id"],
            ["jokes.id"],
            name=op.f("fk_interactions_joke_id_jokes"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_interactions_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_interactions")),
    )
    op.create_index(op.f("ix_interactions_context_id"), "interactions", ["context_id"])
    op.create_index(op.f("ix_interactions_joke_id"), "interactions", ["joke_id"])
    op.create_index(op.f("ix_interactions_user_id"), "interactions", ["user_id"])

    op.create_table(
        "feed_sessions",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("user_id", sa.Integer(), nullable=False),
        sa.Column("type", feed_session_type, nullable=False),
        sa.Column("query", sa.Text(), nullable=True),
        sa.Column("source_joke_id", sa.Integer(), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.ForeignKeyConstraint(
            ["source_joke_id"],
            ["jokes.id"],
            name=op.f("fk_feed_sessions_source_joke_id_jokes"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("fk_feed_sessions_user_id_users"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_feed_sessions")),
    )
    op.create_index(op.f("ix_feed_sessions_source_joke_id"), "feed_sessions", ["source_joke_id"])
    op.create_index(op.f("ix_feed_sessions_user_id"), "feed_sessions", ["user_id"])

    op.create_table(
        "feed_items",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("feed_session_id", sa.Integer(), nullable=False),
        sa.Column("joke_id", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("score", sa.Float(), nullable=True),
        sa.ForeignKeyConstraint(
            ["feed_session_id"],
            ["feed_sessions.id"],
            name=op.f("fk_feed_items_feed_session_id_feed_sessions"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["joke_id"],
            ["jokes.id"],
            name=op.f("fk_feed_items_joke_id_jokes"),
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_feed_items")),
        sa.UniqueConstraint(
            "feed_session_id",
            "position",
            name=op.f("uq_feed_items_feed_session_id"),
        ),
    )
    op.create_index(op.f("ix_feed_items_feed_session_id"), "feed_items", ["feed_session_id"])
    op.create_index(op.f("ix_feed_items_joke_id"), "feed_items", ["joke_id"])


def downgrade() -> None:
    op.drop_index(op.f("ix_feed_items_joke_id"), table_name="feed_items")
    op.drop_index(op.f("ix_feed_items_feed_session_id"), table_name="feed_items")
    op.drop_table("feed_items")

    op.drop_index(op.f("ix_feed_sessions_user_id"), table_name="feed_sessions")
    op.drop_index(op.f("ix_feed_sessions_source_joke_id"), table_name="feed_sessions")
    op.drop_table("feed_sessions")

    op.drop_index(op.f("ix_interactions_user_id"), table_name="interactions")
    op.drop_index(op.f("ix_interactions_joke_id"), table_name="interactions")
    op.drop_index(op.f("ix_interactions_context_id"), table_name="interactions")
    op.drop_table("interactions")

    op.drop_index(op.f("ix_user_settings_user_id"), table_name="user_settings")
    op.drop_table("user_settings")

    op.drop_table("jokes")

    op.drop_index(op.f("ix_users_telegram_user_id"), table_name="users")
    op.drop_table("users")

    bind = op.get_bind()
    mailing_frequency.drop(bind, checkfirst=True)
    interaction_context_type.drop(bind, checkfirst=True)
    interaction_event_type.drop(bind, checkfirst=True)
    feed_session_type.drop(bind, checkfirst=True)
