"""Пользователи и независимые партии"""

import sqlalchemy as sa
from alembic import op

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("username", sa.String(), primary_key=True),
        sa.Column("password_hash", sa.String(), nullable=False),
    )
    op.create_table(
        "game_sessions",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column(
            "owner", sa.String(), sa.ForeignKey("users.username"), nullable=False
        ),
        sa.Column("world", sa.String(), nullable=False),
        sa.Column("actor_id", sa.Integer(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("run", sa.JSON(), nullable=False),
        sa.Column("turns", sa.JSON(), nullable=False),
    )
    op.create_index("ix_game_sessions_owner", "game_sessions", ["owner"])


def downgrade() -> None:
    op.drop_table("game_sessions")
    op.drop_table("users")
