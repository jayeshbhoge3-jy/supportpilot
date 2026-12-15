"""write confirmations for human-in-the-loop actions

Revision ID: 8f2c41d7a9b0
Revises: 7ecbea7290c1
Create Date: 2026-12-14 06:30:00.000000
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "8f2c41d7a9b0"
down_revision: str | None = "7ecbea7290c1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "confirmations",
        sa.Column("conversation_id", sa.UUID(), nullable=False),
        sa.Column("run_id", sa.UUID(), nullable=False),
        sa.Column("customer_id", sa.UUID(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("order_number", sa.Text(), nullable=True),
        sa.Column("amount", sa.Numeric(precision=10, scale=2), nullable=True),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("status", sa.Text(), server_default="pending", nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("proposal_key", sa.Text(), nullable=False),
        sa.Column("idempotency_key", sa.Text(), nullable=True),
        sa.Column(
            "result",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("consumed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint("kind IN ('refund','ticket')", name="confirmations_kind"),
        sa.CheckConstraint(
            "status IN ('pending','approved','declined','expired','consumed')",
            name="confirmations_status",
        ),
        sa.CheckConstraint(
            "amount IS NULL OR amount > 0", name="confirmations_amount_positive"
        ),
        sa.CheckConstraint(
            "kind <> 'refund' OR (order_number IS NOT NULL AND amount IS NOT NULL)",
            name="confirmations_refund_fields",
        ),
        sa.ForeignKeyConstraint(["conversation_id"], ["conversations.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["run_id"], ["agent_runs.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["customer_id"], ["customers.id"]),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("proposal_key"),
        sa.UniqueConstraint("idempotency_key"),
    )
    op.create_index(
        "confirmations_conv_idx",
        "confirmations",
        ["conversation_id", sa.literal_column("created_at DESC")],
        unique=False,
    )
    op.add_column("refunds", sa.Column("confirmation_id", sa.UUID(), nullable=True))
    op.create_foreign_key(
        "refunds_confirmation_fk",
        "refunds",
        "confirmations",
        ["confirmation_id"],
        ["id"],
    )
    op.create_unique_constraint("refunds_confirmation_id_key", "refunds", ["confirmation_id"])


def downgrade() -> None:
    op.drop_constraint("refunds_confirmation_id_key", "refunds", type_="unique")
    op.drop_constraint("refunds_confirmation_fk", "refunds", type_="foreignkey")
    op.drop_column("refunds", "confirmation_id")
    op.drop_index("confirmations_conv_idx", table_name="confirmations")
    op.drop_table("confirmations")
