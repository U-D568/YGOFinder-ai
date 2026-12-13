"""make konami_id unique

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-13 17:30:00
"""

from alembic import op

revision = '0002'
down_revision = '0001'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_unique_constraint(op.f('uq_cards_konami_id'), 'cards', ['konami_id'])
    op.drop_index(op.f('ix_cards_konami_id'), table_name='cards')


def downgrade() -> None:
    op.create_index(op.f('ix_cards_konami_id'), 'cards', ['konami_id'], unique=False)
    op.drop_constraint(op.f('uq_cards_konami_id'), 'cards', type_='unique')
