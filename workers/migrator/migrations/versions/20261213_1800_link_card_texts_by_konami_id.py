"""link card_texts to cards by konami_id

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-13 18:00:00
"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import mysql

revision = '0003'
down_revision = '0002'
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column('card_texts', sa.Column('konami_id', mysql.INTEGER(unsigned=True), nullable=True))
    op.execute('UPDATE card_texts JOIN cards ON cards.id = card_texts.card_id SET card_texts.konami_id = cards.konami_id')
    # texts of cards without a konami_id cannot be kept
    op.execute('DELETE FROM card_texts WHERE konami_id IS NULL')

    op.drop_constraint(op.f('fk_card_texts_card_id'), 'card_texts', type_='foreignkey')
    op.drop_constraint(op.f('pk_card_texts'), 'card_texts', type_='primary')
    op.alter_column('card_texts', 'konami_id', existing_type=mysql.INTEGER(unsigned=True), nullable=False)
    op.create_primary_key(op.f('pk_card_texts'), 'card_texts', ['konami_id', 'lang'])
    op.drop_column('card_texts', 'card_id')
    op.create_foreign_key(
        op.f('fk_card_texts_konami_id'), 'card_texts', 'cards', ['konami_id'], ['konami_id'], ondelete='CASCADE'
    )


def downgrade() -> None:
    op.add_column('card_texts', sa.Column('card_id', mysql.INTEGER(unsigned=True), nullable=True))
    op.execute('UPDATE card_texts JOIN cards ON cards.konami_id = card_texts.konami_id SET card_texts.card_id = cards.id')

    op.drop_constraint(op.f('fk_card_texts_konami_id'), 'card_texts', type_='foreignkey')
    op.drop_constraint(op.f('pk_card_texts'), 'card_texts', type_='primary')
    op.alter_column('card_texts', 'card_id', existing_type=mysql.INTEGER(unsigned=True), nullable=False)
    op.create_primary_key(op.f('pk_card_texts'), 'card_texts', ['card_id', 'lang'])
    op.drop_column('card_texts', 'konami_id')
    op.create_foreign_key(
        op.f('fk_card_texts_card_id'), 'card_texts', 'cards', ['card_id'], ['id'], ondelete='CASCADE'
    )
