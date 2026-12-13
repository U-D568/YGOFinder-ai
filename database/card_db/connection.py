import os

from sqlalchemy import URL


def database_url() -> URL:
    """MySQL address from DB_HOST, DB_PORT, DB_NAME, DB_USER and DB_PASSWORD."""
    return URL.create(
        "mysql+pymysql",
        username=os.environ["DB_USER"],
        password=os.environ["DB_PASSWORD"],
        host=os.environ["DB_HOST"],
        port=int(os.environ.get("DB_PORT", "3306")),
        database=os.environ["DB_NAME"],
        query={"charset": "utf8mb4"},
    )
