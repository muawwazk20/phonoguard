"""Database connection (PostgreSQL + SQLAlchemy).

DATABASE_URL environment variable se aata hai, jaise:
    postgresql://postgres:password@localhost:5432/phonoguard
"""

import os
from urllib.parse import quote_plus, unquote_plus

from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


def _encode_password_in_url(url: str) -> str:
    """Password mein @ / # jaise character ho to URL kharab ho jata hai.

    Example: password mein @ ho (jaise 'pass@123') to URL parser ko
    lagta hai host hi kuch aur hai. Isliye password wale hisse ko %40
    jaisi encoding mein badal dete hain — pehle se encoded ho to dobara
    encode nahi karte (unquote karke phir quote karte hain).
    """
    if "://" not in url or "@" not in url:
        return url
    scheme, rest = url.split("://", 1)
    userinfo, hostpart = rest.rsplit("@", 1)
    if ":" not in userinfo:
        return url
    user, password = userinfo.split(":", 1)
    return f"{scheme}://{user}:{quote_plus(unquote_plus(password))}@{hostpart}"


DATABASE_URL = _encode_password_in_url(
    os.getenv(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/phonoguard",
    )
)

engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


def get_db():
    """Har request ko ek naya DB session deta hai, kaam ke baad band karta hai."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
