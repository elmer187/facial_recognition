import sqlite3

conn = sqlite3.connect("facial.db")
c = conn.cursor()

c.execute('''
CREATE TABLE IF NOT EXISTS users (
    id TEXT PRIMARY KEY,
    username TEXT NOT NULL,
    image BLOB NOT NULL,
    face BLOB NOT NULL,
    created_at TEXT NOT NULL
)
''')

conn.commit()
conn.close()