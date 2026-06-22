# =============================================
# database_manager.py
# =============================================
# Handles all database operations for R.O.D.S
# =============================================

import sqlite3
from datetime import datetime

# -----------------------------
# Initialize / connect database
# -----------------------------
def init_db():
    conn = sqlite3.connect('rods.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            event_type TEXT NOT NULL,
            details TEXT
        )
    ''')
    conn.commit()
    conn.close()

# -----------------------------
# Insert new event log
# -----------------------------
def insert_log(event_type, details=""):
    conn = sqlite3.connect('rods.db')
    cursor = conn.cursor()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute('INSERT INTO logs (timestamp, event_type, details) VALUES (?, ?, ?)',
                   (timestamp, event_type, details))
    conn.commit()
    conn.close()

# -----------------------------
# Fetch all logs
# -----------------------------
def fetch_logs(limit=100):
    conn = sqlite3.connect('rods.db')
    cursor = conn.cursor()
    cursor.execute('SELECT * FROM logs ORDER BY id DESC LIMIT ?', (limit,))
    rows = cursor.fetchall()
    conn.close()
    return rows


# Initialize database when module is imported
init_db()
