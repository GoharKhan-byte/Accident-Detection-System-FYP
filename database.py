import sqlite3
import numpy as np
import json
from datetime import datetime

DB_PATH = 'fyp.db'

def get_connection():
    return sqlite3.connect(DB_PATH)

def init_db():
    conn = get_connection()
    c = conn.cursor()

    c.execute('''
        CREATE TABLE IF NOT EXISTS vehicles (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            plate       TEXT UNIQUE NOT NULL,
            owner       TEXT,
            authorized  INTEGER DEFAULT 0,
            added_at    TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS persons (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            name        TEXT NOT NULL,
            role        TEXT,
            embedding   TEXT,
            added_at    TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    c.execute('''
        CREATE TABLE IF NOT EXISTS logs (
            id           INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp    TEXT DEFAULT CURRENT_TIMESTAMP,
            camera       TEXT,
            class_name   TEXT,
            plate        TEXT,
            person_name  TEXT,
            authorized   INTEGER DEFAULT -1,
            snapshot     TEXT
        )
    ''')

    conn.commit()
    conn.close()
    print('Database initialized.')

# --- Vehicle functions ---

def add_vehicle(plate, owner, authorized=True):
    conn = get_connection()
    try:
        conn.execute(
            'INSERT OR REPLACE INTO vehicles (plate, owner, authorized) VALUES (?, ?, ?)',
            (plate.upper(), owner, int(authorized))
        )
        conn.commit()
        print(f'Vehicle added: {plate} — {owner}')
    except Exception as e:
        print(f'Error adding vehicle: {e}')
    finally:
        conn.close()

def check_vehicle(plate):
    conn = get_connection()
    row = conn.execute(
        'SELECT owner, authorized FROM vehicles WHERE plate = ?',
        (plate.upper(),)
    ).fetchone()
    conn.close()
    if row:
        return {'owner': row[0], 'authorized': bool(row[1])}
    return None

def get_all_vehicles():
    conn = get_connection()
    rows = conn.execute('SELECT plate, owner, authorized, added_at FROM vehicles').fetchall()
    conn.close()
    return rows

# --- Person functions ---

def add_person(name, role, embedding=None):
    conn = get_connection()
    embedding_str = json.dumps(embedding.tolist()) if embedding is not None else None
    try:
        conn.execute(
            'INSERT INTO persons (name, role, embedding) VALUES (?, ?, ?)',
            (name, role, embedding_str)
        )
        conn.commit()
        print(f'Person added: {name} — {role}')
    except Exception as e:
        print(f'Error adding person: {e}')
    finally:
        conn.close()

def get_all_persons():
    conn = get_connection()
    rows = conn.execute('SELECT id, name, role, embedding FROM persons').fetchall()
    conn.close()
    persons = []
    for row in rows:
        embedding = np.array(json.loads(row[3])) if row[3] else None
        persons.append({
            'id': row[0],
            'name': row[1],
            'role': row[2],
            'embedding': embedding
        })
    return persons

# --- Log functions ---

def log_detection(camera, class_name, plate=None, person_name=None,
                  authorized=-1, snapshot=None):
    conn = get_connection()
    conn.execute(
        '''INSERT INTO logs
           (timestamp, camera, class_name, plate, person_name, authorized, snapshot)
           VALUES (?, ?, ?, ?, ?, ?, ?)''',
        (datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
         camera, class_name, plate, person_name, authorized, snapshot)
    )
    conn.commit()
    conn.close()

def get_recent_logs(limit=50):
    conn = get_connection()
    rows = conn.execute(
        '''SELECT timestamp, camera, class_name, plate, person_name, authorized
           FROM logs ORDER BY id DESC LIMIT ?''',
        (limit,)
    ).fetchall()
    conn.close()
    return rows

def get_unauthorized_logs(limit=20):
    conn = get_connection()
    rows = conn.execute(
        '''SELECT timestamp, camera, class_name, plate, person_name
           FROM logs WHERE authorized = 0
           ORDER BY id DESC LIMIT ?''',
        (limit,)
    ).fetchall()
    conn.close()
    return rows

# --- Seed sample data ---

def seed_sample_data():
    add_vehicle('ABC123', 'Dr. Ahmed', authorized=True)
    add_vehicle('XYZ789', 'Prof. Khan', authorized=True)
    add_vehicle('LMN456', 'Unknown Person', authorized=False)
    add_person('Ali Hassan', 'Student')
    add_person('Dr. Sara', 'Faculty')
    print('Sample data seeded.')

if __name__ == '__main__':
    init_db()
    seed_sample_data()
    print('\nRecent logs:')
    for row in get_recent_logs():
        print(row)
