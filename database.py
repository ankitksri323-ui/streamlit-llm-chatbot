import sqlite3
import uuid
import os
from typing import List, Dict, Optional
from datetime import datetime
from pathlib import Path

# Use data directory for Docker volume persistence
DATA_DIR = os.getenv("DATA_DIR", "data")
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, "chatbot.db")


def get_db_connection() -> sqlite3.Connection:
    """
    Get a connection to the SQLite database.
    
    Returns
    -------
    sqlite3.Connection
        Database connection object.
    """
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row  # Enable column access by name
    return conn


def init_db() -> None:
    """
    Initialize the database by creating necessary tables if they don't exist.
    Creates tables for sessions and messages.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create sessions table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS sessions (
            session_id TEXT PRIMARY KEY,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    
    # Create messages table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (session_id) REFERENCES sessions(session_id) ON DELETE CASCADE
        )
    """)
    
    # Create index on session_id for faster queries
    cursor.execute("""
        CREATE INDEX IF NOT EXISTS idx_messages_session_id 
        ON messages(session_id)
    """)
    
    conn.commit()
    conn.close()


def create_session(session_id: Optional[str] = None) -> str:
    """
    Create a new session in the database.
    
    Parameters
    ----------
    session_id : Optional[str]
        Optional session ID. If not provided, a new UUID will be generated.
    
    Returns
    -------
    str
        The session ID (newly created or provided one).
    """
    if session_id is None:
        session_id = str(uuid.uuid4())
    
    conn = get_db_connection()
    cursor = conn.cursor()
    
    try:
        cursor.execute("""
            INSERT INTO sessions (session_id, created_at, updated_at)
            VALUES (?, ?, ?)
        """, (session_id, datetime.now(), datetime.now()))
        conn.commit()
    except sqlite3.IntegrityError:
        # Session already exists, just return it
        pass
    finally:
        conn.close()
    
    return session_id


def save_message(session_id: str, role: str, content: str) -> None:
    """
    Save a message to the database.
    
    Parameters
    ----------
    session_id : str
        The session ID this message belongs to.
    role : str
        The role of the message sender ('user', 'assistant', or 'system').
    content : str
        The content of the message.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Ensure session exists
    cursor.execute("SELECT session_id FROM sessions WHERE session_id = ?", (session_id,))
    if not cursor.fetchone():
        create_session(session_id)
    
    # Insert message
    cursor.execute("""
        INSERT INTO messages (session_id, role, content, created_at)
        VALUES (?, ?, ?, ?)
    """, (session_id, role, content, datetime.now()))
    
    # Update session's updated_at timestamp
    cursor.execute("""
        UPDATE sessions 
        SET updated_at = ? 
        WHERE session_id = ?
    """, (datetime.now(), session_id))
    
    conn.commit()
    conn.close()


def load_messages(session_id: str) -> List[Dict[str, str]]:
    """
    Load all messages for a given session from the database.
    
    Parameters
    ----------
    session_id : str
        The session ID to load messages for.
    
    Returns
    -------
    List[Dict[str, str]]
        List of message dictionaries with 'role' and 'content' keys.
        Returns empty list if session doesn't exist or has no messages.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT role, content 
        FROM messages 
        WHERE session_id = ? 
        ORDER BY created_at ASC
    """, (session_id,))
    
    rows = cursor.fetchall()
    conn.close()
    
    messages = [{"role": row["role"], "content": row["content"]} for row in rows]
    return messages


def list_sessions() -> List[Dict[str, str]]:
    """
    List all sessions from the database.
    
    Returns
    -------
    List[Dict[str, str]]
        List of session dictionaries with 'session_id', 'created_at', and 'updated_at' keys.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("""
        SELECT session_id, created_at, updated_at 
        FROM sessions 
        ORDER BY updated_at DESC
    """)
    
    rows = cursor.fetchall()
    conn.close()
    
    sessions = [
        {
            "session_id": row["session_id"],
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
        }
        for row in rows
    ]
    return sessions


def delete_session(session_id: str) -> None:
    """
    Delete a session and all its messages from the database.
    
    Parameters
    ----------
    session_id : str
        The session ID to delete.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
    
    conn.commit()
    conn.close()
