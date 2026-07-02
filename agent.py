import os
import json
import sqlite3
from datetime import datetime
from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv()

claude = Anthropic()
DB_PATH = "memory.db"


# --- STEP 1: Set up the database ---
# SQLite is a lightweight database that stores everything in a single file.
# We create two tables: one for full conversation history, one for extracted facts.
def init_database():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    # Stores every message from every conversation
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            timestamp TEXT
        )
    """)

    # Stores key facts extracted from conversations
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            fact TEXT,
            category TEXT,
            timestamp TEXT
        )
    """)

    conn.commit()
    conn.close()


# --- STEP 2: Save messages to database ---
def save_message(session_id, role, content):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO conversations (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
        (session_id, role, content, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


# --- STEP 3: Load recent conversation history ---
def load_recent_history(session_id, limit=10):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        """SELECT role, content FROM conversations
           WHERE session_id = ?
           ORDER BY timestamp DESC LIMIT ?""",
        (session_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    # Reverse so oldest messages come first
    return [{"role": row[0], "content": row[1]} for row in reversed(rows)]


# --- STEP 4: Save extracted facts ---
def save_memory(fact, category="general"):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO memories (fact, category, timestamp) VALUES (?, ?, ?)",
        (fact, category, datetime.now().isoformat())
    )
    conn.commit()
    conn.close()


# --- STEP 5: Load all stored memories ---
def load_memories():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute("SELECT fact, category, timestamp FROM memories ORDER BY timestamp DESC")
    rows = cursor.fetchall()
    conn.close()
    return [{"fact": row[0], "category": row[1], "timestamp": row[2]} for row in rows]


# --- STEP 6: Extract facts from conversation ---
# After each exchange, we ask Claude to identify any important facts
# worth remembering for future sessions.
def extract_and_save_memories(conversation):
    if len(conversation) < 2:
        return

    conversation_text = "\n".join([
        f"{msg['role'].upper()}: {msg['content']}"
        for msg in conversation
    ])

    response = claude.messages.create(
        model="claude-opus-4-5",
        max_tokens=1024,
        system="""You extract important facts from conversations worth remembering for future sessions.

Return a JSON array of facts. Each fact should be:
- A single clear sentence
- Something specific and useful to remember
- Categorized as: preference, fact, goal, or context

Example format:
[
  {"fact": "User is a product manager with 10 years experience", "category": "fact"},
  {"fact": "User prefers concise responses without bullet points", "category": "preference"}
]

If there is nothing worth remembering, return an empty array: []
Return only valid JSON, nothing else.""",
        messages=[{
            "role": "user",
            "content": f"Extract memorable facts from this conversation:\n\n{conversation_text}"
        }]
    )

    try:
        facts = json.loads(response.content[0].text)
        for item in facts:
            save_memory(item["fact"], item.get("category", "general"))
            print(f"  💾 Saved memory: {item['fact']}")
    except json.JSONDecodeError:
        pass


# --- STEP 7: The memory-aware agent ---
def run_memory_agent(session_id):
    init_database()

    # Load existing memories and recent history
    memories = load_memories()
    history = load_recent_history(session_id)

    # Build memory context to inject into system prompt
    memory_context = ""
    if memories:
        memory_context = "\n\nWhat you remember about this user:\n"
        for m in memories[:20]:  # cap at 20 most recent memories
            memory_context += f"- [{m['category']}] {m['fact']}\n"

    system_prompt = f"""You are a helpful personal assistant with memory.
You remember past conversations and use that context to give better answers.
Be conversational, specific, and reference what you know about the user when relevant.{memory_context}"""

    print(f"\n🤖 Memory Agent — Day 5")
    if memories:
        print(f"📚 Loaded {len(memories)} memories from past sessions")
    if history:
        print(f"💬 Loaded {len(history)} messages from recent history")
    print("Type your message. Type 'quit' to exit.\n")

    # Current session conversation
    current_conversation = []

    # Start with history from previous sessions
    messages = history.copy()

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() in ["quit", "exit", "q"]:
            # Extract and save memories before exiting
            print("\n🧠 Saving memories from this session...")
            extract_and_save_memories(current_conversation)
            print("Goodbye!")
            break

        if not user_input:
            continue

        # Add to messages and save to database
        messages.append({"role": "user", "content": user_input})
        current_conversation.append({"role": "user", "content": user_input})
        save_message(session_id, "user", user_input)

        response = claude.messages.create(
            model="claude-opus-4-5",
            max_tokens=2048,
            system=system_prompt,
            messages=messages
        )

        assistant_message = response.content[0].text

        # Add response to messages and save
        messages.append({"role": "assistant", "content": assistant_message})
        current_conversation.append({"role": "assistant", "content": assistant_message})
        save_message(session_id, "assistant", assistant_message)

        print(f"\nAssistant: {assistant_message}\n")