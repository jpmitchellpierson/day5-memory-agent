import sys
from agent import run_memory_agent

if __name__ == "__main__":
    # Use a session ID to separate conversations
    # You can pass a custom session name or use default
    session_id = sys.argv[1] if len(sys.argv) > 1 else "default"
    print(f"Session: {session_id}")
    run_memory_agent(session_id)