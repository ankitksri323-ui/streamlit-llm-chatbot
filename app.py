import os
import streamlit as st
from typing import List, Dict
from dotenv import load_dotenv
from groq import Groq, GroqError

# Configure Streamlit page (must be called as early as possible)
st.set_page_config(
    page_title="My Chatbot",
    page_icon="💬",
    layout="centered",
)

def load_api_key() -> str:
    # Load from .env into environment (safe to call multiple times).
    load_dotenv()
    return os.getenv("GROQ_API_KEY", "")

@st.cache_resource(show_spinner=False)
def get_client(api_key: str) -> Groq:
    """
    Create and cache a Groq client.

    Using `@st.cache_resource` ensures the client is created only once per session.
    """
    # If the key is not set, we'll handle it in the main app flow instead of here
    # to provide a user-friendly error message in the UI.
    return Groq(api_key=api_key) if api_key else Groq()

def generate_response(
    client: Groq,
    messages: List[Dict[str, str]],
    model: str = "llama-3.3-70b-versatile",
) -> str:
    """
    Send the conversation history to the Groq API and return the assistant's reply.

    Parameters
    ----------
    client : Groq
        The Groq client instance.
    messages : List[Dict[str, str]]
        The full conversation history in OpenAI Chat format.
    model : str
        The model to use for generation.
    """
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.7,
        )
        return completion.choices[0].message.content or ""
    except GroqError as e:
        # Return a friendly error message to the UI
        return f"Sorry, I ran into an error while contacting Groq: {e}"
    except Exception as e:
        return f"An unexpected error occurred: {e}"

def init_session_state() -> None:
    """Initialize chat history in Streamlit session state if it doesn't exist."""
    if "messages" not in st.session_state:
        # Start with a friendly assistant greeting
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! I'm your AI assistant. How can I help you today?",
            }
        ]

def render_chat_history() -> None:
    """Render the full chat history using Streamlit's chat UI."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

def main() -> None:
    """Main entry point for the Streamlit app."""
    init_session_state()

    st.title("💬 My Chatbot")
    st.caption("Powered by `groq` and Streamlit")

    api_key = load_api_key()

    if not api_key and "GROQ_API_KEY" not in os.environ:
        st.warning(
            "No Groq API key found. Please create a `.env` file with "
            "`GROQ_API_KEY=your_key_here` or set it as an environment variable."
        )

    # Sidebar settings
    with st.sidebar:
        st.subheader("Settings")
        selected_model = st.selectbox(
            "Model",
            options=["llama-3.3-70b-versatile", "llama3-8b-8192", "mixtral-8x7b-32768"],
            index=0,
            help="Choose which Groq model to use for responses.",
        )
        st.markdown("---")
        if st.button("Clear chat history"):
            st.session_state.messages = []
            init_session_state()
            st.success("Chat history cleared.")

    # Main chat interface
    render_chat_history()

    # Chat input fixed to the bottom
    user_input = st.chat_input("Ask me anything...")

    if user_input:
        # Append user message to history
        st.session_state.messages.append({"role": "user", "content": user_input})

        # Display the latest user message immediately
        with st.chat_message("user"):
            st.markdown(user_input)

        # Prepare messages for Groq (full history)
        history_for_groq = [
            {"role": msg["role"], "content": msg["content"]}
            for msg in st.session_state.messages
        ]

        # Create client once we know we have some kind of key (or default)
        client = get_client(api_key)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                assistant_reply = generate_response(
                    client=client,
                    messages=history_for_groq,
                    model=selected_model,
                )
                st.markdown(assistant_reply)

        # Append assistant reply to history
        st.session_state.messages.append(
            {"role": "assistant", "content": assistant_reply}
        )

if __name__ == "__main__":
    main()
