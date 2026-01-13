import os
import tempfile
import streamlit as st
from typing import List, Dict, Generator, Optional
from dotenv import load_dotenv
from groq import Groq, GroqError
from rag_engine import RAGEngine
from database import init_db, save_message, load_messages, list_sessions, create_session, delete_session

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
    context: Optional[str] = None,
) -> Generator[str, None, None]:
    """
    Send the conversation history to the Groq API and yield streaming chunks.

    Parameters
    ----------
    client : Groq
        The Groq client instance.
    messages : List[Dict[str, str]]
        The full conversation history in OpenAI Chat format.
    model : str
        The model to use for generation.
    context : Optional[str]
        Optional context from RAG retrieval to include in the system message.

    Yields
    ------
    str
        Chunks of the assistant's reply as they arrive.
    """
    try:
        # If context is provided, prepend it to the messages with a system message
        messages_to_send = messages.copy()
        if context:
            # Insert system message with context at the beginning
            system_message = {
                "role": "system",
                "content": f"""You are a helpful assistant. Use the following context from the uploaded document to answer the user's question. 
If the context doesn't contain relevant information, answer based on your general knowledge.

Context:
{context}

Please provide a helpful and accurate response based on the context above."""
            }
            # Check if there's already a system message, if so replace it, otherwise insert
            if messages_to_send and messages_to_send[0].get("role") == "system":
                messages_to_send[0] = system_message
            else:
                messages_to_send.insert(0, system_message)
        
        stream = client.chat.completions.create(
            model=model,
            messages=messages_to_send,
            temperature=0.7,
            stream=True,
        )
        for chunk in stream:
            if chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
    except GroqError as e:
        # Yield a friendly error message to the UI
        yield f"Sorry, I ran into an error while contacting Groq: {e}"
    except Exception as e:
        yield f"An unexpected error occurred: {e}"

def init_session_state() -> None:
    """Initialize session state variables if they don't exist."""
    if "current_session_id" not in st.session_state:
        # Create a new session and load its messages
        st.session_state.current_session_id = create_session()
    
    if "messages" not in st.session_state:
        # Load messages from database for current session
        messages = load_messages(st.session_state.current_session_id)
        if not messages:
            # If no messages exist, add a welcome message
            welcome_message = {
                "role": "assistant",
                "content": "Hi! I'm your AI assistant. How can I help you today?",
            }
            st.session_state.messages = [welcome_message]
            # Save welcome message to database
            save_message(
                st.session_state.current_session_id,
                welcome_message["role"],
                welcome_message["content"]
            )
        else:
            st.session_state.messages = messages
    
    if "rag_engine" not in st.session_state:
        st.session_state.rag_engine = RAGEngine()

def render_chat_history() -> None:
    """Render the full chat history using Streamlit's chat UI."""
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

def main() -> None:
    """Main entry point for the Streamlit app."""
    # Initialize database on startup
    init_db()
    
    # Initialize session state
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
        
        # Session Selector
        st.subheader("💬 Chat Sessions")
        sessions = list_sessions()
        session_options = {f"Session {i+1} ({s['session_id'][:8]}...)": s['session_id'] 
                          for i, s in enumerate(sessions)}
        
        if session_options:
            # Find the index of the current session
            session_ids = list(session_options.values())
            try:
                current_index = session_ids.index(st.session_state.current_session_id)
            except ValueError:
                # Current session not in list, default to first
                current_index = 0
            
            selected_session_label = st.selectbox(
                "Select Session",
                options=list(session_options.keys()),
                index=current_index,
                help="Switch between different chat history threads.",
            )
            selected_session_id = session_options[selected_session_label]
            
            # If session changed, load its messages
            if selected_session_id != st.session_state.current_session_id:
                st.session_state.current_session_id = selected_session_id
                st.session_state.messages = load_messages(selected_session_id)
                st.rerun()
        else:
            st.info("No sessions yet. Start chatting to create one!")
        
        # New Session button
        if st.button("➕ New Session"):
            new_session_id = create_session()
            st.session_state.current_session_id = new_session_id
            welcome_message = {
                "role": "assistant",
                "content": "Hi! I'm your AI assistant. How can I help you today?",
            }
            st.session_state.messages = [welcome_message]
            save_message(new_session_id, welcome_message["role"], welcome_message["content"])
            st.rerun()
        
        st.markdown("---")
        
        selected_model = st.selectbox(
            "Model",
            options=["llama-3.3-70b-versatile", "llama3-8b-8192", "mixtral-8x7b-32768"],
            index=0,
            help="Choose which Groq model to use for responses.",
        )
        st.markdown("---")
        
        # RAG File Upload Section
        st.subheader("📄 Document Upload (RAG)")
        uploaded_file = st.file_uploader(
            "Upload a PDF document",
            type=["pdf"],
            help="Upload a PDF to enable RAG. The document will be processed and used to answer questions.",
        )
        
        if uploaded_file is not None:
            try:
                # Save uploaded file to temporary location
                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
                    tmp_file.write(uploaded_file.getvalue())
                    tmp_file_path = tmp_file.name
                
                # Process the PDF
                with st.spinner("Processing PDF and creating embeddings..."):
                    st.session_state.rag_engine.process_pdf(tmp_file_path)
                    st.success(f" PDF processed successfully! ({uploaded_file.name})")
                
                # Clean up temporary file
                os.unlink(tmp_file_path)
            except Exception as e:
                st.error(f"Error processing PDF: {e}")
        
        # Show RAG status
        if st.session_state.rag_engine.is_ready():
            st.info("📚 RAG is active - Document loaded and ready")
        else:
            st.info("📚 No document loaded - Upload a PDF to enable RAG")
        
        st.markdown("---")
        if st.button("Clear chat history"):
            # Delete current session and create a new one
            delete_session(st.session_state.current_session_id)
            new_session_id = create_session()
            st.session_state.current_session_id = new_session_id
            welcome_message = {
                "role": "assistant",
                "content": "Hi! I'm your AI assistant. How can I help you today?",
            }
            st.session_state.messages = [welcome_message]
            save_message(new_session_id, welcome_message["role"], welcome_message["content"])
            st.success("Chat history cleared.")
            st.rerun()

    # Main chat interface
    render_chat_history()

    # Chat input fixed to the bottom
    user_input = st.chat_input("Ask me anything...")

    if user_input:
        # Save user message to database
        save_message(st.session_state.current_session_id, "user", user_input)
        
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

        # Retrieve context from RAG if available
        context = None
        if st.session_state.rag_engine.is_ready():
            context = st.session_state.rag_engine.retrieve_context(user_input, k=4)

        with st.chat_message("assistant"):
            # Use st.write_stream to display streaming response in real-time
            # Collect the full response to append to history
            response_generator = generate_response(
                client=client,
                messages=history_for_groq,
                model=selected_model,
                context=context,
            )
            assistant_reply = st.write_stream(response_generator)

        # Save assistant reply to database
        save_message(st.session_state.current_session_id, "assistant", assistant_reply)
        
        # Append assistant reply to history
        st.session_state.messages.append(
            {"role": "assistant", "content": assistant_reply}
        )

if __name__ == "__main__":
    main()
