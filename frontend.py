import streamlit as st
import requests
import uuid

# Define the backend API URL
API_URL = "http://localhost:8000"

st.set_page_config(page_title="Mail Agent", page_icon="📧", layout="centered")

st.title("📧 Mail AI Agent")
st.markdown("This agent can read your unread emails and answer your questions.")

# Initialize session state variables
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "messages" not in st.session_state:
    st.session_state.messages = []

# Sidebar for actions
with st.sidebar:
    st.header("Actions")
    if st.button("Check New Emails"):
        with st.spinner("Checking emails..."):
            try:
                response = requests.post(
                    f"{API_URL}/check-emails", 
                    params={"session_id": st.session_state.session_id}
                )
                if response.status_code == 200:
                    summary = response.json().get("summary", "No summary provided.")
                    st.success("Check complete!")
                    # Add the agent's response to the chat history
                    st.session_state.messages.append(
                        {"role": "assistant", "content": f"**Email Check Summary:**\n\n{summary}"}
                    )
                else:
                    st.error(f"Failed to check emails: {response.text}")
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")
                
    st.markdown("---")
    if st.button("Clear Chat"):
        # Tell backend to forget the session
        try:
            requests.delete(f"{API_URL}/sessions/{st.session_state.session_id}")
        except:
            pass
        # Reset local state
        st.session_state.messages = []
        st.session_state.session_id = str(uuid.uuid4())
        st.rerun()

# Display chat messages from history on app rerun
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

@st.fragment(run_every="60s")
def poll_notifications():
    try:
        res = requests.get(f"{API_URL}/notifications")
        if res.status_code == 200:
            notifs = res.json().get("notifications", [])
            if notifs:
                for notif in notifs:
                    st.session_state.messages.append({
                        "role": "assistant", 
                        "content": f"🔔 **AUTOMATSKA PROVERA:**\n\n{notif}"
                    })
                st.rerun()
    except Exception:
        pass

poll_notifications()

# React to user input
if prompt := st.chat_input("Ask me about your emails or anything else..."):
    # Display user message in chat message container
    with st.chat_message("user"):
        st.markdown(prompt)
    # Add user message to chat history
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Send to backend
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = requests.post(
                    f"{API_URL}/chat", 
                    json={
                        "message": prompt, 
                        "session_id": st.session_state.session_id
                    }
                )
                if response.status_code == 200:
                    reply = response.json().get("reply", "No reply received.")
                    st.markdown(reply)
                    st.session_state.messages.append({"role": "assistant", "content": reply})
                else:
                    st.error(f"Error: {response.text}")
            except Exception as e:
                st.error(f"Error connecting to backend: {e}")
