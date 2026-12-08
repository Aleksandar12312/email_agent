from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from contextlib import asynccontextmanager
from typing import Optional
import os
import uuid
import asyncio
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_community import GmailToolkit
from langchain_google_community.gmail.utils import (
    build_resource_service,
    get_gmail_credentials,
)
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, AIMessage

from promts import AGENT_PROMPT

# ---------------------------------------------------------------------------
# Load environment variables
# ---------------------------------------------------------------------------
load_dotenv()

if "GOOGLE_API_KEY" not in os.environ:
    raise RuntimeError(
        "GOOGLE_API_KEY not found. Make sure it is set in your .env file."
    )

# Global agent (initialised once at startup)

agent = None
# In-memory session store: session_id -> list of LangChain messages
sessions: dict[str, list] = {}
# Global queue for notifications to the frontend
system_notifications: list[str] = []


def build_agent():
    """Build and return the Gmail LangChain agent."""
    credentials = get_gmail_credentials(
        token_file="token.json",
        scopes=["https://mail.google.com/"],
        client_sercret_file="credentials.json",
    )
    api_resource = build_resource_service(credentials=credentials)
    toolkit = GmailToolkit(api_resource=api_resource)
    tools = toolkit.get_tools()

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.5,
    )

    return create_agent(llm, tools=tools, system_prompt=AGENT_PROMPT)


async def email_checker_task():
    """Background task that runs every minute to check emails."""
    # Give the agent a few seconds to initialize first
    await asyncio.sleep(5)
    while True:
        try:
            print("[Timer] Checking emails in background...")
            if agent is not None:
                prompt = (
                    "Check for any new unread emails. "
                    "If there are new ones, summarize them briefly and prefix your response with 'NEW_EMAILS:'. "
                    "If there are none, output exactly 'NO_NEW_EMAILS'."
                )
                # We use a dummy background session
                result = agent.invoke({"messages": [HumanMessage(content=prompt)]})
                all_messages = result.get("messages", [])
                if all_messages:
                    reply_text = _extract_text(all_messages[-1].content)
                    if "NO_NEW_EMAILS" not in reply_text:
                        print(f"[Timer] New emails found: {reply_text}")
                        system_notifications.append(reply_text)
                    else:
                        print("[Timer] No new emails.")
        except Exception as e:
            print(f"[Timer] Error checking emails: {e}")
        
        # Sleep for 60 seconds
        await asyncio.sleep(60)

# Lifespan: initialise the agent before accepting requests

@asynccontextmanager
async def lifespan(app: FastAPI):
    global agent #global kada zelim da menjam varijablu van ove funkcije ne da pravim novu
    print("Initialising Gmail agent...")
    agent = build_agent()
    print("Agent ready.")
    
    # Start the background task
    bg_task = asyncio.create_task(email_checker_task())
    
    yield
    print("Shutting down.")
    bg_task.cancel()


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Mail Agent API",
    description="REST API wrapper around the Gmail LangChain AI agent.",
    version="1.0.0",
    lifespan=lifespan,
)

# Allow all origins so any frontend (React, Vue, raw HTML, etc.) can connect.
# Tighten this in production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    message: str
    session_id: Optional[str] = None  # pass None to start a new session


class ChatResponse(BaseModel):
    reply: str
    session_id: str


class EmailCheckResponse(BaseModel):
    summary: str


class SessionInfo(BaseModel):
    session_id: str
    message_count: int


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _extract_text(content) -> str:
    """Handle both plain-string and list-of-dict content formats from Gemini."""
    if isinstance(content, list):
        # Gemini sometimes returns [{"type": "text", "text": "..."}]
        for part in content:
            if isinstance(part, dict) and "text" in part:
                return part["text"]
        return str(content)
    return str(content)


def _invoke_agent(session_id: str, user_message: str) -> str:
    """
    Invoke the agent with full conversation history for the given session.
    Returns the assistant's reply as a plain string.
    """
    if agent is None:
        raise RuntimeError("Agent not initialised.")

    history = sessions.setdefault(session_id, [])

    # Append the new human message
    history.append(HumanMessage(content=user_message))

    result = agent.invoke({"messages": history})

    # The agent returns the full updated message list
    all_messages = result.get("messages", [])
    if not all_messages:
        raise RuntimeError("Agent returned no messages.")

    last_message = all_messages[-1]
    reply_text = _extract_text(last_message.content)

    # Store the AI reply in history so future turns have full context
    history.append(AIMessage(content=reply_text))

    return reply_text


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
def health():
    """Simple health-check endpoint."""
    return {"status": "ok", "agent_ready": agent is not None}


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest):
    """
    Send a message to the agent and receive a reply.

    - If `session_id` is omitted or null, a new session is created.
    - Pass the returned `session_id` in subsequent requests to keep context.
    """
    session_id = request.session_id or str(uuid.uuid4())

    try:
        reply = _invoke_agent(session_id, request.message)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return ChatResponse(reply=reply, session_id=session_id)


@app.post("/check-emails", response_model=EmailCheckResponse, tags=["Email"])
def check_emails(session_id: Optional[str] = None):
    """
    Ask the agent to check for new unread emails and return a summary.
    Optionally pass a `session_id` query parameter to keep the check in context.
    """
    sid = session_id or str(uuid.uuid4())
    prompt = (
        "Check for any new unread emails. "
        "If there are new ones, summarize each one. "
        "If there are none, just say 'No new emails.'"
    )

    try:
        summary = _invoke_agent(sid, prompt)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    return EmailCheckResponse(summary=summary)


@app.get("/sessions", response_model=list[SessionInfo], tags=["Sessions"])
def list_sessions():
    """List all active sessions and how many messages they contain."""
    return [
        SessionInfo(session_id=sid, message_count=len(msgs))
        for sid, msgs in sessions.items()
    ]


@app.delete("/sessions/{session_id}", tags=["Sessions"])
def clear_session(session_id: str):
    """Clear (reset) the conversation history for a given session."""
    if session_id not in sessions:
        raise HTTPException(status_code=404, detail="Session not found.")
    sessions.pop(session_id)
    return {"detail": f"Session '{session_id}' cleared."}


@app.get("/notifications", tags=["Notifications"])
def get_notifications():
    """Returns any pending notifications and clears the queue."""
    global system_notifications
    pending = list(system_notifications)
    system_notifications.clear()
    return {"notifications": pending}
