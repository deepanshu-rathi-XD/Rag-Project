import os
import json
import tempfile
import pdfplumber
from fastapi import APIRouter, File, UploadFile, Depends
from fastapi.responses import StreamingResponse, JSONResponse
from src.models.api_models import ChatRequest, ConfigRequest
from src.config.session_config import update_session_config, get_session_config, get_session_history, update_session_history, SessionConfig
from src.service.langgraph_agent import get_agent_graph, AgentState
from src.service.vector_store import VectorStore
from src.models.exceptions import InvalidApiKeyError, RateLimitedError
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.documents import Document
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

router = APIRouter()
agent_graph = get_agent_graph()

async def stream_generator(session_id: str, message: str):
    config = get_session_config(session_id)
    history = get_session_history(session_id)
    
    # Check simple API key validation
    if not os.environ.get("OPENAI_API_KEY"):
        raise InvalidApiKeyError("OpenAI API Key is missing")

    # Define Persona via System Prompt
    persona_prompt = SystemMessage(content="You are a helpful, intelligent RAG assistant. You have access to user documents and external tools. Always be concise and state clearly if an answer is not found.")
    
    # Build complete conversation history
    if not history:
        history = [persona_prompt]
        
    history.append(HumanMessage(content=message))

    state = {
        "messages": history,
        "session_id": session_id,
        "context": "",
        "next_step": ""
    }
    
    logger.info(f"Starting chat stream generator for session: {session_id}. Query: '{message}'")
    try:
        accumulated_content = ""
        async for msg, metadata in agent_graph.astream(state, config={"configurable": {"thread_id": session_id}}, stream_mode="messages"):
            if hasattr(msg, "content") and msg.content:
                node_name = metadata.get("langgraph_node")
                if node_name in ["response_generator", "polite_close", "fallback_handler", "web_search_offer"]:
                    accumulated_content += msg.content
                    yield f"data: {json.dumps({'content': msg.content})}\n\n"
        
        # Save updated history (including assistant's final accumulated response)
        if accumulated_content:
            from langchain_core.messages import AIMessage
            history.append(AIMessage(content=accumulated_content))
            update_session_history(session_id, history)
            
            logger.info(f"Chat stream completed successfully for session: {session_id}.")
            
    except Exception as e:
        logger.error(f"Error in stream_generator for session {session_id}: {e}", exc_info=True)
        yield f"data: {json.dumps({'error': str(e)})}\n\n"

@router.post("/chat")
async def chat_endpoint(request: ChatRequest):
    return StreamingResponse(
        stream_generator(request.session_id, request.message),
        media_type="text/event-stream"
    )


@router.post("/upload")
async def upload_endpoint(session_id: str, file: UploadFile = File(...)):
    logger.info(f"Initiating document upload. Session ID: {session_id}, File: {file.filename}")
    config = get_session_config(session_id)
    text = ""
    
    if file.filename.endswith(".pdf"):
        # Save temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        # Parse PDF text and tables
        with pdfplumber.open(tmp_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
                # Extract tables
                tables = page.extract_tables()
                for table in tables:
                    text += "\n[Extracted Table]\n"
                    for row in table:
                        clean_row = [str(cell).replace('\n', ' ') if cell else "" for cell in row]
                        text += " | ".join(clean_row) + "\n"
                    text += "\n"
                    
        os.remove(tmp_path)
    else:
        content = await file.read()
        text = content.decode("utf-8")
    
    # Recursive Chunking instead of raw slicing
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap
    )
    chunks = text_splitter.split_text(text)
    
    docs = [Document(page_content=chunk, metadata={"source": file.filename}) for chunk in chunks]
    
    vector_store = VectorStore(config)
    vector_store.add_documents(docs)
    
    logger.info(f"Successfully processed and indexed {len(docs)} chunks for file: {file.filename}.")
    return {"message": f"Successfully uploaded and indexed {len(docs)} chunks"}

@router.post("/config")
async def config_endpoint(request: ConfigRequest):
    update_session_config(request.session_id, request.config)
    return {"message": "Config updated successfully"}

@router.get("/config/{session_id}")
async def get_config_endpoint(session_id: str):
    return get_session_config(session_id)
