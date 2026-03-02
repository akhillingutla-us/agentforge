"""
AgentForge API — FastAPI application entry point.

Run with: uvicorn agentforge.api.main:app --reload
"""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from agentforge.api.routes import router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

app = FastAPI(
    title="AgentForge",
    description="AI Agent Evaluation & Orchestration Framework API",
    version="0.1.0",
    docs_url="/docs",
)

# CORS for dashboard
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router)


@app.get("/")
async def root():
    return {
        "name": "AgentForge",
        "version": "0.1.0",
        "docs": "/docs",
        "health": "/api/health",
    }
