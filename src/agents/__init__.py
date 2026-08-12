"""
Agents module for EngiAI.

Contains different specialized agents.
"""

from src.agents.arxiv_agent import ArXivAgent
from src.agents.cli_agent import CLIAgent
from src.agents.engineering_agent import EngineeringAgent
from src.agents.excalidraw_agent import ExcalidrawAgent
from src.agents.hpc_agent import HPCAgent
from src.agents.prusa_agent import PrusaAgent
from src.agents.rag_agent import RAGAgent
from src.agents.search_agent import SearchAgent

__all__ = [
    "ArXivAgent",
    "CLIAgent",
    "EngineeringAgent",
    "ExcalidrawAgent",
    "HPCAgent",
    "PrusaAgent",
    "RAGAgent",
    "SearchAgent",
]
