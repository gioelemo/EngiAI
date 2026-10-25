"""Home page for the EngiAI Streamlit app."""

import sys
from pathlib import Path

import streamlit as st

# Add project root to Python path
project_root = Path(__file__).parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from src.ui.chat_management import create_new_chat  # noqa: E402

# (icon, name, blurb) for every agent the supervisor can route to.
_AGENTS = [
    (
        ":material/precision_manufacturing:",
        "Engineering",
        "Structural optimization, topology design, STL generation, WandB models",
    ),
    (
        ":material/menu_book:",
        "RAG",
        "Document Q&A with MMORE multimodal RAG, HPC documentation",
    ),
    (":material/travel_explore:", "Search", "Web research and information gathering"),
    (":material/article:", "ArXiv", "Scientific paper search, download, and analysis"),
    (":material/print:", "Prusa", "3D printer management via Prusa Connect"),
    (":material/dns:", "HPC", "SLURM job submission and cluster monitoring"),
    (":material/terminal:", "CLI", "Execute commands and open GUI apps (PrusaSlicer)"),
    (":material/draw:", "Whiteboard", "Sketches diagrams on the chat whiteboard"),
]

# Tab label -> (prompt, agent it routes to). A click sends the prompt straight
# away, so every example must make sense in an empty chat and must not start
# anything irreversible: no job submissions, no references to "this file".
_EXAMPLES = {
    "Design": [
        ("Optimize a 2D beam with 35% volume fraction", "Engineering"),
        (
            "Optimize a 2D beam with 35% volume fraction and export it as an STL",
            "Engineering",
        ),
        ("Explain beam optimization techniques", "RAG"),
    ],
    "Research": [
        ("Search ArXiv for topology optimization papers", "ArXiv"),
        ("Research the latest materials for aerospace structures", "Search"),
    ],
    "HPC": [
        ("Test my connection to the Euler cluster", "HPC"),
        ("How do I submit a job on the Euler cluster?", "RAG"),
        ("What are the most common SLURM commands?", "RAG"),
    ],
    "3D printing": [
        ("Check my Prusa printer status", "Prusa"),
        ("Open PrusaSlicer", "CLI"),
    ],
    "Whiteboard": [
        (
            "Sketch a cantilever beam with a point load at its free end",
            "Whiteboard",
        ),
    ],
}


def _start_chat_with(prompt: str) -> None:
    """Open a new chat and send `prompt` as its first message.

    The same steps as the sidebar's "+ New Chat" button. The chat page sends
    `selected_suggestion` on its next run, exactly as it sends a clicked
    follow-up suggestion.
    """
    create_new_chat()
    st.session_state.selected_suggestion = prompt
    st.session_state._switch_to_chat_page = True


def _render_header() -> None:
    """Render the header section with logo and title."""
    st.space("medium")

    _, center_col, _ = st.columns([1, 2, 1])
    with center_col:
        logo_path = project_root / "assets" / "logo.png"
        if logo_path.exists():
            try:
                st.image(str(logo_path), width="stretch", alt="EngiAI logo")
            except Exception:
                st.title("EngiAI", icon=":material/forum:", text_alignment="center")
        else:
            st.title("EngiAI", icon=":material/forum:", text_alignment="center")

        st.caption(
            "Your AI-powered engineering design assistant",
            text_alignment="center",
        )


def _render_agent_grid() -> None:
    """Render the agent feature grid."""
    st.space("small")
    st.subheader("Intelligent LLM-based agent routing", icon=":material/alt_route:")
    st.markdown(
        "The supervisor uses **structured LLM output** to analyze your request and "
        f"route it to the most appropriate of its {len(_AGENTS)} specialized agents, "
        "or answers capability questions itself. No hardcoded keywords!"
    )

    # Two agents per column, so the grid stays at four columns.
    for col, pair in zip(
        st.columns(4), zip(_AGENTS[::2], _AGENTS[1::2], strict=True), strict=True
    ):
        with col:
            for icon, name, blurb in pair:
                st.markdown(f"#### {icon} {name}")
                st.markdown(blurb)


def _render_getting_started() -> None:
    """Render the getting started section with clickable example queries."""
    st.header("Getting started", icon=":material/rocket_launch:")
    st.markdown(
        "Pick an example to start a new chat with it, or open the **Chat** page and "
        "ask your own question. The supervisor routes each request to the right agent."
    )

    # Not bound to the URL (`bind="query-params"`): st.switch_page clears query
    # params and refuses to while one is bound, so with the tabs bound, every
    # switch to the chat page -- these buttons, "+ New Chat", the chat list --
    # raised StreamlitAPIException whenever a tab other than the first was open.
    tabs = st.tabs(list(_EXAMPLES))
    for tab_index, (tab, examples) in enumerate(
        zip(tabs, _EXAMPLES.values(), strict=True)
    ):
        with tab, st.container(horizontal=True):
            for example_index, (prompt, agent) in enumerate(examples):
                st.button(
                    prompt,
                    key=f"example_{tab_index}_{example_index}",
                    help=f"Routed to the {agent} agent",
                    icon=":material/arrow_outward:",
                    icon_position="right",
                    on_click=_start_chat_with,
                    args=(prompt,),
                )

    st.caption(
        'The supervisor tells **documentation questions** ("how do I...") apart '
        'from **action requests** ("do this") and routes them to different agents.'
    )


def _render_system_info() -> None:
    """Render the system information section."""
    st.header("System information", icon=":material/info:")

    info_col1, info_col2 = st.columns(2)

    with info_col1:
        st.markdown("**Intelligent multi-agent architecture**")
        st.markdown(
            f"""
        - **LLM-based routing** with structured Pydantic output
        - **Intent understanding**: Distinguishes questions from actions
        - **{len(_AGENTS)} specialized agents** for different domains
        - **No hardcoded keywords**: Pure LLM decision-making
        - Logging with reasoning for routing decisions
        """
        )

    with info_col2:
        st.markdown("**Key capabilities**")
        st.markdown(
            """
        - **MMORE RAG**: Multimodal document Q&A (text, images, tables)
        - **HPC Integration**: SLURM job management via SSH
        - **3D Printing**: Prusa Connect + PrusaSlicer integration
        - **Engineering**: EngiBench topology optimization
        - **Research**: ArXiv papers + web search
        - **Whiteboard**: Diagrams drawn into the chat's canvas
        - **GUI Apps**: Open PrusaSlicer, VS Code, etc.
        """
        )


def render() -> None:
    """Render the home page."""
    _render_header()
    _render_agent_grid()
    _render_getting_started()
    _render_system_info()


if __name__ == "__main__":
    render()
