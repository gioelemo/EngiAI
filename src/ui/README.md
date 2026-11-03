# Streamlit UI for EngiAI

This directory contains the web-based user interface for the EngiAI chatbot.

## Features

- 💬 **Chat Interface**: Clean, intuitive chat interface for interacting with the multi-agent system
- 🔧 **Tool Visualization**: See which tools the agents are using in real-time
- 📸 **Inline Images**: Images mentioned in messages are automatically displayed
- 🎨 **3D Model Viewer**: Interactive STL file visualization with auto-rotate and zoom controls
- 📥 **File Downloads**: Downloads appear beside each generated file in the chat
- 🗑️ **Conversation Management**: Delete a chat from the menu beside it in the sidebar, or clear the open one with Settings → Chat & UI → Clear
- 🎨 **Responsive Design**: Works on desktop and mobile browsers

## Quick Start

### Option 1: Using the Launch Script

```bash
make run-ui
```

### Option 2: Manual Launch

```bash
# Activate the conda environment
conda activate engiai

# Run Streamlit
streamlit run src/ui/streamlit_app.py
```

### Option 3: Using Python Module

```bash
# From the project root
python -m streamlit run src/ui/streamlit_app.py
```

The application will open automatically in your default browser at `http://localhost:8501`

## Usage

1. **Ask Questions**: Type your engineering questions in the chat input at the bottom
2. **View Responses**: See the agent's responses, including tool usage and results
3. **Download Outputs**: Downloads appear beside each generated file in the chat
4. **Clear Conversation**: Delete a chat from the menu beside it in the sidebar, or clear the open one with Settings → Chat & UI → Clear

## Pages

`streamlit_app.py` registers four navigation pages: **Home**, **Chat**,
**W&B Report** and **Settings**.

The Settings page (`settings.py`) opens with a Quick Settings card grid — Chat &
UI, 3D Viewer, Voice Interaction, Media Saving (with File Management nested
inside it) — followed by HPC Connection, SLURM Cluster Configuration, the API
Usage Monitor and Answer Ratings, then two collapsible sections: Paper Import
(Advanced) and About.
LLM model and temperature are **not** here: the model is picked per session in
the sidebar (`render_model_selector`, defaulting to `LLM_MODEL` among
`LLM_MODEL_OPTIONS`), and temperature comes from `LLM_TEMPERATURE`.

## Supporting modules

Beyond the chat pipeline, five modules back distinct features:

| Module | Backs | Needs |
|---|---|---|
| `voices.py` | Voice provider registry: the single file to update when adding a provider. Holds each provider's voices, TTS models, audio format and speech-to-text fallbacks, plus pure helpers (voice/model resolution, PCM→WAV, input truncation). Reads the environment at import, makes no API calls. | `VOICE_PROVIDER` (default `elevenlabs`), plus the provider's API key |
| `pdf_export.py` | "Export conversation to PDF". Renders messages with ReportLab, embeds uploaded and path-referenced images, and rasterises STL files to a 3D matplotlib preview. | `reportlab`, `matplotlib` (both project dependencies) |
| `canvas_sync.py` | Moves whiteboard scenes between the canvas MCP server and the UI: pushes what the user sent before a turn, pulls what the assistant drew after one. Every call is fail-soft — a canvas outage costs a drawing, never an answer. | `src.tools.mcp_client` |
| `canvas_bridge.py` | The Excalidraw whiteboard. Converts an export into a file object the normal chat image path accepts, so a drawing enters the conversation like an upload. Also normalises the component's return value, which became `{png, elements, exported_at}` in 0.2.0. | `streamlit-excalidraw` (pinned `@v0.2.0`) |
| `wandb_report.py` | The **W&B Report** page — embeds a Weights & Biases report in an iframe. | `WANDB_REPORT_URL` |

## Configuration

The UI automatically uses the configuration from `config.py`. Make sure your environment variables are set:

- `OPENAI_API_KEY` / `GOOGLE_API_KEY`: one LLM key for the cloud provider in use; none for `ollama:` models
- `SEARCH_PROVIDER`: Web-search backend (`duckduckgo` by default or `tavily`)
- `TAVILY_API_KEY`: Required only when `SEARCH_PROVIDER=tavily`

## Customization

You can customize the UI by editing `src/ui/streamlit_app.py`:

- **Styling**: Modify the Streamlit theme in `.streamlit/config.toml`
- **Layout**: Adjust the sidebar content and main chat area
- **Features**: Add file upload, visualization panels, etc.

## Troubleshooting

### Port Already in Use

If port 8501 is already in use, specify a different port:

```bash
streamlit run src/ui/streamlit_app.py --server.port 8502
```

### Module Import Errors

Make sure you're running from the project root directory and the conda environment is activated.

### Agent Errors

Check your API keys are properly set in your environment variables or `.env` file.
