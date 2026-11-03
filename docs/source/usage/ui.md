# Web User Interface

EngiAI provides a Streamlit-based web interface for interactive use.

## Starting the UI

Launch the web interface:

```bash
# Using the run script
make run-ui

# Or directly with streamlit
streamlit run src/ui/streamlit_app.py
```

The interface will open in your browser at `http://localhost:8501`.

## Features

### 1. Chat Interface

Interactive chat with the AI assistant:

- Ask questions about engineering and design
- Request optimizations and simulations
- Get help with research papers
- Submit HPC jobs

While an answer is being written, an **activity panel** shows each step live: the
agent the request was routed to and why, and each tool call with how long it took.
When the answer is done the panel collapses to a one-line summary above it, and it
can be reopened from the chat history.

Under each answer:

- **Suggested next steps**: buttons that send a follow-up prompt with one click
- **👍 / 👎**: rate the answer. Ratings are saved with the model that wrote it; the
  totals are on the Settings page. Clicking the chosen thumb again clears it.

**Model picker**: the sidebar's *Model* section names the model in use and, when
`LLM_MODEL_OPTIONS` lists more than one, lets you switch for this browser session.
`LLM_MODEL_LABELS` gives the entries friendly names. The picker is locked while an
action is waiting for your confirmation.

### 2. File Upload

Upload files for processing:

- **Papers**: PDF files
- **Images**: PNG, JPG, GIF, WebP (attached with the paperclip in the chat input)

### 3. Visualization

View results in real-time:

- Design visualizations (2D/3D)
- **Convergence charts**: every optimization in an answer gets a chart of its objective
  over the iterations (one per objective for multi-objective problems), kept with the
  answer when the chat is reopened
- **STL model previews**: an interactive 3D viewer. The **View** button beside each
  model sets color, material, opacity and auto-rotate; the setting applies to every
  model and is the same one as on the Settings page
- **SLURM job monitor**: submitted jobs appear in a panel under the chat with a status
  badge (Pending, Running, Completing, …), refreshed automatically. *Finished* means
  the job has left the queue; check its output to see whether it succeeded.

### 4. Chat Management

Organize your conversations:

- **+ New Chat** in the sidebar starts a conversation; chats are saved automatically
- Chats are grouped by date (Today, Yesterday, Previous 7 days, …), with pinned chats
  on top, and **Search chats** filters them by title
- Each chat's menu (the button beside its title) can **Pin/Unpin**, **Rename**,
  **Export** (JSON, Markdown or PDF) or **Delete** it. The open chat cannot be
  deleted while it is the only one.

### 5. Interactive Whiteboard (Excalidraw)

Draw and sketch designs directly in the chat:

- **Real-time Drawing**: Native Excalidraw canvas for visual design discussions
- **Canvas Export**: Export drawings as PNG images to chat
- **Custom Descriptions**: Add optional text descriptions when sending canvas images
- **Empty-canvas warning**: Sending an empty canvas shows a warning instead of a message
- **Keyboard Shortcuts**:
  - `Ctrl/Cmd + Enter`: Send canvas to chat
  - `Ctrl/Cmd + K`: Create new chat

The canvas automatically clears after sending, and visual indicators show the current state.

> **Note:** The Excalidraw component is a standalone Streamlit package
> ([gioelemo/streamlit-excalidraw](https://github.com/gioelemo/streamlit-excalidraw))
> installed as a pip dependency from git. It is pulled in automatically by
> `pip install -e ".[dev,test]"`; no submodule initialization is required.
>
> The dependency is pinned to a **tag** (`@v0.2.0`). The package ships a compiled
> frontend bundle and pip caches by version, so an environment created before a
> bump keeps the old build with no warning. After the pin changes, run
> `pip install --force-reinstall --no-deps "streamlit-excalidraw @ git+https://github.com/gioelemo/streamlit-excalidraw.git@v0.2.0"`
> (or recreate the venv) and check
> with `python -c "import streamlit_excalidraw as m; print(m.__version__)"`.

### 6. Voice Interaction

Speak to the assistant and hear responses:

- **Speech-to-Text (STT)**: Use your microphone to send voice messages
- **Text-to-Speech (TTS)**: Hear AI responses in natural voice
- **Three Providers**:
  - **ElevenLabs**: High-quality, natural-sounding voices (6 voices: Rachel, Domi, Bella, Antoni, Josh, George)
  - **OpenAI**: Accurate Whisper STT + TTS (13 voices; four of them require `gpt-4o-mini-tts`)
  - **Google Gemini**: 30 voices, **text-to-speech only** — microphone input falls back to Whisper, and the UI tells you so
- **Model Selection**: Pick the TTS model per provider; the voice list narrows to the ones that model accepts
- **Per-Conversation Settings**: Voice provider and voice selection persist for each chat
- **Auto-play Option**: Automatically play AI responses
- **Microphone Toggle**: Enable/disable voice input as needed

**Voice Features:**
- 🎤 Click microphone icon to record voice messages
- 🔊 AI responses automatically generate audio when voice output is enabled
- Voice messages are transcribed and saved with audio for playback
- Switch between providers and voices in Settings without losing history

### 7. Settings

Configure the assistant:

- **API Usage Monitor**: Shows the web-search provider (DuckDuckGo needs no key; Tavily usage when selected)
- **Answer Ratings**: the 👍/👎 totals by model and by agent
- **3D Viewer**: STL viewer display options
- **Voice Interaction**:
  - Select voice provider (ElevenLabs, OpenAI or Google Gemini)
  - Choose the TTS model, where the provider offers more than one
  - Choose assistant voice
  - Enable/disable microphone input
  - Enable/disable voice responses
  - Toggle auto-play for responses
- **HPC Configuration**: Set cluster credentials
- **SLURM Cluster Configuration**: Set the EngiOpt project path, virtual-environment path and job notification email
- **Output Management**: Clear generated files from the outputs folder with one click

### 8. W&B Report

A dedicated page that embeds the Weights & Biases report configured via `WANDB_REPORT_URL`, so training results can be reviewed without leaving the app.

## Usage Examples

### Optimize a Design

1. Navigate to the chat interface
2. Type: "Optimize a beam design with 30% volume fraction"
3. View the optimization progress in real-time
4. Download the resulting design

### Analyze a Paper

1. Attach the PDF with the paperclip in the chat input
2. Select a PDF paper
3. Ask: "What are the key findings of this paper?"
4. The assistant will analyze and summarize

### Submit HPC Job

1. Type: "Submit an optimization job to the HPC cluster"
2. Provide job parameters when prompted
3. Monitor job status in the interface
4. Retrieve results when complete

### Export to STL

1. Upload or optimize a design
2. Type: "Export this design to STL for 3D printing"
3. Download the generated STL file
4. Preview the model in the viewer

## Keyboard Shortcuts

- **Ctrl/Cmd + Enter**: Send the whiteboard canvas to chat
- **Ctrl/Cmd + K**: New chat

## Configuration

### 3D Viewer

Settings → Quick Settings → 3D Viewer controls how STL results are displayed.

### Advanced

Settings exposes two collapsible sections at the bottom of the page:

- **Paper Import (Advanced)** — configure the bulk paper import source directory and state file
- **About** — build and environment information

The model and temperature are not on the Settings page. `LLM_MODEL` sets the default model, which the sidebar's model picker can switch per session among `LLM_MODEL_OPTIONS`; temperature comes from `LLM_TEMPERATURE`. See the [configuration guide](../configuration.md).

## Persistence

The UI automatically saves:

- Chat history (in the database — PostgreSQL via `DATABASE_URL`, or the SQLite fallback at `data/conversations.db`)
- User preferences (in the same database, via the `settings` table)
- MMORE document tracking (in database)

## Troubleshooting

### Port Already in Use

If port 8501 is busy:

```bash
streamlit run src/ui/streamlit_app.py --server.port 8502
```

### Connection Issues

Clear the Streamlit cache:

```bash
streamlit cache clear
```

### Performance Issues

For better performance:

1. Limit chat history length
2. Pick a smaller or faster model in the sidebar model picker (`LLM_MODEL_OPTIONS`)
3. Close unused browser tabs

## Development Mode

Auto-reload on file changes:

```bash
streamlit run src/ui/streamlit_app.py --server.runOnSave true
```

## Next Steps

- [Learn about agents](agents.md)
- [Tool reference](tools.md)
- [Configuration guide](../configuration.md)
