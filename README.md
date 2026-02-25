# MCP Gemini Video

An MCP server for YouTube video understanding using Google Gemini's native video capabilities.

## Features

- **ask_about_video** - Ask questions about or summarize YouTube videos
- **get_video_transcript** - Extract full transcript with timestamps
- **analyze_video_segment** - Focus analysis on a specific time range

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Configuration

Add to your `.mcp.json`:

```json
{
  "gemini-video": {
    "type": "stdio",
    "command": "/path/to/mcp-gemini-video/venv/bin/python3",
    "args": ["/path/to/mcp-gemini-video/gemini_video_mcp_server.py"],
    "env": {
      "GOOGLE_API_KEY": "your-api-key"
    }
  }
}
```

## Usage

Once registered as an MCP server, the tools are available through any MCP client (e.g., Claude Code).

```
ask_about_video(url="https://youtube.com/watch?v=...", prompt="Summarize this video")
get_video_transcript(url="https://youtube.com/watch?v=...")
analyze_video_segment(url="https://youtube.com/watch?v=...", prompt="What is shown?", start_offset=60, end_offset=120)
```
