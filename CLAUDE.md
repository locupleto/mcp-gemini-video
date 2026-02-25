# MCP Gemini Video Server

MCP server that uses Google Gemini's native YouTube video understanding to provide video Q&A, transcript extraction, and segment analysis.

## Tools

| Tool | Purpose |
|------|---------|
| `ask_about_video` | General Q&A and summarization of YouTube videos |
| `get_video_transcript` | Extract full transcript with timestamps |
| `analyze_video_segment` | Query a specific time range of a video |

## Environment

- **GOOGLE_API_KEY**: Google API key with Gemini access (same key as `GEMINI_API_KEY` in trading-lab)

## Development

```bash
cd /Volumes/Work/development/projects/git/mcp-gemini-video
source venv/bin/activate && python test_server.py
```

## Architecture

Single-file MCP server following the same pattern as `mcp-ai-search`. Uses `google-genai` SDK (new SDK) with `types.FileData(file_uri=url)` to pass YouTube URLs directly to Gemini.
