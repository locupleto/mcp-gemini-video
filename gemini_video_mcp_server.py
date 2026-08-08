#!/usr/bin/env python3
"""
MCP Server for Gemini YouTube Video Understanding

This server provides tools to:
- ask_about_video: General Q&A and summarization of YouTube videos
- get_video_transcript: Extract full transcript with timestamps
- analyze_video_segment: Query a specific time range of a video

Environment Variables Required:
- GOOGLE_API_KEY: Google API key for Gemini
"""

import os
import re
import sys
import time
import logging
from typing import Any, Sequence

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, CallToolResult, ListToolsResult
from google import genai
from google.genai import types

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger("gemini-video-mcp")

# Environment variables
GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY", "")

# Default model
DEFAULT_MODEL = "gemini-3.5-flash"

# YouTube URL pattern
YOUTUBE_URL_PATTERN = re.compile(
    r'(https?://)?(www\.)?(youtube\.com/watch\?v=|youtu\.be/|youtube\.com/shorts/)[\w-]+'
)


def validate_api_key():
    """Validate that the required API key is set"""
    if not GOOGLE_API_KEY:
        error_msg = "GOOGLE_API_KEY environment variable not set"
        logger.error(error_msg)
        raise ValueError(error_msg)
    logger.info("API key validated successfully")


def validate_youtube_url(url: str) -> bool:
    """Check if the URL looks like a YouTube URL"""
    return bool(YOUTUBE_URL_PATTERN.match(url))


def get_client() -> genai.Client:
    """Create a Gemini client"""
    return genai.Client(api_key=GOOGLE_API_KEY)


async def handle_ask_about_video(arguments: dict) -> Sequence[TextContent]:
    """
    Handle general Q&A about a YouTube video.

    Args:
        arguments: Dictionary containing:
            - url (str): YouTube video URL
            - prompt (str): Question or instruction about the video
            - model (str): Gemini model to use (default: gemini-3.5-flash)
            - temperature (float): Sampling temperature 0.0-2.0 (default: 0.7)
    """
    url = arguments.get("url")
    prompt = arguments.get("prompt")

    if not url:
        return [TextContent(type="text", text="Error: 'url' parameter is required")]
    if not prompt:
        return [TextContent(type="text", text="Error: 'prompt' parameter is required")]
    if not validate_youtube_url(url):
        return [TextContent(type="text", text=f"Error: '{url}' does not appear to be a valid YouTube URL. Expected youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...")]

    model = arguments.get("model", DEFAULT_MODEL)
    temperature = arguments.get("temperature", 0.7)

    logger.info(f"Video Q&A: model={model}, url={url}, prompt={prompt[:50]}...")

    try:
        client = get_client()
        start_time = time.time()

        response = client.models.generate_content(
            model=model,
            contents=[
                types.Content(
                    parts=[
                        types.Part(fileData=types.FileData(fileUri=url)),
                        types.Part(text=prompt),
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                temperature=temperature,
            ),
        )

        response_time = int((time.time() - start_time) * 1000)
        answer = response.text

        result = f"""URL: {url}
Prompt: {prompt}
Model: {model}

Answer:
{answer}

---
Time: {response_time}ms | Model: {model}"""

        logger.info(f"Video Q&A response in {response_time}ms")
        return [TextContent(type="text", text=result)]

    except Exception as e:
        error_msg = f"Gemini API Error: {str(e)}"
        logger.error(error_msg)
        return [TextContent(type="text", text=error_msg)]


async def handle_get_video_transcript(arguments: dict) -> Sequence[TextContent]:
    """
    Extract transcript from a YouTube video.

    Args:
        arguments: Dictionary containing:
            - url (str): YouTube video URL
            - model (str): Gemini model to use (default: gemini-3.5-flash)
    """
    url = arguments.get("url")

    if not url:
        return [TextContent(type="text", text="Error: 'url' parameter is required")]
    if not validate_youtube_url(url):
        return [TextContent(type="text", text=f"Error: '{url}' does not appear to be a valid YouTube URL. Expected youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...")]

    model = arguments.get("model", DEFAULT_MODEL)

    logger.info(f"Transcript extraction: model={model}, url={url}")

    try:
        client = get_client()
        start_time = time.time()

        response = client.models.generate_content(
            model=model,
            contents=[
                types.Content(
                    parts=[
                        types.Part(fileData=types.FileData(fileUri=url)),
                        types.Part(text="Provide a complete transcript of this video with timestamps. Format each segment as [MM:SS] followed by the spoken text."),
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                temperature=0.1,  # Low temperature for accurate transcription
            ),
        )

        response_time = int((time.time() - start_time) * 1000)
        transcript = response.text

        result = f"""URL: {url}
Model: {model}

Transcript:
{transcript}

---
Time: {response_time}ms | Model: {model}"""

        logger.info(f"Transcript extraction in {response_time}ms")
        return [TextContent(type="text", text=result)]

    except Exception as e:
        error_msg = f"Gemini API Error: {str(e)}"
        logger.error(error_msg)
        return [TextContent(type="text", text=error_msg)]


async def handle_analyze_video_segment(arguments: dict) -> Sequence[TextContent]:
    """
    Analyze a specific time segment of a YouTube video.

    Args:
        arguments: Dictionary containing:
            - url (str): YouTube video URL
            - prompt (str): Question about the segment
            - start_offset (str): Start time in seconds
            - end_offset (str): End time in seconds
            - model (str): Gemini model to use (default: gemini-3.5-flash)
            - temperature (float): Sampling temperature 0.0-2.0 (default: 0.7)
    """
    url = arguments.get("url")
    prompt = arguments.get("prompt")
    start_offset = arguments.get("start_offset")
    end_offset = arguments.get("end_offset")

    if not url:
        return [TextContent(type="text", text="Error: 'url' parameter is required")]
    if not prompt:
        return [TextContent(type="text", text="Error: 'prompt' parameter is required")]
    if start_offset is None:
        return [TextContent(type="text", text="Error: 'start_offset' parameter is required (seconds)")]
    if end_offset is None:
        return [TextContent(type="text", text="Error: 'end_offset' parameter is required (seconds)")]
    if not validate_youtube_url(url):
        return [TextContent(type="text", text=f"Error: '{url}' does not appear to be a valid YouTube URL. Expected youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...")]

    model = arguments.get("model", DEFAULT_MODEL)
    temperature = arguments.get("temperature", 0.7)

    # Convert to int
    try:
        start_sec = int(start_offset)
        end_sec = int(end_offset)
    except (ValueError, TypeError):
        return [TextContent(type="text", text="Error: 'start_offset' and 'end_offset' must be integers (seconds)")]

    if start_sec < 0 or end_sec < 0:
        return [TextContent(type="text", text="Error: offsets must be non-negative")]
    if start_sec >= end_sec:
        return [TextContent(type="text", text="Error: 'start_offset' must be less than 'end_offset'")]

    # Format for display
    start_fmt = f"{start_sec // 60}:{start_sec % 60:02d}"
    end_fmt = f"{end_sec // 60}:{end_sec % 60:02d}"

    logger.info(f"Segment analysis: model={model}, url={url}, {start_fmt}-{end_fmt}, prompt={prompt[:50]}...")

    try:
        client = get_client()
        start_time = time.time()

        # Build prompt with time range instruction
        segment_prompt = f"Focus only on the segment from {start_fmt} to {end_fmt} (seconds {start_sec} to {end_sec}). {prompt}"

        response = client.models.generate_content(
            model=model,
            contents=[
                types.Content(
                    parts=[
                        types.Part(
                            fileData=types.FileData(fileUri=url),
                            videoMetadata=types.VideoMetadata(
                                startOffset=f"{start_sec}s",
                                endOffset=f"{end_sec}s",
                            ),
                        ),
                        types.Part(text=segment_prompt),
                    ]
                )
            ],
            config=types.GenerateContentConfig(
                temperature=temperature,
            ),
        )

        response_time = int((time.time() - start_time) * 1000)
        answer = response.text

        result = f"""URL: {url}
Segment: {start_fmt} - {end_fmt}
Prompt: {prompt}
Model: {model}

Answer:
{answer}

---
Time: {response_time}ms | Model: {model}"""

        logger.info(f"Segment analysis response in {response_time}ms")
        return [TextContent(type="text", text=result)]

    except Exception as e:
        error_msg = f"Gemini API Error: {str(e)}"
        logger.error(error_msg)
        return [TextContent(type="text", text=error_msg)]


async def list_tools() -> list[Tool]:
    """List available MCP tools"""
    return [
        Tool(
            name="ask_about_video",
            description="""Ask questions about or summarize a YouTube video using Google Gemini.

Use this tool when you need to:
- Summarize a YouTube video's content
- Ask specific questions about what happens in a video
- Extract key points, topics, or information from a video
- Analyze visual content, presentations, or demonstrations
- Get opinions or reviews discussed in a video

Gemini natively understands YouTube video content including audio, visuals, and text.
Supports youtube.com/watch, youtu.be, and youtube.com/shorts URLs.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "YouTube video URL (youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...)"
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Question or instruction about the video (e.g., 'Summarize this video', 'What are the main arguments?')"
                    },
                    "model": {
                        "type": "string",
                        "default": "gemini-3.5-flash",
                        "enum": [
                            "gemini-3.5-flash",
                            "gemini-3-pro-preview",
                            "gemini-2.5-flash",
                            "gemini-2.5-pro",
                            "gemini-flash-latest",
                            "gemini-pro-latest"
                        ],
                        "description": "Gemini model to use (default: gemini-3.5-flash)"
                    },
                    "temperature": {
                        "type": "number",
                        "default": 0.7,
                        "minimum": 0.0,
                        "maximum": 2.0,
                        "description": "Sampling temperature (0=deterministic, 2=creative)"
                    }
                },
                "required": ["url", "prompt"]
            }
        ),
        Tool(
            name="get_video_transcript",
            description="""Extract a full transcript with timestamps from a YouTube video using Google Gemini.

Use this tool when you need:
- A complete text transcript of a video
- Timestamped captions/subtitles
- To search for specific spoken content in a video

Returns formatted transcript with [MM:SS] timestamps.
Supports youtube.com/watch, youtu.be, and youtube.com/shorts URLs.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "YouTube video URL (youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...)"
                    },
                    "model": {
                        "type": "string",
                        "default": "gemini-3.5-flash",
                        "enum": [
                            "gemini-3.5-flash",
                            "gemini-3-pro-preview",
                            "gemini-2.5-flash",
                            "gemini-2.5-pro",
                            "gemini-flash-latest",
                            "gemini-pro-latest"
                        ],
                        "description": "Gemini model to use (default: gemini-3.5-flash)"
                    }
                },
                "required": ["url"]
            }
        ),
        Tool(
            name="analyze_video_segment",
            description="""Analyze a specific time segment of a YouTube video using Google Gemini.

Use this tool when you need to:
- Focus on a particular part of a long video
- Ask about something that happens at a specific timestamp
- Compare different sections of a video
- Analyze a specific scene, slide, or demonstration

Specify start and end times in seconds. The model will focus its analysis
on just that portion of the video.
Supports youtube.com/watch, youtu.be, and youtube.com/shorts URLs.""",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "YouTube video URL (youtube.com/watch?v=..., youtu.be/..., or youtube.com/shorts/...)"
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Question about the video segment"
                    },
                    "start_offset": {
                        "type": "integer",
                        "minimum": 0,
                        "description": "Start time in seconds (e.g., 120 for 2:00)"
                    },
                    "end_offset": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "End time in seconds (e.g., 180 for 3:00)"
                    },
                    "model": {
                        "type": "string",
                        "default": "gemini-3.5-flash",
                        "enum": [
                            "gemini-3.5-flash",
                            "gemini-3-pro-preview",
                            "gemini-2.5-flash",
                            "gemini-2.5-pro",
                            "gemini-flash-latest",
                            "gemini-pro-latest"
                        ],
                        "description": "Gemini model to use (default: gemini-3.5-flash)"
                    },
                    "temperature": {
                        "type": "number",
                        "default": 0.7,
                        "minimum": 0.0,
                        "maximum": 2.0,
                        "description": "Sampling temperature (0=deterministic, 2=creative)"
                    }
                },
                "required": ["url", "prompt", "start_offset", "end_offset"]
            }
        ),
    ]


async def call_tool(name: str, arguments: Any) -> Sequence[TextContent]:
    """Handle tool calls"""
    if name == "ask_about_video":
        return await handle_ask_about_video(arguments)
    elif name == "get_video_transcript":
        return await handle_get_video_transcript(arguments)
    elif name == "analyze_video_segment":
        return await handle_analyze_video_segment(arguments)
    else:
        return [TextContent(type="text", text=f"Unknown tool: {name}")]


# --- MCP SDK 2.x adapters ----------------------------------------------------
# list_tools()/call_tool() above keep their v1 signatures so tests and scripts
# can import and call them directly. These thin adapters bridge them to the
# SDK 2.x handler contract (ctx/params in, *Result models out) and restore v1
# error semantics: any exception from the legacy handler becomes
# CallToolResult(is_error=True, text=str(e)) — readable by the model — instead
# of an opaque JSON-RPC internal error.

async def _on_list_tools(ctx, params) -> ListToolsResult:
    return ListToolsResult(tools=await list_tools())


async def _on_call_tool(ctx, params) -> CallToolResult:
    try:
        content = await call_tool(params.name, params.arguments or {})
        return CallToolResult(content=list(content), is_error=False)
    except Exception as e:
        return CallToolResult(
            content=[TextContent(type="text", text=str(e))],
            is_error=True,
        )


server = Server(
    "gemini-video",
    version="1.0.0",
    on_list_tools=_on_list_tools,
    on_call_tool=_on_call_tool,
)


async def main():
    """Main entry point for the MCP server"""
    logger.info("Starting Gemini Video MCP Server...")

    try:
        validate_api_key()

        async with stdio_server() as (read_stream, write_stream):
            logger.info("MCP Server ready and listening on stdio")
            await server.run(
                read_stream,
                write_stream,
                server.create_initialization_options()
            )
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())
