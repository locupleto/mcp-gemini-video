#!/usr/bin/env python3
"""
Verification script for the Gemini Video MCP Server.

Tests the core functionality by calling ask_about_video with a known public YouTube video.
Requires GOOGLE_API_KEY environment variable to be set.
"""

import asyncio
import os
import sys


async def test_ask_about_video():
    """Test ask_about_video with a short public YouTube video"""
    # Import handler directly
    from gemini_video_mcp_server import handle_ask_about_video, validate_api_key

    print("=" * 60)
    print("Test: ask_about_video")
    print("=" * 60)

    validate_api_key()

    # Use a well-known short Google video
    result = await handle_ask_about_video({
        "url": "https://www.youtube.com/watch?v=jNQXAC9IVRw",  # "Me at the zoo" - first YouTube video, 19 seconds
        "prompt": "Describe what happens in this video in 2-3 sentences.",
        "model": "gemini-2.0-flash",
    })

    assert len(result) == 1, "Expected exactly one TextContent result"
    text = result[0].text
    assert "Error" not in text or "API" in text, f"Unexpected error: {text}"

    print(text)
    print()
    print("PASSED" if "Answer:" in text else "FAILED - no Answer section in response")
    return "Answer:" in text


async def test_get_video_transcript():
    """Test get_video_transcript"""
    from gemini_video_mcp_server import handle_get_video_transcript

    print("=" * 60)
    print("Test: get_video_transcript")
    print("=" * 60)

    result = await handle_get_video_transcript({
        "url": "https://www.youtube.com/watch?v=jNQXAC9IVRw",
        "model": "gemini-2.0-flash",
    })

    text = result[0].text
    print(text)
    print()
    print("PASSED" if "Transcript:" in text else "FAILED - no Transcript section")
    return "Transcript:" in text


async def test_invalid_url():
    """Test that invalid URLs are rejected"""
    from gemini_video_mcp_server import handle_ask_about_video

    print("=" * 60)
    print("Test: invalid URL rejection")
    print("=" * 60)

    result = await handle_ask_about_video({
        "url": "https://example.com/not-youtube",
        "prompt": "Summarize this",
    })

    text = result[0].text
    is_error = "Error:" in text and "valid YouTube URL" in text
    print(text)
    print()
    print("PASSED" if is_error else "FAILED - invalid URL was not rejected")
    return is_error


async def test_missing_params():
    """Test that missing parameters are caught"""
    from gemini_video_mcp_server import handle_ask_about_video

    print("=" * 60)
    print("Test: missing parameters")
    print("=" * 60)

    # Missing prompt
    result = await handle_ask_about_video({
        "url": "https://www.youtube.com/watch?v=jNQXAC9IVRw",
    })
    text = result[0].text
    missing_prompt = "Error:" in text and "prompt" in text

    # Missing url
    result = await handle_ask_about_video({
        "prompt": "Summarize",
    })
    text2 = result[0].text
    missing_url = "Error:" in text2 and "url" in text2

    passed = missing_prompt and missing_url
    print(f"Missing prompt: {'PASSED' if missing_prompt else 'FAILED'}")
    print(f"Missing URL: {'PASSED' if missing_url else 'FAILED'}")
    return passed


async def main():
    if not os.environ.get("GOOGLE_API_KEY"):
        print("ERROR: GOOGLE_API_KEY environment variable not set")
        print("Set it before running: export GOOGLE_API_KEY=your_key")
        sys.exit(1)

    results = {}

    # Validation tests (no API calls)
    results["invalid_url"] = await test_invalid_url()
    results["missing_params"] = await test_missing_params()

    # API tests
    results["ask_about_video"] = await test_ask_about_video()
    results["get_video_transcript"] = await test_get_video_transcript()

    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    all_passed = True
    for name, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        print(f"  {name}: {status}")
        if not passed:
            all_passed = False

    print()
    print(f"Overall: {'ALL PASSED' if all_passed else 'SOME TESTS FAILED'}")
    sys.exit(0 if all_passed else 1)


if __name__ == "__main__":
    asyncio.run(main())
