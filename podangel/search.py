# Copyright (c) 2026 Dante Edmiston. All rights reserved.
"""Podcast search: Apple iTunes catalog + RSS feed parsing.

Split from the old functions.py (network/search concern). No GUI imports.
Dead code removed during the split: ``get_search_results`` (superseded by
the GUI's own iTunes call and the richer feed helpers below; recoverable
from git history).
"""

import html
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET

import podcastparser
import requests

MAX_EPISODES = 20
BATCH_SIZE = 10


def _parse_itunes_duration(raw):
    """Convert iTunes duration (HH:MM:SS, MM:SS, or seconds) to milliseconds."""
    if not raw:
        return 0
    raw = raw.strip()
    if raw.isdigit():
        return int(raw) * 1000
    parts = raw.split(":")
    try:
        parts = [int(p) for p in parts]
    except ValueError:
        return 0
    if len(parts) == 3:
        return (parts[0] * 3600 + parts[1] * 60 + parts[2]) * 1000
    if len(parts) == 2:
        return (parts[0] * 60 + parts[1]) * 1000
    return 0


def _strip_html(text):
    """Convert HTML to plain text for display in TK labels."""
    if not text:
        return ""

    text = str(text)
    # Convert common block-level tags to newlines.
    text = re.sub(r"<\s*br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*/p\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*/div\s*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*li\s*>", "\n• ", text, flags=re.IGNORECASE)
    text = re.sub(r"<\s*/li\s*>", "", text, flags=re.IGNORECASE)

    # Remove all other tags.
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)

    # Normalize whitespace and blank lines.
    text = re.sub(r"\r\n?|\n", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return text


def get_podcast_episodes(feed_url: str, offset: int = 0, limit: int = MAX_EPISODES):
    """Fetch episodes by parsing the podcast RSS feed."""
    if not feed_url:
        return []

    try:
        response = requests.get(feed_url, timeout=15)
        response.raise_for_status()
    except requests.RequestException:
        return []

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        return []

    ns = {
        "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
        "content": "http://purl.org/rss/1.0/modules/content/",
    }

    episodes = []
    for item in root.iter("item"):
        title = item.findtext("title", default="")

        enclosure = item.find("enclosure")
        audio_url = enclosure.get("url", "") if enclosure is not None else ""

        pub_date = item.findtext("pubDate", default="")

        duration_raw = item.findtext("itunes:duration", default="", namespaces=ns)
        duration_ms = _parse_itunes_duration(duration_raw)

        description = item.findtext("description", default="")
        if not description:
            description = item.findtext("itunes:summary", default="", namespaces=ns)
        if not description:
            description = item.findtext("content:encoded", default="", namespaces=ns)
        description = _strip_html(description)

        episodes.append({
            "track_name": title,
            "audio_url": audio_url,
            "track_time_ms": duration_ms,
            "release_date": pub_date,
            "description": description,
        })

    # Return episodes starting from offset, limited to the specified limit
    return episodes[offset:offset + limit]


def get_podcast_metadata(feed_url: str):
    if not feed_url:
        return {
            "title": "",
            "description": "",
            "author": "",
            "image_url": "",
        }

    try:
        response = requests.get(feed_url, timeout=15)
        response.raise_for_status()
    except requests.RequestException:
        return {
            "title": "",
            "description": "",
            "author": "",
            "image_url": "",
        }

    try:
        root = ET.fromstring(response.content)
    except ET.ParseError:
        return {
            "title": "",
            "description": "",
            "author": "",
            "image_url": "",
        }

    ns = {
        "itunes": "http://www.itunes.com/dtds/podcast-1.0.dtd",
        "content": "http://purl.org/rss/1.0/modules/content/",
    }

    channel = root.find("channel")
    if channel is None:
        channel = root

    title = channel.findtext("title", default="")
    description = channel.findtext("description", default="")
    if not description:
        description = channel.findtext("itunes:summary", default="", namespaces=ns)
    author = channel.findtext("itunes:author", default="", namespaces=ns)
    if not author:
        author = channel.findtext("author", default="")

    image_url = ""
    itunes_image = channel.find("itunes:image", namespaces=ns)
    if itunes_image is not None:
        image_url = itunes_image.get("href", "")
    if not image_url:
        image_tag = channel.find("image")
        if image_tag is not None:
            image_url = image_tag.findtext("url", default="")
    album_metadata = {
        "title": title,
        "description": _strip_html(description),
        "author": author,
        "image_url": image_url,
    }
    return album_metadata


def parse_podcast_feed(url):
    try:
        with urllib.request.urlopen(url) as response:
            feed = podcastparser.parse(url, response)

        podcast_data = feed.get('episodes', [])
        if not isinstance(podcast_data, list):
            podcast_data = []

        sanitized = []
        for episode in podcast_data[:MAX_EPISODES]:
            if isinstance(episode, dict):
                episode = {
                    'title': _strip_html(episode.get('title', '')),
                    'published': _strip_html(episode.get('published', '')),
                    'description': _strip_html(episode.get('description', '')),
                    **episode,
                }
            sanitized.append(episode)

        return sanitized

    except Exception as e:
        print(f"Error parsing feed: {e}", file=sys.stderr)

    return []
