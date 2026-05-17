import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List, Optional

import requests


GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"
TIMEOUT = 10


def configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def clean_text(value: Any) -> str:
    if not value:
        return ""
    text = re.sub(r"<[^>]+>", " ", str(value))
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def topic_from_task(task: str) -> str:
    cleaned = task.strip()
    cleaned = re.sub(r"(?i)^write\s+(a\s+)?(blog\s+post|article|post)\s+about\s+", "", cleaned)
    cleaned = re.sub(r"(?i)\s+for\s+.+$", "", cleaned)
    return cleaned.strip(" .") or task


def request_json(url: str, *, params: Optional[Dict[str, Any]] = None, headers: Optional[Dict[str, str]] = None) -> Any:
    response = requests.get(url, params=params, headers=headers, timeout=TIMEOUT)
    response.raise_for_status()
    return response.json()


def fetch_hackernews(topic: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://hn.algolia.com/api/v1/search",
            params={"query": topic, "tags": "story", "hitsPerPage": 15},
        )
        angles = []
        for hit in data.get("hits", [])[:15]:
            title = clean_text(hit.get("title") or hit.get("story_title") or "Untitled Hacker News story")
            url = hit.get("url") or f"https://news.ycombinator.com/item?id={hit.get('objectID')}"
            points = hit.get("points", 0) or 0
            comments = hit.get("num_comments", 0) or 0
            angles.append(
                {
                    "source": "Hacker News",
                    "title": title,
                    "url": url,
                    "engagement": points + comments,
                    "text": f"{title} ({points} points, {comments} comments)",
                }
            )
        return {"name": "Hacker News", "angles": angles, "error": None}
    except Exception as exc:
        return {"name": "Hacker News", "angles": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_reddit(topic: str) -> Dict[str, Any]:
    try:
        data = request_json(
            "https://www.reddit.com/search.json",
            params={"q": topic, "limit": 15, "sort": "relevance", "t": "month"},
            headers={"User-Agent": "agent-social-media-writer/1.0"},
        )
        angles = []
        for child in data.get("data", {}).get("children", [])[:15]:
            post = child.get("data", {})
            title = clean_text(post.get("title") or "Untitled Reddit post")
            body = clean_text(post.get("selftext"))
            subreddit = post.get("subreddit_name_prefixed", "Reddit")
            permalink = post.get("permalink", "")
            url = f"https://www.reddit.com{permalink}" if permalink else post.get("url", "")
            score = post.get("score", 0) or 0
            comments = post.get("num_comments", 0) or 0
            text = title if not body else f"{title}. {body[:500]}"
            text += f" ({subreddit}, {score} score, {comments} comments)"
            angles.append(
                {
                    "source": "Reddit",
                    "title": f"{title} ({subreddit})",
                    "url": url,
                    "engagement": score + comments,
                    "text": text,
                }
            )
        return {"name": "Reddit", "angles": angles, "error": None}
    except Exception as exc:
        return {"name": "Reddit", "angles": [], "error": f"{type(exc).__name__}: {exc}"}


def fetch_angles(topic: str) -> List[Dict[str, Any]]:
    results = []
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(fetch_hackernews, topic), executor.submit(fetch_reddit, topic)]
        for future in as_completed(futures):
            results.append(future.result())
    return results


def number_angles(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    numbered = []
    angle_id = 1
    for result in results:
        for angle in result["angles"]:
            row = dict(angle)
            row["id"] = angle_id
            numbered.append(row)
            angle_id += 1
    return sorted(numbered, key=lambda row: row.get("engagement", 0), reverse=True)


def groq_social(task: str, topic: str, angles: List[Dict[str, Any]], failures: List[str]) -> Optional[str]:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key or not angles:
        return None

    angle_lines = "\n".join(
        f"[{angle['id']}] {angle['source']}: {angle['title']} | engagement={angle['engagement']} | {angle['url']} | {angle['text'][:650]}"
        for angle in angles[:18]
    )
    prompt = f"""
Original task: {task}
Topic: {topic}

Trending HN and Reddit angles:
{angle_lines}

Failures:
{failures or "None"}

Write platform-specific social content in a viral, punchy style. Ground the content in the fetched angles.
Do not invent facts. Use hooks, short lines, and business-relevant framing.

Required headings exactly:
LinkedIn post (200 words)
Twitter/X thread (5 tweets)
Key hashtags

LinkedIn post should be around 200 words.
Twitter/X thread must contain exactly 5 numbered tweets.
Key hashtags should contain 6-10 hashtags.
"""
    try:
        response = requests.post(
            GROQ_API_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": GROQ_MODEL,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a viral social media writer. Be punchy, platform-aware, and evidence-grounded.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "temperature": 0.55,
                "max_tokens": 1100,
            },
            timeout=TIMEOUT,
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"].strip()
    except Exception as exc:
        failures.append(f"Groq API failed: {type(exc).__name__}: {exc}")
        return None


def compact(text: str, limit: int = 150) -> str:
    text = clean_text(text)
    if len(text) <= limit:
        return text
    return text[: limit - 3].rstrip() + "..."


def display_topic(topic: str) -> str:
    return " ".join(word.upper() if word.lower() == "ai" else word.capitalize() for word in topic.split())


def fallback_social(topic: str, angles: List[Dict[str, Any]], failures: List[str]) -> str:
    top = angles[:5]
    topic_label = display_topic(topic)
    hook = compact(top[0]["title"], 100) if top else f"{topic} is getting attention"
    second = compact(top[1]["title"], 100) if len(top) > 1 else "The signal is still early"
    third = compact(top[2]["title"], 100) if len(top) > 2 else "Leaders should watch the use cases, not the hype"

    lines = [
        "LinkedIn post (200 words)",
        (
            f"{topic_label} is moving from slideware to operating model.\n\n"
            f"The signal: people are not just asking what it is. They are debating what happens when it touches real workflows.\n\n"
            f"One trending angle: {hook}."
            + (f" [{top[0]['id']}]" if top else "")
            + f"\n\nAnother angle: {second}."
            + (f" [{top[1]['id']}]" if len(top) > 1 else "")
            + "\n\nFor business leaders, the takeaway is simple: do not start with a tool. Start with a workflow. "
            "Where is your team losing time to repetitive research, routing, drafting, monitoring, or follow-up? "
            "That is where the first serious use case usually lives.\n\n"
            "The risk is just as real: if ownership, review, and data access are vague, the pilot becomes a liability. "
            "The winners will not be the companies with the loudest demos. They will be the ones with clear metrics, "
            "human escalation paths, and disciplined rollout plans.\n\n"
            "The question is no longer: should we pay attention?\n\n"
            "The question is: which process should we redesign first?"
        ),
        "",
        "Twitter/X thread (5 tweets)",
        f"1. {topic_label} is not just a tech trend anymore. It is becoming a workflow strategy question.",
        f"2. Trending angle: {hook}" + (f" [{top[0]['id']}]" if top else ""),
        f"3. Another signal: {second}" + (f" [{top[1]['id']}]" if len(top) > 1 else ""),
        f"4. Watch the tension: {third}" + (f" [{top[2]['id']}]" if len(top) > 2 else ""),
        "5. Executive takeaway: pick one workflow, define the metric, add human review, and scale only when the process improves.",
        "",
        "Key hashtags",
        "#AIAgents #ArtificialIntelligence #BusinessStrategy #FutureOfWork #Automation #Leadership #DigitalTransformation",
    ]

    if failures:
        lines.append("")
        lines.extend(f"- {failure}" for failure in failures)

    return "\n".join(lines)


def main() -> None:
    configure_stdout()
    task = os.environ.get("TASK", "").strip()
    if not task:
        print(
            "LinkedIn post (200 words)\n"
            "No TASK environment variable was provided.\n\n"
            "Twitter/X thread (5 tweets)\n"
            "1. Set TASK to a topic and rerun.\n"
            "2. No social angles were fetched.\n"
            "3. No post was generated.\n"
            "4. Add GROQ_API_KEY for LLM writing.\n"
            "5. The fallback still works with fetched data.\n\n"
            "Key hashtags\n"
            "#SocialMedia #ContentMarketing"
        )
        return

    topic = topic_from_task(task)
    results = fetch_angles(topic)
    angles = number_angles(results)
    failures = [f"{result['name']} failed: {result['error']}" for result in results if result.get("error")]
    post = groq_social(task, topic, angles, failures) or fallback_social(topic, angles, failures)
    print(post)


if __name__ == "__main__":
    main()
