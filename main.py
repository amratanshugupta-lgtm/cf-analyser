from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
import requests
from collections import defaultdict
import random
from datetime import datetime, timezone
from typing import Optional

app = FastAPI(title="Codeforces Performance Analyzer")

CF_API_BASE = "https://codeforces.com/api"


@app.get("/")
def home():
    return FileResponse("index.html")


@app.get("/analyze/{handle}")
def analyze_user(handle: str):
    # 1. Fetch basic user info (rating, rank, etc.)
    info_res = requests.get(f"{CF_API_BASE}/user.info?handles={handle}", timeout=10)
    if info_res.status_code != 200 or info_res.json().get("status") != "OK":
        raise HTTPException(status_code=404, detail=f"Codeforces user '{handle}' not found.")
    
    user_info = info_res.json()["result"][0]

    # 2. Fetch user's submission history
    status_res = requests.get(f"{CF_API_BASE}/user.status?handle={handle}", timeout=10)
    if status_res.status_code != 200 or status_res.json().get("status") != "OK":
        raise HTTPException(status_code=502, detail="Could not fetch submissions from Codeforces.")

    # Fetch contest rating history
    rating_resp = requests.get(f"https://codeforces.com/api/user.rating?handle={handle}", timeout=10).json()

    rating_history = []
    if rating_resp.get("status") == "OK":
        for contest in rating_resp["result"]:
            date_str = datetime.fromtimestamp(contest["ratingUpdateTimeSeconds"], tz=timezone.utc).strftime("%b %Y")
            rating_history.append({
            "contest": contest["contestName"],
            "rating": contest["newRating"],
            "delta": contest["newRating"] - contest["oldRating"],
            "rank": contest["rank"],
            "date": date_str,
            "timestamp": contest["ratingUpdateTimeSeconds"] * 1000,
            })

    submissions = status_res.json()["result"]

    # 3. Process submissions
    solved_problems = set()
    rating_distribution = defaultdict(int)
    tag_stats = defaultdict(lambda: {"solved": 0, "attempts": 0})
    verdict_counts = defaultdict(int)

    for sub in submissions:
        verdict = sub.get("verdict", "UNKNOWN")
        verdict_counts[verdict] += 1

        problem = sub.get("problem", {})
        # Unique ID for each problem (e.g., "1920A")
        problem_id = f"{problem.get('contestId', '')}{problem.get('index', '')}"
        tags = problem.get("tags", [])

        # Count every attempt per tag
        for tag in tags:
            tag_stats[tag]["attempts"] += 1

        # Only count each solved problem once (deduplication)
        if verdict == "OK" and problem_id not in solved_problems:
            solved_problems.add(problem_id)

            rating = problem.get("rating")
            if rating:
                rating_distribution[str(rating)] += 1

            for tag in tags:
                tag_stats[tag]["solved"] += 1

    # 4. Calculate accuracy per tag and find weakest topics
    tag_analysis = []
    for tag, counts in tag_stats.items():
        accuracy = round((counts["solved"] / counts["attempts"]) * 100, 1) if counts["attempts"] > 0 else 0
        tag_analysis.append({
            "tag": tag,
            "solved": counts["solved"],
            "attempts": counts["attempts"],
            "accuracy": accuracy
        })

    # Sort tags by lowest accuracy (only looking at tags with at least 3 attempts)
    weak_tags = sorted(
        [t for t in tag_analysis if t["attempts"] >= 3],
        key=lambda x: x["accuracy"]
    )[:5]

    # Sort tags by most solved for charts
    strong_tags = sorted(tag_analysis, key=lambda x: x["solved"], reverse=True)[:8]

    return {
        "handle": user_info.get("handle"),
        "rating": user_info.get("rating", "Unrated"),
        "max_rating": user_info.get("maxRating", "Unrated"),
        "avatar": user_info.get("titlePhoto", ""),
        "rank": user_info.get("rank", "unrated"),
        "total_submissions": len(submissions),
        "unique_solved": len(solved_problems),
        "verdicts": dict(verdict_counts),
        "rating_distribution": dict(sorted(rating_distribution.items(), key=lambda x: int(x[0]))),
        "strong_tags": strong_tags,
        "weak_tags": weak_tags,
        "rating_history": rating_history
    }
    # In-memory cache so we don't re-download 9,000+ problems on every request
PROBLEMSET_CACHE = []


def get_all_problems():
    global PROBLEMSET_CACHE
    if not PROBLEMSET_CACHE:
        res = requests.get(f"{CF_API_BASE}/problemset.problems", timeout=15)
        if res.status_code != 200 or res.json().get("status") != "OK":
            raise HTTPException(status_code=502, detail="Could not fetch Codeforces problemset.")
        PROBLEMSET_CACHE = res.json()["result"]["problems"]
    return PROBLEMSET_CACHE


@app.get("/recommend/{handle}")
def recommend_problems(handle: str, count: int = 5, offset: int = 200, tag: Optional[str] = None):
    # 1. Reuse our analyze function to get the user's rating and weak tags
    analysis = analyze_user(handle)
    
    # 2. Get the exact set of problems the user already solved
    status_res = requests.get(f"{CF_API_BASE}/user.status?handle={handle}", timeout=10)
    submissions = status_res.json().get("result", [])
    solved_ids = {
        f"{s['problem'].get('contestId', '')}{s['problem'].get('index', '')}"
        for s in submissions
        if s.get("verdict") == "OK"
    }

    # 3. Set target rating range: current rating to +200 (default 800-1000 if unrated)
    raw_rating = analysis["rating"]
    base_rating = raw_rating if isinstance(raw_rating, int) else 800
    if offset == 0:
        min_rating = max(800, base_rating)
        max_rating = max(1100, base_rating + 300)
    else:
        min_rating = max(800, base_rating + offset - 100)
        max_rating = max(1000, base_rating + offset)

    # Pick top 3 weak tags (or fallback topics if they have very few submissions)
    weak_tag_names = [t["tag"] for t in analysis["weak_tags"][:3]]
    if not weak_tag_names:
        weak_tag_names = ["implementation", "greedy", "math"]

    # 4. Filter all Codeforces problems
    all_problems = get_all_problems()
    candidates = []

    for prob in all_problems:
        prob_id = f"{prob.get('contestId', '')}{prob.get('index', '')}"
        prob_rating = prob.get("rating")
        prob_tags = prob.get("tags", [])

        # Must have a rating, be unsolved, fit the difficulty window, and match a weak tag
        matches_tag = (
            tag in prob_tags
            if tag
            else any(t in weak_tag_names for t in prob_tags)
        )

        if (
            prob_rating
            and prob_id not in solved_ids
            and min_rating <= prob_rating <= max_rating
            and matches_tag
        ):
            candidates.append({
                "id": prob_id,
                "name": prob.get("name"),
                "rating": prob_rating,
                "tags": prob_tags,
                "url": f"https://codeforces.com/problemset/problem/{prob.get('contestId')}/{prob.get('index')}"
            })

    # 5. Return a random sample of 'count' problems
    recommendations = random.sample(candidates, min(count, len(candidates)))

    return {
        "handle": analysis["handle"],
        "target_rating_range": f"{min_rating} - {max_rating}",
        "focus_tags": weak_tag_names,
        "recommended_problems": recommendations
    }