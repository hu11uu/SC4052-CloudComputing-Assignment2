"""
crawler.py
==========
AI Web Crawler Prioritisation via PageRank — Assignment 2, Q6(i)

Implements the composite crawl-priority heuristic:

    Score(u) = alpha * PageRank(u)  +  beta * ContentQuality(u)
               if robots.txt permits crawling

    Score(u) = -inf
               if robots.txt disallows crawling

The heuristic balances link-graph authority (PageRank) with content quality
signals (domain trust, text density, citation presence) while strictly
honouring the Robots Exclusion Protocol (https://www.robotstxt.org/).

Usage
-----
    from pagerank import power_iteration_pagerank
    from crawler  import build_demo_web_graph, top_k_urls_to_crawl, print_crawl_results

    web_graph = build_demo_web_graph()
    pr, _     = power_iteration_pagerank(web_graph, p=0.15)
    results   = top_k_urls_to_crawl(web_graph, pr, k=5)
    print_crawl_results(results)

References
----------
- OpenAI GPTBot: https://platform.openai.com/docs/bots
- Robots Exclusion Protocol: https://www.robotstxt.org/
- Raffel et al. (2020). Exploring the Limits of Transfer Learning (C4 dataset).
"""

# ─────────────────────────────────────────────────────────────────────────────
# Metadata stores  (in a production crawler these come from HTTP headers,
# a domain-trust database, and a lightweight content classifier)
# ─────────────────────────────────────────────────────────────────────────────

# robots.txt allowance: True = GPTBot-like crawler is permitted
ROBOTS_ALLOWED = {
    "https://arxiv.org/abs/2301.00001":   True,
    "https://arxiv.org/abs/2301.00002":   True,
    "https://www.example-paywalled.com":  False,   # disallows crawling
    "https://research.openai.com/paper1": True,
    "https://research.openai.com/paper2": True,
    "https://deepmind.google/research/1": True,
    "https://deepmind.google/research/2": True,
    "https://spam-farm.net/page1":        False,   # disallows crawling
    "https://spam-farm.net/page2":        False,   # disallows crawling
    "https://nature.com/articles/abc123": True,
}

# Content quality proxy (0–1).  Derived from: domain trust rank, text-to-HTML
# ratio, presence of structured citations, absence of boilerplate duplication.
CONTENT_QUALITY = {
    "https://arxiv.org/abs/2301.00001":   0.95,
    "https://arxiv.org/abs/2301.00002":   0.93,
    "https://www.example-paywalled.com":  0.80,
    "https://research.openai.com/paper1": 0.90,
    "https://research.openai.com/paper2": 0.88,
    "https://deepmind.google/research/1": 0.92,
    "https://deepmind.google/research/2": 0.91,
    "https://spam-farm.net/page1":        0.10,
    "https://spam-farm.net/page2":        0.08,
    "https://nature.com/articles/abc123": 0.97,
}


# ─────────────────────────────────────────────────────────────────────────────
# Demo web graph
# ─────────────────────────────────────────────────────────────────────────────

def build_demo_web_graph() -> dict:
    """
    Construct a small directed web graph representing a slice of the academic
    research web.  Each key is a URL; values are lists of outlink URLs.

    Returns
    -------
    dict  {url: [out-link urls]}
    """
    web_graph = {url: [] for url in ROBOTS_ALLOWED}

    web_graph["https://arxiv.org/abs/2301.00001"] = [
        "https://research.openai.com/paper1",
        "https://nature.com/articles/abc123",
    ]
    web_graph["https://arxiv.org/abs/2301.00002"] = [
        "https://arxiv.org/abs/2301.00001",
        "https://deepmind.google/research/1",
    ]
    web_graph["https://research.openai.com/paper1"] = [
        "https://arxiv.org/abs/2301.00001",
        "https://deepmind.google/research/1",
    ]
    web_graph["https://research.openai.com/paper2"] = [
        "https://research.openai.com/paper1",
    ]
    web_graph["https://deepmind.google/research/1"] = [
        "https://nature.com/articles/abc123",
        "https://arxiv.org/abs/2301.00002",
    ]
    web_graph["https://deepmind.google/research/2"] = [
        "https://deepmind.google/research/1",
    ]
    web_graph["https://nature.com/articles/abc123"] = [
        "https://arxiv.org/abs/2301.00001",
        "https://arxiv.org/abs/2301.00002",
        "https://research.openai.com/paper1",
    ]
    web_graph["https://spam-farm.net/page1"] = [
        "https://spam-farm.net/page2",
    ]
    web_graph["https://spam-farm.net/page2"] = [
        "https://spam-farm.net/page1",
    ]
    web_graph["https://www.example-paywalled.com"] = []

    return web_graph


# ─────────────────────────────────────────────────────────────────────────────
# Composite crawl-priority heuristic
# ─────────────────────────────────────────────────────────────────────────────

def crawl_score(url: str, pagerank: float,
                alpha: float = 0.6, beta: float = 0.4) -> float:
    """
    Composite crawl-priority score:

        Score(u) = alpha * PageRank(u)  +  beta * ContentQuality(u)
                   [if robots.txt allows]
        Score(u) = -inf
                   [if robots.txt disallows]

    Parameters
    ----------
    url       : str    Target URL.
    pagerank  : float  Precomputed PageRank score for this URL.
    alpha     : float  Weight on PageRank component (default 0.6).
    beta      : float  Weight on ContentQuality component (default 0.4).

    Returns
    -------
    float  Priority score; -inf means do not crawl.
    """
    if not ROBOTS_ALLOWED.get(url, True):
        return float("-inf")
    cq = CONTENT_QUALITY.get(url, 0.5)   # default 0.5 if unknown
    return alpha * pagerank + beta * cq


def top_k_urls_to_crawl(web_graph: dict, pageranks: dict,
                         k: int = 5,
                         alpha: float = 0.6,
                         beta: float = 0.4) -> list:
    """
    Rank all URLs in *web_graph* by composite crawl-priority and return the
    top-k that are permitted by robots.txt.

    Parameters
    ----------
    web_graph  : dict   {url: [out-link urls]}
    pageranks  : dict   {url: pagerank_score}
    k          : int    Number of top URLs to return.
    alpha, beta: float  Heuristic weights (must sum to 1 for interpretability).

    Returns
    -------
    list of tuples  [(url, composite_score, pagerank, content_quality), ...]
                    sorted descending by composite_score, length <= k.
    """
    scored = []
    for url in web_graph:
        pr    = pageranks.get(url, 0.0)
        score = crawl_score(url, pr, alpha, beta)
        if score > float("-inf"):
            cq = CONTENT_QUALITY.get(url, 0.5)
            scored.append((url, score, pr, cq))

    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:k]


# ─────────────────────────────────────────────────────────────────────────────
# Display helper
# ─────────────────────────────────────────────────────────────────────────────

def print_crawl_results(results: list) -> None:
    """Pretty-print the top-k crawl targets."""
    print(f"\n{'Rank':<5} {'PageRank':>10} {'Content Q':>10} {'Score':>8}  URL")
    print("-" * 95)
    for rank, (url, score, pr, cq) in enumerate(results, 1):
        short = url.replace("https://", "")
        print(f"{rank:<5} {pr:>10.4f} {cq:>10.3f} {score:>8.4f}  {short}")


# ─────────────────────────────────────────────────────────────────────────────
# Quick self-test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    from pagerank import power_iteration_pagerank

    web_graph    = build_demo_web_graph()
    pr, iters    = power_iteration_pagerank(web_graph, p=0.15)
    top5         = top_k_urls_to_crawl(web_graph, pr, k=5)

    print(f"Converged in {iters} iterations.")
    print_crawl_results(top5)
