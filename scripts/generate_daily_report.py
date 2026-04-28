"""Generate the ArXiv daily report once.

This script is intended for scheduled execution, for example from Windows
Task Scheduler. It reuses the existing ArxivDailyAgent pipeline and exits
after one report generation attempt.
"""

import argparse
import asyncio
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from lab_agent.agents.arxiv_daily_agent import ArxivDailyAgent  # noqa: E402


DEFAULT_ARXIV_URL = "https://arxiv.org/list/cond-mat/new"


async def run_once(args: argparse.Namespace) -> int:
    load_dotenv(PROJECT_ROOT / ".env")

    report_date = args.date or datetime.now().strftime("%Y-%m-%d")

    if args.skip_weekends and datetime.now().weekday() >= 5:
        print(f"Skipping weekend run for {report_date}.")
        return 0

    agent = ArxivDailyAgent({"reports_dir": args.reports_dir})
    await agent.initialize()

    try:
        result = await agent.process_task(
            {
                "type": "generate_daily_report",
                "date": report_date,
                "url": args.url,
            }
        )
    finally:
        await agent.cleanup()

    if result.get("success"):
        cache_note = " (from cache)" if result.get("from_cache") else ""
        print(
            f"Report {report_date} complete{cache_note}: "
            f"{result.get('total_papers', 0)} papers"
        )
        print(f"Priority counts: {result.get('priority_counts', {})}")
        return 0

    print(f"Report generation failed: {result.get('error', 'unknown error')}")
    return 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate one ArXiv daily report.")
    parser.add_argument("--date", help="Report date in YYYY-MM-DD format. Defaults to today.")
    parser.add_argument("--url", default=DEFAULT_ARXIV_URL, help="ArXiv list URL to scrape.")
    parser.add_argument("--reports-dir", default="./reports", help="Directory for reports.")
    parser.add_argument(
        "--skip-weekends",
        action="store_true",
        help="Exit successfully without generating reports on local Saturdays/Sundays.",
    )
    return parser.parse_args()


def main() -> int:
    return asyncio.run(run_once(parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
