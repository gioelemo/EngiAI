#!/usr/bin/env python3
"""Operator smoke check for the URL upload path.

Exercises upload_url_to_mmore.py end-to-end against a running MMORE instance:
GitHub URL rewriting, service health, content download, and a real upload.

Run it by hand; it is not part of the test suite:

    python scripts/smoke_url_upload.py

Deliberately not named ``test_*``. The last check uploads a document to
whatever MMORE instance the environment points at, so this must never be
picked up by pytest collection.
"""

import logging
import sys
from pathlib import Path

from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.upload_url_to_mmore import (  # noqa: E402
    download_content,
    get_github_raw_url,
    upload_url_to_mmore,
)
from src.tools import MMOREClient  # noqa: E402

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


def _check_github_url_conversion():
    """Check GitHub blob URLs are rewritten to raw URLs."""
    logger.info("=" * 60)
    logger.info("Check 1: GitHub URL Conversion")
    logger.info("=" * 60)

    test_cases = [
        (
            "https://github.com/EPFLiGHT/mmore/blob/master/docs/process.md",
            "https://raw.githubusercontent.com/EPFLiGHT/mmore/master/docs/process.md",
        ),
        (
            "https://github.com/user/repo/blob/main/README.md",
            "https://raw.githubusercontent.com/user/repo/main/README.md",
        ),
        ("https://example.com/page.html", "https://example.com/page.html"),
    ]

    all_passed = True
    for input_url, expected_url in test_cases:
        result = get_github_raw_url(input_url)
        passed = result == expected_url
        all_passed = all_passed and passed

        status = "✓ PASS" if passed else "✗ FAIL"
        logger.info(f"{status}: {input_url[:50]}...")
        if not passed:
            logger.error(f"  Expected: {expected_url}")
            logger.error(f"  Got: {result}")

    return all_passed


def _check_mmore_connection():
    """Check the MMORE service is reachable."""
    logger.info("=" * 60)
    logger.info("Check 2: MMORE Service Connection")
    logger.info("=" * 60)

    try:
        client = MMOREClient()
        is_healthy = client.health_check()

        if is_healthy:
            logger.info("✓ PASS: MMORE service is healthy and reachable")
            return True
        else:
            logger.warning("✗ FAIL: MMORE service is not responding")
            logger.warning("  Make sure MMORE is running at: " + client.base_url)
            return False

    except Exception:
        logger.exception("✗ FAIL: Error connecting to MMORE")
        return False


def _check_download_content():
    """Check content downloads from a URL."""
    logger.info("=" * 60)
    logger.info("Check 3: Content Download")
    logger.info("=" * 60)

    # Use a simple, reliable test URL
    test_url = "https://raw.githubusercontent.com/EPFLiGHT/mmore/master/README.md"
    temp_dir = Path("data/temp")
    temp_dir.mkdir(parents=True, exist_ok=True)
    output_file = temp_dir / "test_download.md"

    try:
        success = download_content(test_url, output_file)

        if success and output_file.exists():
            file_size = output_file.stat().st_size
            logger.info(f"✓ PASS: Downloaded {file_size} bytes to {output_file}")

            # Clean up
            output_file.unlink()
            return True
        else:
            logger.error("✗ FAIL: Download failed or file not created")
            return False

    except Exception:
        logger.exception("✗ FAIL: Download error")
        return False


def _check_full_upload_workflow():
    """Check the full upload workflow. Uploads a real document."""
    logger.info("=" * 60)
    logger.info("Check 4: Full Upload Workflow")
    logger.info("=" * 60)

    # Use a small test file from GitHub
    test_url = "https://github.com/EPFLiGHT/mmore/blob/master/README.md"

    logger.info("This check uploads a file to MMORE.")
    logger.info(f"Test URL: {test_url}")

    try:
        # Check if MMORE is available first
        client = MMOREClient()
        if not client.health_check():
            logger.warning("✗ SKIP: MMORE service not available")
            logger.warning("  Start MMORE to run this check")
            return None  # Skip, not fail

        logger.info("Attempting upload...")
        success = upload_url_to_mmore(
            url=test_url, file_id="test_mmore_readme", keep_file=False
        )

        if success:
            logger.info("✓ PASS: Successfully uploaded test file to MMORE")
            logger.info("  You can now query this document through the RAG agent")
            logger.info('  Try asking: "What is MMORE?" in your Streamlit interface')
            return True
        else:
            logger.error("✗ FAIL: Upload workflow failed")
            return False

    except Exception as e:
        logger.error(f"✗ FAIL: Upload error: {e}", exc_info=True)
        return False


def run_all_checks():
    """Run every smoke check and return a process exit code."""
    logger.info("\n")
    logger.info("=" * 60)
    logger.info("URL Upload Smoke Checks")
    logger.info("=" * 60)
    logger.info("\n")

    results = {
        "GitHub URL Conversion": _check_github_url_conversion(),
        "MMORE Connection": _check_mmore_connection(),
        "Content Download": _check_download_content(),
        "Full Upload Workflow": _check_full_upload_workflow(),
    }

    # Print summary
    logger.info("\n")
    logger.info("=" * 60)
    logger.info("Summary")
    logger.info("=" * 60)

    passed = sum(1 for r in results.values() if r is True)
    failed = sum(1 for r in results.values() if r is False)
    skipped = sum(1 for r in results.values() if r is None)
    total = len(results)

    for check_name, result in results.items():
        if result is True:
            status = "✓ PASS"
        elif result is False:
            status = "✗ FAIL"
        else:
            status = "⊘ SKIP"
        logger.info(f"{status}: {check_name}")

    logger.info("-" * 60)
    logger.info(
        f"Results: {passed} passed, {failed} failed, {skipped} skipped out of {total}"
    )
    logger.info("=" * 60)

    # Return exit code
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    exit_code = run_all_checks()
    sys.exit(exit_code)
