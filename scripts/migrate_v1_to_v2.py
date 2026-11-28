"""
scripts/migrate_v1_to_v2.py
Safe, idempotent migration script to upgrade legacy v1 / unversioned MongoDB
resumes documents to Schema 2.0 and populate the 'candidates' collection.

Usage:
    # Dry-run audit (does not mutate MongoDB)
    python scripts/migrate_v1_to_v2.py --dry-run

    # Execute migration
    python scripts/migrate_v1_to_v2.py

    # Custom batch size and connection URI
    python scripts/migrate_v1_to_v2.py --batch-size 50 --uri "mongodb://localhost:27017"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from bson import ObjectId

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.candidate_resolver import (
    build_candidate_from_resume,
    generate_candidate_id,
    merge_resume_into_candidate,
)
from src.database import MongoDBClient
from src.domain_models import Candidate
from src.schemas import CURRENT_SCHEMA_VERSION

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("migration")


def run_migration(
    client: MongoDBClient,
    dry_run: bool = True,
    batch_size: int = 100,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Executes or simulates the migration from v1/unversioned documents to Schema 2.0
    and populates the candidates collection.

    Args:
        client: MongoDBClient instance.
        dry_run: When True, performs calculations and reporting with zero DB writes.
        batch_size: Chunk size for querying and processing documents.
        verbose: Print per-document details.

    Returns:
        Summary dictionary with counts of scanned, upgraded, and candidate records.
    """
    resumes_coll = client.collection
    candidates_coll = client.candidates_collection

    total_resumes = resumes_coll.count_documents({})
    logger.info("Found %d total resume documents in '%s'", total_resumes, client.collection_name)

    stats: Dict[str, Any] = {
        "total_scanned": 0,
        "already_v2": 0,
        "upgraded_to_v2": 0,
        "candidates_created": 0,
        "candidates_updated": 0,
        "errors": [],
        "dry_run": dry_run,
    }

    if total_resumes == 0:
        logger.info("Collection is empty. Nothing to migrate.")
        return stats

    cursor = resumes_coll.find().batch_size(batch_size)
    candidate_memory_store: Dict[str, Candidate] = {}
    resumes_to_update: List[Dict[str, Any]] = []

    for doc in cursor:
        stats["total_scanned"] += 1
        raw_id = doc.get("_id")
        doc_id = str(raw_id) if raw_id else f"unknown_{stats['total_scanned']}"

        try:
            metadata = doc.get("metadata", {})
            schema_ver = metadata.get("schema_version") if isinstance(metadata, dict) else None

            is_already_v2 = (schema_ver == CURRENT_SCHEMA_VERSION)
            if is_already_v2:
                stats["already_v2"] += 1
                clean_dict = {k: v for k, v in doc.items() if k != "_id"}
            else:
                # Upgrade legacy/unversioned document to Schema 2.0
                canonical = LegacyResumeAdapter.to_canonical(doc)
                legacy_upgraded = LegacyResumeAdapter.to_legacy(canonical)
                clean_dict = json.loads(legacy_upgraded.model_dump_json())
                clean_dict["metadata"]["schema_version"] = CURRENT_SCHEMA_VERSION
                resumes_to_update.append({
                    "_id": raw_id,
                    "updated_doc": clean_dict,
                })
                stats["upgraded_to_v2"] += 1

            # Candidate Aggregation
            cand_id = generate_candidate_id(clean_dict)
            if cand_id in candidate_memory_store:
                merged = merge_resume_into_candidate(
                    candidate_memory_store[cand_id],
                    clean_dict,
                    doc_id,
                )
                candidate_memory_store[cand_id] = merged
            else:
                existing_in_db = None
                if not dry_run:
                    existing_in_db = candidates_coll.find_one({"candidate_id": cand_id})

                if existing_in_db:
                    merged = merge_resume_into_candidate(
                        existing_in_db,
                        clean_dict,
                        doc_id,
                    )
                    candidate_memory_store[cand_id] = merged
                    stats["candidates_updated"] += 1
                else:
                    new_cand = build_candidate_from_resume(clean_dict, doc_id)
                    candidate_memory_store[cand_id] = new_cand
                    stats["candidates_created"] += 1

            if verbose:
                logger.info(
                    "Doc %s: candidate=%s, upgraded=%s",
                    doc_id,
                    cand_id,
                    not is_already_v2,
                )

        except Exception as exc:
            logger.error("Failed to process document %s: %s", doc_id, exc)
            stats["errors"].append({"doc_id": doc_id, "error": str(exc)})

    # Persistence Phase (skipped if dry_run)
    if not dry_run:
        logger.info("Executing database writes for %d upgraded resumes...", len(resumes_to_update))
        for item in resumes_to_update:
            resumes_coll.update_one(
                {"_id": item["_id"]},
                {"$set": item["updated_doc"]},
            )

        logger.info("Upserting %d candidate records...", len(candidate_memory_store))
        for cand_id, cand in candidate_memory_store.items():
            cand_doc = json.loads(cand.model_dump_json())
            candidates_coll.update_one(
                {"candidate_id": cand_id},
                {"$set": cand_doc},
                upsert=True,
            )

        client.ensure_candidate_indexes()
        logger.info("Migration completed and indexes verified.")
    else:
        logger.info("[DRY-RUN] No database modifications were performed.")

    return stats


def print_summary_report(stats: Dict[str, Any]) -> None:
    """Prints a structured summary of the migration results."""
    mode_str = "DRY-RUN SIMULATION" if stats["dry_run"] else "APPLIED MIGRATION"
    print("\n" + "=" * 55)
    print(f"       SCHEMA 2.0 & CANDIDATES MIGRATION REPORT ({mode_str})")
    print("=" * 55)
    print(f"  Total Resumes Scanned:         {stats['total_scanned']}")
    print(f"  Already Schema 2.0:            {stats['already_v2']}")
    print(f"  Resumes Upgraded to 2.0:       {stats['upgraded_to_v2']}")
    print(f"  Candidates Created:            {stats['candidates_created']}")
    print(f"  Candidates Updated:            {stats['candidates_updated']}")
    print(f"  Errors Encountered:            {len(stats['errors'])}")
    print("=" * 55)
    if stats["errors"]:
        print("\nErrors:")
        for err in stats["errors"]:
            print(f"  - Document {err['doc_id']}: {err['error']}")
    if stats["dry_run"]:
        print("  NOTE: Run without --dry-run to commit these changes to MongoDB.")
    print("=" * 55 + "\n")


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Migrate MongoDB resumes to Schema 2.0 and build Candidates collection."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Simulate migration without modifying MongoDB (default: False)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=100,
        help="Batch size for reading records (default: 100)",
    )
    parser.add_argument(
        "--uri",
        type=str,
        default=None,
        help="MongoDB connection URI override",
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="Database name override",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose per-document logging",
    )

    args = parser.parse_args()

    client = MongoDBClient(uri=args.uri, db_name=args.db)
    if not client.ping():
        logger.error("Could not connect to MongoDB. Please check your URI or .env credentials.")
        sys.exit(1)

    stats = run_migration(
        client=client,
        dry_run=args.dry_run,
        batch_size=args.batch_size,
        verbose=args.verbose,
    )
    print_summary_report(stats)
