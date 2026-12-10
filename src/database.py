"""
src/database.py
MongoDB client and repository for storing parsed resume documents adhering to ResumeOutput schema.
Provides dual read adapters (legacy ResumeOutput and rich CanonicalResume).

Flow Role:
    ui/streamlit_app.py or CLI -> MongoDBClient.upload_resume(ResumeOutput)
      1. Runs 4-layer validate_resume() gate before writing
      2. Upserts validated ResumeOutput document by metadata.file_hash into `resumes`
      3. Optionally syncs master `candidates` profile via candidate_resolver
      4. Read APIs return dicts, ResumeOutput (legacy), or CanonicalResume (via adapter).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Union
from bson import ObjectId
from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.database import Database
from pymongo.errors import ConnectionFailure, DuplicateKeyError, PyMongoError

from src.adapters.legacy_resume_adapter import LegacyResumeAdapter
from src.domain_models import CanonicalResume
from src.schemas import CURRENT_SCHEMA_VERSION, ResumeOutput
from src.validation.resume_validator import validate_resume

logger = logging.getLogger(__name__)

# =========================================================================
# SECTION 1: Connection Configuration & Resume Validation/Persistence
# =========================================================================
DEFAULT_DB_NAME = "resume_parser_db"
DEFAULT_COLLECTION_NAME = "resumes"
DEFAULT_CANDIDATES_COLLECTION_NAME = "candidates"


def _ensure_schema_version(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures metadata has schema_version set to CURRENT_SCHEMA_VERSION before persisting."""
    if "metadata" not in doc or not isinstance(doc["metadata"], dict):
        doc["metadata"] = {}
    if not doc["metadata"].get("schema_version"):
        doc["metadata"]["schema_version"] = CURRENT_SCHEMA_VERSION
    return doc


class MongoDBClient:
    """
    MongoDB manager for managing connection lifecycle and operations
    for validated resume data conforming to ResumeOutput schema.
    """

    def __init__(
        self,
        uri: Optional[str] = None,
        db_name: Optional[str] = None,
        collection_name: Optional[str] = None,
        candidates_collection_name: Optional[str] = None,
    ) -> None:
        self.uri = uri or os.getenv("MONGODB_URI", "")
        self.db_name = db_name or os.getenv("MONGODB_DB_NAME", DEFAULT_DB_NAME)
        self.collection_name = collection_name or os.getenv(
            "MONGODB_COLLECTION_NAME", DEFAULT_COLLECTION_NAME
        )
        self.candidates_collection_name = candidates_collection_name or os.getenv(
            "MONGODB_CANDIDATES_COLLECTION", DEFAULT_CANDIDATES_COLLECTION_NAME
        )
        self._client: Optional[MongoClient] = None

    @property
    def client(self) -> MongoClient:
        """Lazy initialization of MongoClient."""
        if self._client is None:
            if not self.uri:
                raise ValueError("MONGODB_URI is not set.")
            self._client = MongoClient(
                self.uri,
                serverSelectionTimeoutMS=5000,
                connectTimeoutMS=5000,
            )
        return self._client

    @property
    def db(self) -> Database:
        return self.client[self.db_name]

    @property
    def collection(self) -> Collection:
        return self.db[self.collection_name]

    @property
    def candidates_collection(self) -> Collection:
        return self.db[self.candidates_collection_name]

    def ping(self) -> bool:
        """Check if connection to MongoDB is alive and responsive."""
        if not self.uri:
            return False
        try:
            self.client.admin.command("ping")
            return True
        except (ConnectionFailure, PyMongoError, Exception) as err:
            logger.warning("MongoDB ping failed: %s", type(err).__name__)
            return False

    def ensure_indexes(self, include_candidates: bool = False) -> None:
        """Ensure useful search and uniqueness indexes on the resumes collection."""
        try:
            self.collection.create_index("metadata.file_hash")
            self.collection.create_index("profile.email")
            self.collection.create_index("metadata.created_at")
        except PyMongoError as err:
            logger.warning("Failed to create indexes: %s", type(err).__name__)

        if include_candidates:
            self.ensure_candidate_indexes()

    def ensure_candidate_indexes(self) -> None:
        """Ensure useful search and uniqueness indexes on the candidates collection."""
        try:
            self.candidates_collection.create_index("candidate_id", unique=True)
            self.candidates_collection.create_index("primary_profile.contact.email")
            self.candidates_collection.create_index("aggregated_skills")
            self.candidates_collection.create_index("file_hashes")
            self.candidates_collection.create_index("resume_ids")
            self.candidates_collection.create_index("updated_at")
        except PyMongoError as err:
            logger.warning("Failed to create candidate indexes: %s", type(err).__name__)

    def upload_resume(
        self,
        resume_data: Union[ResumeOutput, Dict[str, Any]],
        upsert_by_hash: bool = True,
        sync_candidate: bool = False,
        reject_invalid: bool = True,
    ) -> Dict[str, Any]:
        """
        Runs 4-layer validation (structural, field-level, semantic, and provenance/post-AI)
        on resume_data before persisting to MongoDB. Invalid schemas raise ValidationError;
        invalid domain records are either rejected or flagged 'needs_review' without
        polluting validated candidate master profiles.
        """
        # Step 1: Layer 1 Structural validation against ResumeOutput schema
        if isinstance(resume_data, ResumeOutput):
            validated_model = resume_data
            raw_for_check: Any = resume_data
        elif isinstance(resume_data, dict):
            data_copy = {k: v for k, v in resume_data.items() if k != "_id"}
            validated_model = ResumeOutput.model_validate(data_copy)
            raw_for_check = resume_data
        else:
            raise TypeError(
                f"Expected ResumeOutput or dict, got {type(resume_data).__name__}"
            )

        # Step 2: Run Layers 1-4 Multi-Layer Validation (includes post-AI checks if AI ran)
        val_report = validate_resume(raw_for_check)
        if not val_report.is_valid and reject_invalid:
            err_msgs = "; ".join(
                f"{iss.field_path}: {iss.message}"
                for iss in val_report.issues
                if iss.severity == "error"
            )
            raise ValueError(f"Resume failed domain/semantic validation: {err_msgs}")

        # Convert to strict JSON-compatible dictionary (handles datetime / urls cleanly)
        doc: Dict[str, Any] = json.loads(validated_model.model_dump_json())
        # Strip generic description fields from newly persisted MongoDB documents
        for proj_item in doc.get("projects") or []:
            if isinstance(proj_item, dict):
                proj_item.pop("description", None)
        for exp_item in doc.get("experience") or []:
            if isinstance(exp_item, dict):
                exp_item.pop("description", None)
        for ach_item in doc.get("achievement_details") or []:
            if isinstance(ach_item, dict):
                ach_item.pop("description", None)
        doc["uploaded_at"] = datetime.now(timezone.utc).isoformat()
        doc = _ensure_schema_version(doc)

        # Record validation status, semantic report & unresolved fields in metadata
        meta = doc.setdefault("metadata", {})
        meta["validation_status"] = val_report.status
        meta["semantic_validation_report"] = val_report.semantic_validation_report
        meta["confidence_breakdown"] = val_report.confidence_breakdown
        meta["validation_summary"] = {
            "is_valid": val_report.is_valid,
            "status": val_report.status,
            "issue_count": len(val_report.issues),
            "unresolved_fields": val_report.unresolved_fields,
            "issues": [i.model_dump() for i in val_report.issues[:25]],
        }
        if not val_report.is_valid or val_report.status == "needs_review":
            meta["status"] = "needs_review"

        file_hash = meta.get("file_hash")

        # Step 3: Upload or Upsert to MongoDB with DuplicateKey race protection
        if upsert_by_hash and file_hash:
            try:
                result = self.collection.update_one(
                    {"metadata.file_hash": file_hash},
                    {"$set": doc},
                    upsert=True,
                )
            except DuplicateKeyError:
                result = self.collection.update_one(
                    {"metadata.file_hash": file_hash},
                    {"$set": doc},
                    upsert=False,
                )
            if getattr(result, "upserted_id", None):
                doc_id = str(result.upserted_id)
                action = "inserted"
            else:
                existing_doc = self.collection.find_one({"metadata.file_hash": file_hash})
                doc_id = str(existing_doc["_id"]) if existing_doc else "unknown"
                action = "updated"
        else:
            insert_res = self.collection.insert_one(doc)
            doc_id = str(insert_res.inserted_id)
            action = "inserted"

        # Step 4: Synchronize Candidate Record only if record passed critical validation
        candidate_id: Optional[str] = None
        if sync_candidate and doc_id and val_report.is_valid:
            try:
                cand_info = self.upsert_candidate_from_resume(doc, doc_id)
                candidate_id = cand_info.get("candidate_id")
            except Exception as exc:
                logger.warning("Failed to sync candidate for resume %s: %s", doc_id, exc)

        return {
            "success": True,
            "document_id": doc_id,
            "candidate_id": candidate_id,
            "action": action,
            "validation_status": val_report.status,
            "file_name": meta.get("file_name", ""),
            "file_hash": file_hash,
            "candidate_name": doc.get("profile", {}).get("full_name"),
            "candidate_email": doc.get("profile", {}).get("email"),
        }

    def _find_raw_doc(self, document_id_or_hash: str) -> Optional[Dict[str, Any]]:
        """Helper to find raw document by either MongoDB ObjectId string or file_hash."""
        if not document_id_or_hash or not isinstance(document_id_or_hash, str):
            return None

        # 1. Try finding by ObjectId if valid 24-char hex string
        try:
            if ObjectId.is_valid(document_id_or_hash):
                doc = self.collection.find_one({"_id": ObjectId(document_id_or_hash)})
                if doc:
                    return doc
        except Exception:
            pass

        # 2. Try finding by metadata.file_hash
        try:
            doc = self.collection.find_one({"metadata.file_hash": document_id_or_hash})
            if doc:
                return doc
        except Exception:
            pass

        return None

    # =========================================================================
    # SECTION 2: Resume Retrieval & Dual-Schema Read Adapters
    # =========================================================================
    def get_resume(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a single resume dictionary by its MongoDB ObjectId string."""
        try:
            doc = self.collection.find_one({"_id": ObjectId(document_id)})
            if doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as e:
            logger.error("Error retrieving document: %s", type(e).__name__)
            return None

    def get_resume_by_hash(self, file_hash: str) -> Optional[Dict[str, Any]]:
        """Fetch a resume dictionary by metadata.file_hash."""
        doc = self.collection.find_one({"metadata.file_hash": file_hash})
        if doc:
            doc["_id"] = str(doc["_id"])
        return doc

    def get_legacy_resume(self, document_id_or_hash: str) -> Optional[ResumeOutput]:
        """
        Retrieves a stored resume and returns its legacy ResumeOutput model representation.
        Handles documents with or without schema_version seamlessly.
        """
        try:
            raw_doc = self._find_raw_doc(document_id_or_hash)
            if not raw_doc:
                return None
            clean_dict = {k: v for k, v in raw_doc.items() if k != "_id"}
            return ResumeOutput.model_validate(clean_dict)
        except Exception as err:
            logger.error("Failed to load legacy resume: %s", type(err).__name__)
            return None

    def get_canonical_resume(self, document_id_or_hash: str) -> Optional[CanonicalResume]:
        """
        Retrieves a stored resume and converts it to the rich CanonicalResume domain model
        using LegacyResumeAdapter.
        """
        try:
            raw_doc = self._find_raw_doc(document_id_or_hash)
            if not raw_doc:
                return None
            clean_dict = {k: v for k, v in raw_doc.items() if k != "_id"}
            return LegacyResumeAdapter.to_canonical(clean_dict)
        except Exception as err:
            logger.error("Failed to load canonical resume: %s", type(err).__name__)
            return None

    def list_resumes(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent resumes from the collection."""
        cursor = self.collection.find().sort("_id", -1).limit(limit)
        results = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            results.append(doc)
        return results

    def count_resumes(self) -> int:
        """Count total resumes stored in the collection."""
        return self.collection.count_documents({})

    def delete_resume(self, document_id: str) -> bool:
        """Delete a resume by its MongoDB ObjectId."""
        try:
            res = self.collection.delete_one({"_id": ObjectId(document_id)})
            return res.deleted_count > 0
        except Exception as e:
            logger.error("Error deleting document: %s", type(e).__name__)
            return False

    def delete_resume_by_hash(self, file_hash: str) -> bool:
        """Delete a resume by its metadata.file_hash."""
        res = self.collection.delete_one({"metadata.file_hash": file_hash})
        return res.deleted_count > 0

    def get_candidate(self, candidate_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a candidate record by its deterministic candidate_id."""
        try:
            doc = self.candidates_collection.find_one({"candidate_id": candidate_id})
            if doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as err:
            logger.error("Error retrieving candidate %s: %s", candidate_id, type(err).__name__)
            return None

    def get_candidate_by_email(self, email: str) -> Optional[Dict[str, Any]]:
        """Fetch candidate by primary profile email (case-insensitive)."""
        if not email or not isinstance(email, str):
            return None
        norm_email = email.strip().lower()
        try:
            doc = self.candidates_collection.find_one({
                "$or": [
                    {"primary_profile.contact.email": norm_email},
                    {"primary_profile.email": norm_email},
                ]
            })
            if doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as err:
            logger.error("Error retrieving candidate by email: %s", type(err).__name__)
            return None

    def get_candidate_by_resume_id(self, resume_id: str) -> Optional[Dict[str, Any]]:
        """Fetch candidate associated with a given resume document ID."""
        if not resume_id:
            return None
        try:
            doc = self.candidates_collection.find_one({"resume_ids": str(resume_id)})
            if doc:
                doc["_id"] = str(doc["_id"])
            return doc
        except Exception as err:
            logger.error("Error retrieving candidate by resume ID: %s", type(err).__name__)
            return None

    def upsert_candidate_from_resume(
        self,
        resume_data: Union[ResumeOutput, Dict[str, Any]],
        resume_id: str,
    ) -> Dict[str, Any]:
        """
        Deterministically resolves candidate identity from resume data,
        merges with any existing candidate document in MongoDB, and upserts
        to the candidates collection.
        """
        from src.candidate_resolver import (
            build_candidate_from_resume,
            generate_candidate_id,
            merge_resume_into_candidate,
        )

        cand_id = generate_candidate_id(resume_data)
        existing = self.candidates_collection.find_one({"candidate_id": cand_id})

        if existing:
            updated_cand = merge_resume_into_candidate(existing, resume_data, resume_id)
        else:
            # Also check if an existing candidate shares the same email
            email = None
            if isinstance(resume_data, dict):
                email = resume_data.get("profile", {}).get("email")
                if not email and isinstance(resume_data.get("profile", {}).get("contact"), dict):
                    email = resume_data["profile"]["contact"].get("email")
            elif hasattr(resume_data, "profile"):
                email = getattr(resume_data.profile, "email", None)
                if not email and hasattr(resume_data.profile, "contact"):
                    email = getattr(resume_data.profile.contact, "email", None)

            existing_by_email = self.get_candidate_by_email(str(email)) if email else None
            if existing_by_email:
                updated_cand = merge_resume_into_candidate(existing_by_email, resume_data, resume_id)
                cand_id = updated_cand.candidate_id
            else:
                updated_cand = build_candidate_from_resume(resume_data, resume_id)

        cand_doc = json.loads(updated_cand.model_dump_json())

        try:
            res = self.candidates_collection.update_one(
                {"candidate_id": cand_id},
                {"$set": cand_doc},
                upsert=True,
            )
        except DuplicateKeyError:
            # Handle concurrent candidate creation race by re-merging against committed doc
            committed = self.candidates_collection.find_one({"candidate_id": cand_id})
            if committed:
                updated_cand = merge_resume_into_candidate(committed, resume_data, resume_id)
                cand_doc = json.loads(updated_cand.model_dump_json())
            res = self.candidates_collection.update_one(
                {"candidate_id": cand_id},
                {"$set": cand_doc},
                upsert=False,
            )

        action = "inserted" if getattr(res, "upserted_id", None) else "updated"
        return {
            "candidate_id": cand_id,
            "action": action,
            "resume_ids": cand_doc.get("resume_ids", []),
            "aggregated_skills_count": len(cand_doc.get("aggregated_skills", [])),
        }

    def list_candidates(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Retrieve recent candidates from the collection."""
        cursor = self.candidates_collection.find().sort("updated_at", -1).limit(limit)
        results = []
        for doc in cursor:
            doc["_id"] = str(doc["_id"])
            results.append(doc)
        return results

    def count_candidates(self) -> int:
        """Count total candidates stored in the collection."""
        return self.candidates_collection.count_documents({})

    def delete_candidate(self, candidate_id: str) -> bool:
        """Delete a candidate record by its candidate_id."""
        res = self.candidates_collection.delete_one({"candidate_id": candidate_id})
        return res.deleted_count > 0

    def close(self) -> None:
        """Close MongoDB connection pool."""
        if self._client:
            self._client.close()
            self._client = None


_global_client: Optional[MongoDBClient] = None


def get_mongodb_client() -> MongoDBClient:
    """Singleton getter for MongoDBClient."""
    global _global_client
    if _global_client is None:
        _global_client = MongoDBClient()
    return _global_client


def upload_resume_data(
    resume_data: Union[ResumeOutput, Dict[str, Any]],
    upsert_by_hash: bool = True,
    sync_candidate: bool = False,
) -> Dict[str, Any]:
    """Helper function to upload or update a resume in MongoDB directly."""
    client = get_mongodb_client()
    return client.upload_resume(
        resume_data,
        upsert_by_hash=upsert_by_hash,
        sync_candidate=sync_candidate,
    )


if __name__ == "__main__":
    from dotenv import load_dotenv

    load_dotenv()

    parser = argparse.ArgumentParser(description="MongoDB Resume & Candidate Manager CLI")
    parser.add_argument("--status", action="store_true", help="Check MongoDB connection status")
    parser.add_argument("--list", action="store_true", help="List stored resumes")
    parser.add_argument("--list-candidates", action="store_true", help="List stored candidates")
    parser.add_argument("--count", action="store_true", help="Count total resumes and candidates in database")
    parser.add_argument("--file", type=str, help="Upload a parsed JSON resume file into MongoDB")

    args = parser.parse_args()

    client = MongoDBClient()

    if args.status or len(sys.argv) == 1:
        is_ok = client.ping()
        print(f"MongoDB Ping: {'Connected (OK)' if is_ok else 'Failed'}")
        if is_ok:
            print(f"Database: {client.db_name}")
            print(f"Resumes Collection: {client.collection_name} ({client.count_resumes()} resumes)")
            print(f"Candidates Collection: {client.candidates_collection_name} ({client.count_candidates()} candidates)")

    if args.count:
        print(f"Total resumes: {client.count_resumes()}")
        print(f"Total candidates: {client.count_candidates()}")

    if args.list:
        resumes = client.list_resumes(limit=10)
        print(f"\nFound {len(resumes)} recent resume(s):")
        for idx, r in enumerate(resumes, 1):
            name = r.get("profile", {}).get("full_name") or "Unnamed"
            email = r.get("profile", {}).get("email") or "No email"
            fname = r.get("metadata", {}).get("file_name") or "N/A"
            s_ver = r.get("metadata", {}).get("schema_version", "1.0")
            print(f"  {idx}. ID: {r['_id']} | Name: {name} | Email: {email} | File: {fname} | Schema: {s_ver}")

    if args.list_candidates:
        candidates = client.list_candidates(limit=10)
        print(f"\nFound {len(candidates)} recent candidate(s):")
        for idx, c in enumerate(candidates, 1):
            cid = c.get("candidate_id")
            name = c.get("primary_profile", {}).get("full_name") or "Unnamed"
            email = (
                c.get("primary_profile", {}).get("contact", {}).get("email")
                or c.get("primary_profile", {}).get("email")
                or "No email"
            )
            skills = ", ".join(c.get("aggregated_skills", [])[:5])
            r_count = len(c.get("resume_ids", []))
            print(f"  {idx}. CID: {cid} | Name: {name} | Email: {email} | Resumes: {r_count} | Skills: {skills}")

    if args.file:
        with open(args.file, "r", encoding="utf-8") as f:
            data = json.load(f)
        result = client.upload_resume(data, sync_candidate=True)
        print(f"Uploaded successfully: {result}")
