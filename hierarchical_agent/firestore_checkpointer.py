"""
Firestore-backed LangGraph Checkpointer.

Replaces the local AsyncSqliteSaver with a Cloud Firestore checkpointer
so that conversation state survives container restarts and scales across
multiple Agent Engine instances.

Collections used:
  langgraph_checkpoints/{thread_id}/checkpoints/{checkpoint_id}
  langgraph_checkpoints/{thread_id}/writes/{task_id}

Usage:
    from hierarchical_agent.firestore_checkpointer import get_firestore_checkpointer
    checkpointer = get_firestore_checkpointer()
    app = graph_builder.compile(checkpointer=checkpointer)
"""

import os
import json
import asyncio
import logging
from typing import Any, AsyncIterator, Dict, Iterator, List, Optional, Sequence, Tuple

from google.cloud import firestore
from google.cloud.firestore_v1.async_client import AsyncClient

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    get_checkpoint_id,
)

logger = logging.getLogger(__name__)

GCP_PROJECT = os.environ.get("GCP_PROJECT", "curemate-490816")
COLLECTION_ROOT = "langgraph_checkpoints"


def _encode(obj: Any) -> str:
    """Serialize a checkpoint or metadata object to JSON string."""
    return json.dumps(obj, default=str)


def _decode(raw: str) -> Any:
    """Deserialize a JSON string back to a Python object."""
    return json.loads(raw)


class FirestoreCheckpointSaver(BaseCheckpointSaver):
    """
    Async Firestore checkpointer for LangGraph.

    Stores checkpoint state in:
        {COLLECTION_ROOT}/{thread_id}/checkpoints/{checkpoint_id}

    Stores pending writes in:
        {COLLECTION_ROOT}/{thread_id}/writes/{task_id}_{idx}
    """

    def __init__(self, db: AsyncClient):
        super().__init__()
        self.db = db

    def _thread_ref(self, thread_id: str):
        return self.db.collection(COLLECTION_ROOT).document(thread_id)

    def _checkpoint_ref(self, thread_id: str, checkpoint_id: str):
        return self._thread_ref(thread_id).collection("checkpoints").document(checkpoint_id)

    def _writes_ref(self, thread_id: str, key: str):
        return self._thread_ref(thread_id).collection("writes").document(key)

    # ── READ ─────────────────────────────────────────────────────────────────

    async def aget_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        """Retrieve the latest (or specific) checkpoint for a thread."""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = get_checkpoint_id(config)

        checkpoints_col = self._thread_ref(thread_id).collection("checkpoints")

        try:
            if checkpoint_id:
                doc = await self._checkpoint_ref(thread_id, checkpoint_id).get()
                if not doc.exists:
                    return None
                docs = [doc]
            else:
                # Get the most recent checkpoint
                query = checkpoints_col.order_by(
                    "checkpoint_id", direction=firestore.Query.DESCENDING
                ).limit(1)
                docs = [d async for d in query.stream()]
                if not docs:
                    return None

            doc_data = docs[0].to_dict()
            checkpoint: Checkpoint = _decode(doc_data["checkpoint"])
            metadata: CheckpointMetadata = _decode(doc_data["metadata"])
            config_used = {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_id": doc_data["checkpoint_id"],
                }
            }

            # Load pending writes
            writes_col = self._thread_ref(thread_id).collection("writes")
            write_docs = [d async for d in writes_col.stream()]
            pending_writes = []
            for wd in write_docs:
                w = wd.to_dict()
                if w.get("checkpoint_id") == doc_data["checkpoint_id"]:
                    pending_writes.append(
                        (w["task_id"], w["channel"], _decode(w["value"]))
                    )

            return CheckpointTuple(
                config=config_used,
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=None,
                pending_writes=pending_writes,
            )
        except Exception as e:
            logger.error(f"[FirestoreCheckpointer] aget_tuple error: {e}")
            return None

    async def alist(
        self,
        config: Optional[RunnableConfig],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[RunnableConfig] = None,
        limit: Optional[int] = None,
    ) -> AsyncIterator[CheckpointTuple]:
        """List checkpoints for a thread (most recent first)."""
        thread_id = config["configurable"]["thread_id"] if config else None
        if not thread_id:
            return

        checkpoints_col = self._thread_ref(thread_id).collection("checkpoints")
        query = checkpoints_col.order_by(
            "checkpoint_id", direction=firestore.Query.DESCENDING
        )
        if limit:
            query = query.limit(limit)

        try:
            async for doc in query.stream():
                data = doc.to_dict()
                checkpoint: Checkpoint = _decode(data["checkpoint"])
                metadata: CheckpointMetadata = _decode(data["metadata"])
                cfg = {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_id": data["checkpoint_id"],
                    }
                }
                yield CheckpointTuple(
                    config=cfg,
                    checkpoint=checkpoint,
                    metadata=metadata,
                    parent_config=None,
                    pending_writes=[],
                )
        except Exception as e:
            logger.error(f"[FirestoreCheckpointer] alist error: {e}")

    # ── WRITE ─────────────────────────────────────────────────────────────────

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: Any,
    ) -> RunnableConfig:
        """Persist a checkpoint to Firestore."""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = checkpoint["id"]

        try:
            await self._checkpoint_ref(thread_id, checkpoint_id).set({
                "checkpoint_id": checkpoint_id,
                "thread_id":     thread_id,
                "checkpoint":    _encode(checkpoint),
                "metadata":      _encode(metadata),
            })
            logger.debug(f"[FirestoreCheckpointer] Saved checkpoint {checkpoint_id} for thread {thread_id}")
        except Exception as e:
            logger.error(f"[FirestoreCheckpointer] aput error: {e}")

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_id": checkpoint_id,
            }
        }

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
    ) -> None:
        """Persist pending writes (partial node outputs) to Firestore."""
        thread_id = config["configurable"]["thread_id"]
        checkpoint_id = get_checkpoint_id(config) or "pending"

        try:
            for idx, (channel, value) in enumerate(writes):
                key = f"{task_id}_{idx}"
                await self._writes_ref(thread_id, key).set({
                    "checkpoint_id": checkpoint_id,
                    "task_id":       task_id,
                    "channel":       channel,
                    "value":         _encode(value),
                })
        except Exception as e:
            logger.error(f"[FirestoreCheckpointer] aput_writes error: {e}")

    # ── Sync stubs (required by ABC, but we only use async) ──────────────────

    def get_tuple(self, config: RunnableConfig) -> Optional[CheckpointTuple]:
        raise NotImplementedError("Use async methods with FirestoreCheckpointSaver")

    def list(self, config, **kwargs) -> Iterator[CheckpointTuple]:
        raise NotImplementedError("Use async methods with FirestoreCheckpointSaver")

    def put(self, config, checkpoint, metadata, new_versions) -> RunnableConfig:
        raise NotImplementedError("Use async methods with FirestoreCheckpointSaver")

    def put_writes(self, config, writes, task_id) -> None:
        raise NotImplementedError("Use async methods with FirestoreCheckpointSaver")


# ── Singleton factory ─────────────────────────────────────────────────────────
_firestore_checkpointer: Optional[FirestoreCheckpointSaver] = None


def get_firestore_checkpointer() -> FirestoreCheckpointSaver:
    """
    Returns a singleton FirestoreCheckpointSaver.
    Uses Application Default Credentials (ADC) — works seamlessly on Agent Engine
    and locally when `gcloud auth application-default login` has been run.
    """
    global _firestore_checkpointer
    if _firestore_checkpointer is None:
        db = firestore.AsyncClient(project=GCP_PROJECT)
        _firestore_checkpointer = FirestoreCheckpointSaver(db)
        logger.info(f"[FirestoreCheckpointer] Initialized for project '{GCP_PROJECT}' (collection: '{COLLECTION_ROOT}')")
    return _firestore_checkpointer
