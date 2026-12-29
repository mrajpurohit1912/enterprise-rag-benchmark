"""
Enterprise Migration Script: SQLite Embedded to Standalone Qdrant Server.

Streams pre-computed dense & sparse vectors and payloads directly from
data/qdrant_db/.../storage.sqlite into a high-performance local Qdrant server daemon.

Zero model re-inference, bounded memory footprint (O(batch_size)),
and live migration telemetry.
"""
import argparse
import os
import pickle
import resource
import sqlite3
import sys
import time
from typing import List

from qdrant_client import QdrantClient
from qdrant_client.http import models


def get_current_rss_mb() -> float:
    """Returns current process Resident Set Size (RAM) in Megabytes."""
    rusage = resource.getrusage(resource.RUSAGE_SELF)
    # On Linux, ru_maxrss is in Kilobytes
    return rusage.ru_maxrss / 1024.0


def ensure_collection(
    client: QdrantClient,
    collection_name: str,
    vector_size: int = 384,
    recreate: bool = False,
) -> None:
    """
    Ensures the target collection exists on the Qdrant server with on-disk HNSW,
    dense cosine index, and sparse BM25 index.
    """
    exists = client.collection_exists(collection_name)

    if exists and recreate:
        print(f"[*] Recreate flag set: Deleting existing collection '{collection_name}'...")
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        print(f"[*] Creating target collection '{collection_name}' with on-disk optimization...")
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                    on_disk=True,
                )
            },
            hnsw_config=models.HnswConfigDiff(
                on_disk=True,
            ),
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    index=models.SparseIndexParams(on_disk=True),
                )
            },
            on_disk_payload=True,
        )
        print(f"[+] Collection '{collection_name}' created successfully.")
    else:
        print(f"[*] Collection '{collection_name}' already exists. Resuming migration...")


def migrate(
    sqlite_path: str,
    qdrant_url: str,
    collection_name: str,
    batch_size: int = 1000,
    recreate: bool = False,
) -> None:
    """
    Streams points from SQLite to Qdrant server in micro-batches.
    """
    if not os.path.exists(sqlite_path):
        print(f"[!] Error: SQLite file not found at '{sqlite_path}'.", file=sys.stderr)
        sys.exit(1)

    print("=" * 70)
    print("      ENTERPRISE QDRANT VECTOR MIGRATION UTILITY")
    print("=" * 70)
    print(f" Source SQLite DB:    {sqlite_path}")
    print(f" Target Qdrant URL:   {qdrant_url}")
    print(f" Target Collection:   {collection_name}")
    print(f" Batch Size:          {batch_size:,} points")
    print("=" * 70)

    # 1. Connect to Qdrant server
    client = QdrantClient(url=qdrant_url, check_compatibility=False)
    ensure_collection(client, collection_name=collection_name, recreate=recreate)

    # 2. Inspect SQLite Source
    print(f"[*] Connecting to SQLite source at '{sqlite_path}'...")
    conn = sqlite3.connect(sqlite_path)
    cur = conn.cursor()

    total_points = cur.execute("SELECT COUNT(*) FROM points").fetchone()[0]
    print(f"[+] Found {total_points:,} pre-computed points in SQLite.")

    # 3. Stream in Batches
    print(f"[*] Starting migration stream (zero model re-inference)...")
    cur.execute("SELECT point FROM points")

    migrated_count = 0
    start_time = time.perf_counter()
    last_log_time = start_time

    while True:
        rows = cur.fetchmany(batch_size)
        if not rows:
            break

        points_batch: List[models.PointStruct] = [pickle.loads(r[0]) for r in rows]

        # Upsert batch into Qdrant server (wait=False for maximum ingestion pipeline speed)
        client.upsert(
            collection_name=collection_name,
            points=points_batch,
            wait=False,
        )

        migrated_count += len(points_batch)
        now = time.perf_counter()

        # Telemetry updates every 1.5 seconds or on final batch
        if now - last_log_time >= 1.5 or migrated_count == total_points:
            elapsed = now - start_time
            rate = migrated_count / elapsed if elapsed > 0 else 0.0
            pct = (migrated_count / total_points) * 100.0
            remaining = total_points - migrated_count
            eta_sec = remaining / rate if rate > 0 else 0.0
            ram_mb = get_current_rss_mb()

            print(
                f"[*] [{pct:5.1f}%] Migrated: {migrated_count:,} / {total_points:,} | "
                f"Rate: {rate:6.1f} pts/sec | ETA: {eta_sec:4.0f}s | RAM: {ram_mb:5.1f} MB",
                flush=True,
            )
            last_log_time = now

    total_time = time.perf_counter() - start_time
    conn.close()

    print("\n" + "=" * 70)
    print("                 MIGRATION COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f" Total Points Migrated: {migrated_count:,}")
    print(f" Total Elapsed Time:    {total_time:.2f} seconds ({total_time / 60.0:.2f} minutes)")
    print(f" Average Throughput:    {migrated_count / total_time:.1f} points/second")
    print(f" Final RAM Footprint:   {get_current_rss_mb():.1f} MB")

    # Verify target collection status
    info = client.get_collection(collection_name)
    print(f" Target Server Status:  Points in Qdrant = {info.points_count or info.indexed_vectors_count:,}")
    print("=" * 70 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Migrate pre-computed points from SQLite embedded Qdrant to Standalone Qdrant Server."
    )
    parser.add_argument(
        "--sqlite-path",
        type=str,
        default="data/qdrant_db/collection/enterprise_rag_chunks/storage.sqlite",
        help="Path to source storage.sqlite file",
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:6333",
        help="Target standalone Qdrant server REST URL",
    )
    parser.add_argument(
        "--collection",
        type=str,
        default="enterprise_rag_chunks",
        help="Collection name",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2000,
        help="Batch size for streaming upsert (default: 2,000)",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Drop and recreate the collection if it already exists in the server",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    migrate(
        sqlite_path=args.sqlite_path,
        qdrant_url=args.url,
        collection_name=args.collection,
        batch_size=args.batch_size,
        recreate=args.recreate,
    )
