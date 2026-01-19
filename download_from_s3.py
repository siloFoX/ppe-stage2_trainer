#!/usr/bin/env python3
"""
S3에서 Stage2 데이터셋을 다운로드하는 스크립트 (AWS EC2/SageMaker에서 실행)

Usage:
    poetry run python download_from_s3.py \
        --bucket arps-training \
        --prefix stage2/ppe_v1 \
        --output_root ./data
"""

import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

import boto3
from tqdm import tqdm


def list_s3_objects(s3_client, bucket: str, prefix: str) -> List[str]:
    """S3 prefix 아래의 모든 객체 키 목록"""
    keys = []
    paginator = s3_client.get_paginator("list_objects_v2")

    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])

    return keys


def download_file(
    s3_client, bucket: str, s3_key: str, local_path: Path, skip_existing: bool = True
) -> str:
    """
    단일 파일 다운로드

    Returns:
        "downloaded", "skipped", or "failed"
    """
    try:
        # 캐시: 이미 존재하면 스킵
        if skip_existing and local_path.exists():
            return "skipped"

        local_path.parent.mkdir(parents=True, exist_ok=True)
        s3_client.download_file(bucket, s3_key, str(local_path))
        return "downloaded"
    except Exception as e:
        print(f"Failed to download {s3_key}: {e}")
        return "failed"


def main():
    parser = argparse.ArgumentParser(description="Download Stage2 dataset from S3")
    parser.add_argument("--bucket", type=str, required=True,
                        help="S3 버킷 이름")
    parser.add_argument("--prefix", type=str, required=True,
                        help="S3 prefix (예: stage2/ppe_v1)")
    parser.add_argument("--output_root", type=str, default="./data",
                        help="로컬 저장 경로 (기본: ./data)")
    parser.add_argument("--workers", type=int, default=8,
                        help="병렬 다운로드 워커 수 (기본: 8)")
    parser.add_argument("--force", action="store_true",
                        help="기존 파일 덮어쓰기 (기본: 캐시 사용)")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    # S3 클라이언트 생성
    s3_client = boto3.client("s3")

    # S3 객체 목록 조회
    print(f"Listing objects in s3://{args.bucket}/{args.prefix}/...")
    keys = list_s3_objects(s3_client, args.bucket, args.prefix)
    print(f"Found {len(keys)} files to download")

    if len(keys) == 0:
        print("No files found. Check bucket and prefix.")
        return 1

    skip_existing = not args.force
    print(f"Cache mode: {'off (force)' if args.force else 'on (skip existing)'}")

    # 다운로드 통계
    stats = {"downloaded": 0, "skipped": 0, "failed": 0}

    # 병렬 다운로드
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for s3_key in keys:
            # S3 키에서 prefix 제거하여 로컬 경로 생성
            relative = s3_key[len(args.prefix):].lstrip("/")
            local_path = output_root / relative
            future = executor.submit(
                download_file, s3_client, args.bucket, s3_key, local_path, skip_existing
            )
            futures[future] = s3_key

        with tqdm(total=len(keys), desc="Downloading") as pbar:
            for future in as_completed(futures):
                result = future.result()
                stats[result] += 1
                pbar.update(1)

    print(f"\nDownload complete:")
    print(f"  - Downloaded: {stats['downloaded']}")
    print(f"  - Skipped (cached): {stats['skipped']}")
    print(f"  - Failed: {stats['failed']}")
    print(f"Data saved to: {output_root}")

    return 0 if stats["failed"] == 0 else 1


if __name__ == "__main__":
    exit(main())
