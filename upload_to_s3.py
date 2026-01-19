#!/usr/bin/env python3
"""
Stage2 데이터셋을 S3에 업로드하는 스크립트

Usage:
    poetry run python upload_to_s3.py \
        --dataset_root ./stage2_dataset \
        --bucket arps-training \
        --prefix stage2/ppe_v1
"""

import argparse
import os
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple

import boto3
from tqdm import tqdm


def get_files_to_upload(dataset_root: Path) -> List[Tuple[Path, str]]:
    """업로드할 파일 목록 생성 (로컬 경로, S3 키)"""
    files = []

    for path in dataset_root.rglob("*"):
        if path.is_file():
            relative = path.relative_to(dataset_root)
            files.append((path, str(relative)))

    return files


def upload_file(s3_client, local_path: Path, bucket: str, s3_key: str) -> bool:
    """단일 파일 업로드"""
    try:
        s3_client.upload_file(str(local_path), bucket, s3_key)
        return True
    except Exception as e:
        print(f"Failed to upload {local_path}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Upload Stage2 dataset to S3")
    parser.add_argument("--dataset_root", type=str, required=True,
                        help="Stage2 데이터셋 루트 경로")
    parser.add_argument("--bucket", type=str, required=True,
                        help="S3 버킷 이름")
    parser.add_argument("--prefix", type=str, default="stage2/ppe",
                        help="S3 prefix (기본: stage2/ppe)")
    parser.add_argument("--workers", type=int, default=8,
                        help="병렬 업로드 워커 수 (기본: 8)")
    parser.add_argument("--profile", type=str, default=None,
                        help="AWS 프로필 이름 (선택)")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    if not dataset_root.exists():
        print(f"Error: {dataset_root} does not exist")
        return 1

    # S3 클라이언트 생성
    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    s3_client = session.client("s3")

    # 업로드할 파일 목록
    files = get_files_to_upload(dataset_root)
    print(f"Found {len(files)} files to upload")

    # 업로드 통계
    success = 0
    failed = 0

    # 병렬 업로드
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {}
        for local_path, relative_key in files:
            s3_key = f"{args.prefix}/{relative_key}"
            future = executor.submit(upload_file, s3_client, local_path, args.bucket, s3_key)
            futures[future] = (local_path, s3_key)

        with tqdm(total=len(files), desc="Uploading") as pbar:
            for future in as_completed(futures):
                if future.result():
                    success += 1
                else:
                    failed += 1
                pbar.update(1)

    print(f"\nUpload complete: {success} success, {failed} failed")
    print(f"S3 URI: s3://{args.bucket}/{args.prefix}/")

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    exit(main())
