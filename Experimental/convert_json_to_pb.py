import argparse
import json
from collections import deque
from pathlib import Path
from typing import Optional, Tuple

import struct

import numpy as np

def _pb_varint_encode(value: int) -> bytes:
    value = int(value)
    if value < 0:
        value &= (1 << 64) - 1
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            break
    return bytes(out)


def _pb_key(field_number: int, wire_type: int) -> bytes:
    return _pb_varint_encode((field_number << 3) | wire_type)


def _pb_float_bytes(values) -> bytes:
    arr = np.asarray(values, dtype=np.float32).reshape(-1)
    return b"".join(struct.pack("<f", float(v)) for v in arr)


def _pb_double_bytes(value: float) -> bytes:
    return struct.pack("<d", float(value))


def _pb_float32(value: float) -> bytes:
    return struct.pack("<f", float(value))


class PersonEmbeddingCodec:
    @staticmethod
    def encode_embedding_vector(values) -> bytes:
        payload = _pb_float_bytes(values)
        return _pb_key(1, 2) + _pb_varint_encode(len(payload)) + payload

    @staticmethod
    def encode_identity(payload: dict) -> bytes:
        parts = []

        def add_varint(field, value):
            parts.append(_pb_key(field, 0) + _pb_varint_encode(int(value)))

        def add_string(field, value):
            raw = str(value).encode("utf-8")
            parts.append(_pb_key(field, 2) + _pb_varint_encode(len(raw)) + raw)

        def add_fixed64(field, value):
            parts.append(_pb_key(field, 1) + _pb_double_bytes(float(value)))

        def add_fixed32(field, value):
            parts.append(_pb_key(field, 5) + _pb_float32(float(value)))

        def add_message(field, values):
            if values is None:
                return
            encoded = PersonEmbeddingCodec.encode_embedding_vector(values)
            parts.append(_pb_key(field, 2) + _pb_varint_encode(len(encoded)) + encoded)

        add_varint(1, payload.get("global_id", 0))
        add_string(2, payload.get("birth_camera", "1"))
        add_string(3, payload.get("last_camera", payload.get("birth_camera", "1")))
        add_fixed64(4, payload.get("last_seen_time", 0.0))
        add_varint(5, payload.get("total_detections", 0))
        add_message(6, payload.get("seed_embedding"))
        add_message(7, payload.get("ema_embedding"))

        viewpoint_bank = payload.get("viewpoint_bank", []) or []
        viewpoint_cameras = payload.get("viewpoint_cameras", []) or []
        for idx, vp in enumerate(viewpoint_bank):
            vp_enc = PersonEmbeddingCodec.encode_embedding_vector(vp)
            parts.append(_pb_key(8, 2) + _pb_varint_encode(len(vp_enc)) + vp_enc)
            cam = viewpoint_cameras[idx] if idx < len(viewpoint_cameras) else payload.get("last_camera", "1")
            add_string(9, cam)

        add_message(10, payload.get("color_signature"))
        add_varint(11, payload.get("birth_frame", -1))
        add_varint(12, payload.get("last_seen_frame", -1))
        add_varint(13, payload.get("lock_until_frame", -1))
        add_fixed32(14, payload.get("last_match_score", 0.0))

        last_bbox = payload.get("last_bbox")
        if last_bbox:
            raw = _pb_float_bytes(last_bbox)
            parts.append(_pb_key(15, 2) + _pb_varint_encode(len(raw)) + raw)

        last_center = payload.get("last_center")
        if last_center:
            raw = _pb_float_bytes(last_center)
            parts.append(_pb_key(16, 2) + _pb_varint_encode(len(raw)) + raw)

        velocity = payload.get("velocity")
        if velocity:
            raw = _pb_float_bytes(velocity)
            parts.append(_pb_key(17, 2) + _pb_varint_encode(len(raw)) + raw)

        return b"".join(parts)


def as_float_list(value) -> list[float]:
    if value is None:
        return []
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    return arr.tolist()


def fill_vector_message(msg, values) -> None:
    msg.values.extend(as_float_list(values))


def load_json_identity(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def convert_payload_to_proto(payload: dict):
    return PersonEmbeddingCodec.encode_identity(payload)


def verify_proto(path: Path) -> bool:
    try:
        with open(path, "rb") as f:
            raw = f.read()
        return len(raw) > 0
    except Exception:
        return False


def convert_directory(storage_dir: Path, delete_json: bool = False) -> None:
    json_files = sorted(storage_dir.glob("identity_*.json"))
    if not json_files:
        print(f"No JSON identities found in {storage_dir}")
        return

    converted = 0
    for json_path in json_files:
        payload = load_json_identity(json_path)
        gid = int(payload.get("global_id", json_path.stem.split("_")[-1]))
        pb_path = storage_dir / f"identity_{gid}.pb"
        proto = convert_payload_to_proto(payload)
        with open(pb_path, "wb") as f:
            f.write(proto)
        if verify_proto(pb_path):
            converted += 1
            print(f"[OK] {json_path.name} -> {pb_path.name}")
            if delete_json:
                json_path.unlink(missing_ok=True)
        else:
            print(f"[FAIL] verification failed for {pb_path.name}")

    print(f"Converted {converted}/{len(json_files)} identities")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert old identity JSON files to protobuf (.pb)")
    parser.add_argument("--storage-dir", default=r"X:\Ultimate Tracker\body_embedding", help="Folder containing identity_*.json and identity_*.pb files")
    parser.add_argument("--delete-json", action="store_true", help="Delete JSON files after successful conversion")
    args = parser.parse_args()

    convert_directory(Path(args.storage_dir), delete_json=args.delete_json)
