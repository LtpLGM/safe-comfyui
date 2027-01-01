import io
import os
import struct

_MAX_STR_LEN = 16 * 1024 * 1024
_MAX_ARRAY_LEN = 10_000_000
_MAX_KV_COUNT = 1_000_000


def read_u32(f):
    data = f.read(4)
    if len(data) < 4:
        raise EOFError("Unexpected EOF reading u32")
    return struct.unpack("<I", data)[0]


def read_u64(f):
    data = f.read(8)
    if len(data) < 8:
        raise EOFError("Unexpected EOF reading u64")
    return struct.unpack("<Q", data)[0]


def read_string(f):
    ln = read_u64(f)
    if ln > _MAX_STR_LEN:
        raise ValueError(f"GGUF string length exceeds safety limit: {ln}")
    data = f.read(ln)
    if len(data) < ln:
        raise EOFError("Unexpected EOF reading GGUF string")
    return data.decode("utf-8", errors="replace")


def read_value(f):
    vtype = read_u32(f)

    # GGUF value types
    if vtype == 0:   # uint8
        return struct.unpack("<B", f.read(1))[0]
    if vtype == 1:   # int8
        return struct.unpack("<b", f.read(1))[0]
    if vtype == 2:   # uint16
        return struct.unpack("<H", f.read(2))[0]
    if vtype == 3:   # int16
        return struct.unpack("<h", f.read(2))[0]
    if vtype == 4:   # uint32
        return struct.unpack("<I", f.read(4))[0]
    if vtype == 5:   # int32
        return struct.unpack("<i", f.read(4))[0]
    if vtype == 6:   # float32
        return struct.unpack("<f", f.read(4))[0]
    if vtype == 7:   # bool
        return struct.unpack("<?", f.read(1))[0]
    if vtype == 8:   # string
        return read_string(f)
    if vtype == 9:   # array
        atype = read_u32(f)
        count = read_u64(f)
        if count > _MAX_ARRAY_LEN:
            raise ValueError(f"GGUF array length exceeds safety limit: {count}")
        return [read_value_of_type(f, atype) for _ in range(count)]
    if vtype == 10:  # uint64
        return struct.unpack("<Q", f.read(8))[0]
    if vtype == 11:  # int64
        return struct.unpack("<q", f.read(8))[0]
    if vtype == 12:  # float64
        return struct.unpack("<d", f.read(8))[0]

    raise ValueError(f"Unknown value type {vtype}")


def read_value_of_type(f, atype):
    if atype == 0:
        return struct.unpack("<B", f.read(1))[0]
    if atype == 1:
        return struct.unpack("<b", f.read(1))[0]
    if atype == 2:
        return struct.unpack("<H", f.read(2))[0]
    if atype == 3:
        return struct.unpack("<h", f.read(2))[0]
    if atype == 4:
        return struct.unpack("<I", f.read(4))[0]
    if atype == 5:
        return struct.unpack("<i", f.read(4))[0]
    if atype == 6:
        return struct.unpack("<f", f.read(4))[0]
    if atype == 7:
        return struct.unpack("<?", f.read(1))[0]
    if atype == 8:
        return read_string(f)
    if atype == 10:
        return struct.unpack("<Q", f.read(8))[0]
    if atype == 11:
        return struct.unpack("<q", f.read(8))[0]
    if atype == 12:
        return struct.unpack("<d", f.read(8))[0]

    raise ValueError(f"Unknown array item type {atype}")


def _open_gguf_stream(path):
    """Open plaintext, SENC-encrypted, or SCFS-encrypted GGUF as a binary stream."""
    try:
        from safe_comfyui import senc_weights

        if senc_weights.is_senc_file(path):
            raw = senc_weights.decrypt_gguf_to_bytearray(path)
            return io.BytesIO(raw), True
    except ImportError:
        pass

    try:
        from safe_comfyui.encrypted_store import encrypted_store, is_scfs_file

        if is_scfs_file(path):
            raw = encrypted_store.read_bytes(path, allow_plaintext=True)
            return io.BytesIO(raw), True
    except ImportError:
        pass

    return open(path, "rb"), False


def get_layer_count(path):
    stream, is_in_memory = _open_gguf_stream(path)
    try:
        with stream as f:
            if f.read(4) != b"GGUF":
                raise ValueError("This is not a GGUF file!")

            _version = read_u32(f)
            _tensor_count = read_u64(f)
            kv_count = read_u64(f)
            if kv_count > _MAX_KV_COUNT:
                raise ValueError(f"GGUF kv_count exceeds safety limit: {kv_count}")
            meta = {}

            for _ in range(kv_count):
                key = read_string(f)
                value = read_value(f)
                meta[key] = value
    except Exception as exc:
        print(f"Failed to read metadata: {exc}")
        meta = {}

    for k, v in meta.items():
        if k.lower().endswith(".block_count"):
            return v

    if is_in_memory:
        return None

    print("Try reading the entire GGUF...")
    from gguf import GGUFReader

    reader = GGUFReader(path)

    try:
        layer_count = reader.get_field("llama.block_count")
        if layer_count is None:
            for field in reader.fields.values():
                if field.name.endswith(".block_count"):
                    layer_count = field.parts[field.data[0]]
                    break

        if layer_count:
            return int(layer_count[0] if isinstance(layer_count, list) else layer_count)
    except Exception as exc:
        print(f"Failed to get block_count: {exc}")

    return None
