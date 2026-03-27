import eccodes
import numcodecs
import numpy as np
from numcodecs.compat import ndarray_copy


def _to_python_bytes(buf):
    if hasattr(buf, "to_bytes"):
        return buf.to_bytes()
    return bytes(buf)


class RawGribCodec(numcodecs.abc.Codec):
    codec_id = "gribscan.rawgrib"

    def encode(self, buf):
        return buf

    def decode(self, buf, out=None):
        mid = eccodes.codes_new_from_message(bytes(buf))
        try:
            data = eccodes.codes_get_array(mid, "values")
        finally:
            eccodes.codes_release(mid)

        if hasattr(data, "build_array"):
            data = data.build_array()

        if out is not None:
            return ndarray_copy(data, out)
        return data


try:
    from zarr.abc.codec import BytesBytesCodec

    class RawGribBytesCodec(BytesBytesCodec):
        """Zarr v3 bytes-to-bytes codec.

        The decode path converts a full GRIB message into a raw C-contiguous
        bytestream of decoded values. This codec is intended to be used after
        ``bytes`` in a v3 codec pipeline.
        """

        async def _decode_single(self, chunk_data, chunk_spec):
            mid = eccodes.codes_new_from_message(_to_python_bytes(chunk_data))
            try:
                data = eccodes.codes_get_array(mid, "values")
            finally:
                eccodes.codes_release(mid)

            if hasattr(data, "build_array"):
                data = data.build_array()

            target_dtype = None
            if hasattr(chunk_spec, "dtype"):
                spec_dtype = chunk_spec.dtype
                if hasattr(spec_dtype, "to_native_dtype"):
                    target_dtype = spec_dtype.to_native_dtype()
                elif hasattr(spec_dtype, "dtype"):
                    target_dtype = spec_dtype.dtype

            arr = np.asarray(data, dtype=target_dtype)
            return arr.tobytes(order="C")

        async def _encode_single(self, chunk_data, chunk_spec):
            # Encoding to GRIB is not supported; this codec is read-focused.
            raise NotImplementedError("RawGribBytesCodec only supports decoding")

        def compute_encoded_size(self, input_byte_length, chunk_spec):
            raise NotImplementedError("Decoded GRIB payload size is variable")

except ImportError:  # pragma: no cover
    # Zarr is optional for gribscan. The v2 numcodecs codec remains available.
    pass
