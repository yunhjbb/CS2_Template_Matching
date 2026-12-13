"""Prepare and launch fixed-shape cuSPARSE plans for single-bin arrivals."""

import ctypes

import numpy as np


def pack_active_frame(frame, indices_out, values_out):
    indices = np.flatnonzero(frame)
    count = len(indices)
    indices_out[:count] = indices
    values_out[:count] = frame[indices]
    return count


class OnlineSpMM:
    def __init__(self, binned, weights, pinned_array, stream):
        import cupy as cp
        from cupy._core._dtype import to_cuda_dtype
        from cupy_backends.cuda.libs import cusparse
        from cuda.pathfinder import load_nvidia_dynamic_lib
        from cupyx.cusparse import DnMatDescriptor, SpMatDescriptor
        from cupyx.scipy.sparse import csr_matrix

        templates, width, neurons = weights.shape
        max_increment = neurons * int(binned.max()) * int(weights.max())
        dtype = np.dtype(np.float32 if max_increment <= 2**24 else np.float64)
        self.dtype = dtype
        self.indices_host = pinned_array(neurons, np.int32)
        self.values_host = pinned_array(neurons, dtype)
        self.indices = cp.empty(neurons, dtype=cp.int32)
        self.values = cp.empty(neurons, dtype=dtype)
        self.weights = cp.asarray(np.ascontiguousarray(weights[:, ::-1, :]).reshape(-1, neurons).T,
                                  dtype=dtype, order="F")
        self.increments = cp.empty((1, templates * width), dtype=dtype, order="F")
        self.dense_weights = DnMatDescriptor.create(self.weights)
        self.dense_output = DnMatDescriptor.create(self.increments)
        self.alpha = np.array(1, dtype=dtype)
        self.beta = np.array(0, dtype=dtype)
        self.stream = stream
        self.handle = cp.cuda.device.get_cusparse_handle()
        cusparse.setStream(self.handle, stream.ptr)
        # CuPy's Python wrapper resets the stream and rejects capture. Set the
        # stream before capture and submit through the native cuSPARSE method.
        library = ctypes.CDLL(load_nvidia_dynamic_lib("cusparse").abs_path)
        self.spmm = library.cusparseSpMM
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        self.spmm.argtypes = (ptr, integer, integer, ptr, ptr, ptr, ptr, ptr, integer, integer, ptr)
        self.spmm.restype = integer
        no_transpose = cusparse.CUSPARSE_OPERATION_NON_TRANSPOSE
        self.operation = no_transpose
        self.cuda_type = to_cuda_dtype(dtype)
        self.algorithm = cusparse.CUSPARSE_MM_ALG_DEFAULT

        # Each graph sees its own row pointer and descriptor, but replays are serialized.
        self.plans = []
        for count in range(1, neurons + 1):
            row_ptr = cp.asarray([0, count], dtype=cp.int32)
            csr = csr_matrix((self.values[:count], self.indices[:count], row_ptr), shape=(1, neurons))
            descriptor = SpMatDescriptor.create(csr)
            workspace_bytes = cusparse.spMM_bufferSize(*self.arguments(descriptor))
            self.plans.append((csr, descriptor, cp.empty(workspace_bytes, dtype=cp.uint8)))

    def arguments(self, descriptor):
        return (self.handle, self.operation, self.operation, self.alpha.ctypes.data, descriptor.desc,
                self.dense_weights.desc, self.beta.ctypes.data, self.dense_output.desc,
                self.cuda_type, self.algorithm)

    def pack(self, frame):
        return pack_active_frame(frame, self.indices_host, self.values_host)

    def submit(self, count):
        from cupy.cuda import runtime

        if count == 0:
            self.increments.fill(0)
            return
        _, descriptor, workspace = self.plans[count - 1]
        for device, host in ((self.indices, self.indices_host), (self.values, self.values_host)):
            runtime.memcpyAsync(device.data.ptr, host.ctypes.data, count * host.itemsize,
                                runtime.memcpyHostToDevice, self.stream.ptr)
        status = self.spmm(*self.arguments(descriptor), workspace.data.ptr)
        if status:
            raise RuntimeError(f"cusparseSpMM failed with status {status}")
