# Third-party components in fosvirta

The fosvirta package includes or links the components below. Each is under its own license, whose full text is in the
`licenses/` folder of this package. The fosvirta Freeware License (`LICENSE`) does not restrict your rights under these licenses.

| component | use in fosvirta | license | text |
|---|---|---|---|
| OpenSSL | TLS 1.3 connections and certificates for clusters | Apache-2.0 | `licenses/OpenSSL.txt` |
| LZ4 library | compression of network transfers | BSD-2-Clause | `licenses/LZ4.txt` |
| Zstandard library | compressed Parquet files | BSD-3-Clause | `licenses/Zstandard.txt` |
| GCC runtime libraries (Linux: libgomp; Windows: libstdc++ and libgcc) | parallel loops, the language's own functions | GPL-3.0 with the GCC Runtime Library Exception, which allows use in programs under any license | `licenses/libgomp.txt` |
| MinGW-w64 runtime (Windows only) | start of the module, calls of the system | several permissive licenses | `licenses/MinGW-w64-runtime.txt` |
| winpthreads (Windows only) | threads and locks | MIT and BSD-3-Clause | `licenses/winpthreads.txt` |
| nanobind | the Python bindings | BSD-3-Clause | `licenses/nanobind.txt` |
| robin-map (inside nanobind) | hash maps of the bindings | MIT | `licenses/robin-map.txt` |

The Linux wheels bundle the OpenSSL, LZ4, Zstandard and libgomp shared libraries unmodified, under renamed file names
(`fosvirta.libs/`), as built by the manylinux build images. The Windows wheels contain OpenSSL, LZ4, Zstandard, libstdc++, libgcc,
the MinGW-w64 runtime and winpthreads unmodified, as built by MSYS2, linked into the module itself. The GPU module loads the NVIDIA CUDA driver and NVRTC
from your system or from the `nvidia-cuda-nvrtc` pip package at run time; they are not included.
