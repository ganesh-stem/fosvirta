# Third-party components in fosvirta

The fosvirta package includes or links the components below. Each is under its own license, whose full text is in the
`licenses/` folder of this package. The fosvirta Freeware License (`LICENSE`) does not restrict your rights under these licenses.

| component | use in fosvirta | license | text |
|---|---|---|---|
| OpenSSL 3 | TLS 1.3 connections and certificates for clusters | Apache-2.0 | `licenses/OpenSSL.txt` |
| LZ4 library | compression of network transfers | BSD-2-Clause | `licenses/LZ4.txt` |
| GNU OpenMP runtime (libgomp, part of GCC) | parallel loops | GPL-3.0 with the GCC Runtime Library Exception, which allows use in programs under any license | `licenses/libgomp.txt` |
| nanobind | the Python bindings | BSD-3-Clause | `licenses/nanobind.txt` |
| robin-map (inside nanobind) | hash maps of the bindings | MIT | `licenses/robin-map.txt` |

The Linux wheels bundle the OpenSSL, LZ4 and libgomp shared libraries unmodified, under renamed file names
(`fosvirta.libs/`), as built by the manylinux build images. The GPU module loads the NVIDIA CUDA driver and NVRTC
from your system or from the `nvidia-cuda-nvrtc` pip package at run time; they are not included.
