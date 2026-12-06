"""Report whether this Mac exposes a Metal GPU, for .github/workflows/metal.yml.

Asks Metal for the system default device, the call the backend's
metal_wrapper.mm makes before compiling its kernels, through ctypes, so the
answer comes before (and independently of) the firm3d build. Prints the
device to the job log and, under GitHub Actions, writes ``available=true`` or
``available=false`` and the device name to the step's outputs and a line to
the job summary. No device is a finding, not an error: the exit status is 0
either way.

Usage
-----
python .github/scripts/probe_metal.py
"""

import ctypes
import ctypes.util
import os
from typing import Any

METAL = "/System/Library/Frameworks/Metal.framework/Metal"
GB = 1024**3


def main() -> None:
    """Probe for a Metal device and report it to the log, outputs and summary."""
    device = default_device()
    if device is None:
        available, name = False, ""
        line = "No Metal device: MTLCreateSystemDefaultDevice returned nil."
    else:
        available, name = True, device["name"]
        line = (
            f"Metal device: {name} (recommended working set "
            f"{device['working_set'] / GB:.1f} GB, largest buffer "
            f"{device['max_buffer'] / GB:.1f} GB)."
        )
    print(line, flush=True)
    write_github("GITHUB_OUTPUT", f"available={str(available).lower()}\nname={name}\n")
    write_github("GITHUB_STEP_SUMMARY", f"### Metal probe\n\n{line}\n\n")


def default_device() -> dict[str, Any] | None:
    """The default Metal device's name and memory limits, or None if there is none.

    Returns
    -------
    dict or None
        ``name`` (str), ``working_set`` and ``max_buffer`` (int, bytes), or
        None when MTLCreateSystemDefaultDevice returns nil.
    """
    metal = ctypes.CDLL(METAL)
    metal.MTLCreateSystemDefaultDevice.restype = ctypes.c_void_p
    device = metal.MTLCreateSystemDefaultDevice()
    if not device:
        return None
    objc = ctypes.CDLL(ctypes.util.find_library("objc"))
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]

    def send(receiver: Any, selector: str, restype: Any) -> Any:
        # objc_msgSend is called through a prototype of the method's own
        # signature, here (id, SEL) -> restype
        prototype = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p)
        method = prototype(("objc_msgSend", objc))
        return method(receiver, objc.sel_registerName(selector.encode()))

    name = send(send(device, "name", ctypes.c_void_p), "UTF8String", ctypes.c_char_p)
    return {
        "name": name.decode(),
        "working_set": send(device, "recommendedMaxWorkingSetSize", ctypes.c_uint64),
        "max_buffer": send(device, "maxBufferLength", ctypes.c_uint64),
    }


def write_github(variable: str, text: str) -> None:
    """Append text to the file a GitHub Actions variable names, if it is set."""
    path = os.environ.get(variable)
    if path:
        with open(path, "a") as f:
            f.write(text)


if __name__ == "__main__":
    main()
