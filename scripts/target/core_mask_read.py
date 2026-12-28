#!/usr/bin/python3 -I
"""Phase 2.5 — READ-ONLY dump of the BC-250 core presence mask (SMN 0x5A870), before/after the 8-core unlock.
Same SMN index/data access (PCI 00:00.0 config 0xB8/0xBC) as the upstream bc250-unlock-cores.py, reads only.
The index register is shared with every SMU tool: run as root with the GPU governor STOPPED. Prints JSON."""
import json
import os
import struct
import sys
import time

MASK_REG = 0x5A870
if os.geteuid() != 0:
    sys.exit("needs root")
fd = os.open("/sys/bus/pci/devices/0000:00:00.0/config", os.O_RDWR)
try:
    os.pwrite(fd, struct.pack("<I", MASK_REG), 0xB8)
    v = struct.unpack("<I", os.pread(fd, 4, 0xBC))[0]
finally:
    os.close(fd)
m = v & 0xFF
print(json.dumps({"t": time.time(), "reg": hex(MASK_REG), "raw": "0x%08X" % v, "mask": "0x%02X" % m,
                  "cores_present": [i for i in range(8) if m >> i & 1], "nproc": os.cpu_count()}))
