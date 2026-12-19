"""Read-only environment checks; no model fitting."""
import ctypes
import json
import shutil
import sqlite3
import sys
from pathlib import Path
from catboost.utils import get_gpu_device_count


def main():
    class Memory(ctypes.Structure):
        _fields_=[("length",ctypes.c_ulong),("load",ctypes.c_ulong)]+[(x,ctypes.c_ulonglong) for x in ("total","available","page","available_page","virtual","available_virtual","extended")]
    memory={}
    if sys.platform=="win32":
        m=Memory(); m.length=ctypes.sizeof(Memory)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            memory={"total_ram_gib":round(m.total/2**30,2),"available_ram_gib":round(m.available/2**30,2)}
    con=sqlite3.connect(":memory:")
    con.execute("CREATE VIRTUAL TABLE checkfts USING fts5(terms)")
    result={"python":sys.version,"executable":sys.executable,"sqlite":sqlite3.sqlite_version,
            "gpu_count":get_gpu_device_count(),"free_disk_gib":round(shutil.disk_usage(Path.cwd()).free/2**30,2),**memory}
    print(json.dumps(result,indent=2))
    if result["gpu_count"]<1:
        raise SystemExit("No CatBoost GPU detected; fix the driver or explicitly use --device CPU")


if __name__=="__main__":
    main()
