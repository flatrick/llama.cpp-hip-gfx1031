"""Read a file (optionally twice), drop it with fadvise first if asked, report this cgroup's refaults."""
import os, sys
path, mode = sys.argv[1], sys.argv[2]
cg = "/sys/fs/cgroup" + open("/proc/self/cgroup").read().strip().split("::")[1]
def refault():
    for line in open(cg + "/memory.stat"):
        if line.startswith("workingset_refault_file "):
            return int(line.split()[1])
def read_all():
    with open(path, "rb", buffering=0) as f:
        while f.read(1 << 20): pass
if "drop" in mode:
    fd = os.open(path, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
r0 = refault()
read_all()
if "twice" in mode: read_all()
print(f"{mode}: refaulted {(refault() - r0) * 4096 / 2**20:.0f} MiB of a {os.path.getsize(path) / 2**20:.0f} MiB file ({cg.rsplit('/', 1)[1]})")
