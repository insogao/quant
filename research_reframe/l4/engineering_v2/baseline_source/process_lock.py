"""OS-owned lock: released on exit/reboot; prevents overlapping GPU workers."""
import contextlib,os,time

@contextlib.contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as f:
        if f.tell()==0: f.write(b'0'); f.flush()
        if os.name=='nt':
            import msvcrt
            while True:
                try: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_NBLCK,1); break
                except OSError: time.sleep(1)
            try: yield
            finally: f.seek(0); msvcrt.locking(f.fileno(),msvcrt.LK_UNLCK,1)
        else:
            import fcntl
            fcntl.flock(f,fcntl.LOCK_EX)
            try: yield
            finally: fcntl.flock(f,fcntl.LOCK_UN)
