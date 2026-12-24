"""固定训练目录和写入锁，所有模型阶段共用。"""

from contextlib import contextmanager
import os
from pathlib import Path

from filelock import FileLock, Timeout


def check_directory(path: Path):
    if path.is_symlink() or (path.exists() and not path.is_dir()):
        raise ValueError(f"输出路径应为实际目录，请先移走链接或文件：{path}")


@contextmanager
def _lock_directory(path):
    """兼容在 POSIX 上直接对目录执行 flock 的旧版训练进程。"""
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(path, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f"已有训练正在写入 {path}") from exc
        yield
    finally:
        os.close(fd)


def _clear_inactive_marker(marker):
    # 旧版预训练使用 PID 文件。只有空的目录标记或已经退出的 PID 可以回收。
    if marker.is_symlink():
        raise FileExistsError(f"无法确认旧训练锁的持有者：{marker}")
    if marker.is_dir():
        marker.rmdir()  # 外层 writer.lock 已排除仍在运行的追加训练。
    elif marker.exists():
        pid = marker.read_text().strip() if marker.is_file() else ""
        if os.name == "posix" and pid.isascii() and pid.isdecimal() and 0 < int(pid) < 2**31:
            try:
                os.kill(int(pid), 0)
            except ProcessLookupError:
                marker.unlink()
                return
            except PermissionError:
                pass
        raise FileExistsError(f"已有训练锁 {marker}，请检查持有者 PID {pid}")


@contextmanager
def fresh_output_directory(output: Path):
    """固定目录独占写入。检查点由 atomic_save 逐个替换，不清空无关文件。"""
    output = output.parent.resolve() / output.name
    check_directory(output)
    if Path(__file__).resolve().is_relative_to(output):
        raise ValueError(f"训练输出目录包含项目源码：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    guard = FileLock(output.with_name(f".{output.name}.writer.lock"))
    try:
        guard.acquire(timeout=0)
    except Timeout as exc:
        raise FileExistsError(f"已有训练正在写入 {output}") from exc
    try:
        check_directory(output)
        output.mkdir(exist_ok=True)
        with _lock_directory(output):
            _clear_inactive_marker(output / ".training.lock")
            for name in ("latest.pt", "best.pt", "latest.pt.tmp", "best.pt.tmp",
                         "config.json", "model_config.json", "data_manifest.json", "tokenizer.json"):
                path = output / name
                if path.is_symlink() or (path.exists() and not path.is_file()):
                    raise ValueError(f"训练产物应为普通文件：{path}")
            print(f"本次训练检查点目录：{output}", flush=True)
            yield output
    finally:
        guard.release()
