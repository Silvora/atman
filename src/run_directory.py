"""为一次独立训练准备输出目录，保留上一次运行的文件。"""
from contextlib import contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path

from filelock import FileLock, Timeout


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
    """仅由主进程调用。目录改名与建新目录均在同一个跨进程锁内完成。"""
    if output.is_symlink():
        raise ValueError(f"训练输出目录不能是符号链接：{output}")
    output = output.resolve()
    if Path(__file__).resolve().is_relative_to(output):
        raise ValueError(f"训练输出目录包含项目源码：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    # 锁放在旁边，改名后它仍然保护配置中的输出路径。
    guard = FileLock(output.with_name(f".{output.name}.writer.lock"))
    try:
        guard.acquire(timeout=0)
    except Timeout as exc:
        raise FileExistsError(f"已有训练正在写入 {output}") from exc
    try:
        marker = output / ".training.lock"
        if output.exists():
            with _lock_directory(output):
                _clear_inactive_marker(marker)
                if any(output.iterdir()):
                    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
                    previous = output.with_name(f"{output.name}.previous-{stamp}")
                    if previous.exists():
                        raise FileExistsError(f"归档目标已存在：{previous}")
                    output.rename(previous)
                    print(f"上次训练结果已移至 {previous}", flush=True)

        output.mkdir(exist_ok=True)
        with _lock_directory(output):
            marker.mkdir()  # 同时让仍使用旧 PID 文件协议的训练进程识别到占用。
            try:
                yield
            finally:
                marker.rmdir()
    finally:
        guard.release()
