"""为一次独立训练准备输出目录，保留上一次运行的文件。"""
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory

from filelock import FileLock, Timeout


STAMP_FORMAT = "%Y%m%dT%H%M%S%fZ"
STAMP_PATTERN = r"[0-9]{8}T[0-9]{12}Z"


def run_timestamp():
    stamp = os.environ.get("ATMAN_RUN_TIMESTAMP")
    if stamp is None:
        return datetime.now(timezone.utc).strftime(STAMP_FORMAT)
    if not re.fullmatch(STAMP_PATTERN, stamp):
        raise ValueError(f"无效的训练时间戳：{stamp}")
    return stamp


def timestamped_output(output, stamp):
    return output.with_name(f"{output.name}_{stamp}")


def output_alias_target(output):
    """只接受本目录中由训练器发布的时间戳链接。"""
    if output.is_symlink():
        target = os.readlink(output)
        if not re.fullmatch(rf"{re.escape(output.name)}_{STAMP_PATTERN}", target):
            raise ValueError(f"输出链接应指向同级的时间戳目录：{output}")
        return target
    if output.exists() and not output.is_dir():
        raise ValueError(f"输出路径必须是目录：{output}")
    return None


def publish_run_outputs(outputs):
    """调用者持有各固定路径的写锁。发布失败时恢复原有入口。"""
    moved = {}
    updated = []
    with ExitStack() as stack:
        links = {}
        previous = {}
        for output, run in outputs.items():
            previous[output] = output_alias_target(output)
            directory = Path(stack.enter_context(TemporaryDirectory(dir=output.parent)))
            new_link = directory / "new"
            new_link.symlink_to(run.name, target_is_directory=True)
            links[output] = new_link
            if previous[output] is not None:
                (directory / "old").symlink_to(previous[output], target_is_directory=True)
        try:
            for output, link in links.items():
                if previous[output] is None and output.exists():
                    modified = datetime.fromtimestamp(output.stat().st_mtime, timezone.utc)
                    archived = timestamped_output(output, modified.strftime(STAMP_FORMAT))
                    if archived.exists() or archived.is_symlink():
                        archived = timestamped_output(output, datetime.now(timezone.utc).strftime(STAMP_FORMAT))
                    if archived.exists() or archived.is_symlink():
                        raise FileExistsError(f"归档目标已存在：{archived}")
                    output.rename(archived)
                    moved[output] = archived
                link.replace(output)
                updated.append(output)
        except BaseException:
            for output in reversed(updated):
                if previous[output] is None:
                    output.unlink()
                else:
                    (links[output].parent / "old").replace(output)
            for output, archived in reversed(moved.items()):
                archived.rename(output)
            raise
    for archived in moved.values():
        print(f"旧训练产物已移至 {archived}", flush=True)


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
    """训练写入独立目录，成功后发布固定路径。"""
    output = output.parent.resolve() / output.name
    if Path(__file__).resolve().is_relative_to(output.resolve()):
        raise ValueError(f"训练输出目录包含项目源码：{output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    guard = FileLock(output.with_name(f".{output.name}.writer.lock"))
    try:
        guard.acquire(timeout=0)
    except Timeout as exc:
        raise FileExistsError(f"已有训练正在写入 {output}") from exc
    try:
        previous = output_alias_target(output)
        if previous is None and output.exists():
            with _lock_directory(output):
                _clear_inactive_marker(output / ".training.lock")
        run = timestamped_output(output, run_timestamp())
        run.mkdir()
        print(f"本次训练检查点目录：{run}", flush=True)
        yield run
        publish_run_outputs({output: run})
    finally:
        guard.release()


if __name__ == "__main__":
    print(run_timestamp())
