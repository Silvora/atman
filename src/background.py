"""后台运行脚本，独占固定日志，向调用者返回可直接停止的进程 PID。"""

import fcntl
import os
from pathlib import Path
import shlex
import stat
import subprocess
import sys


def launch(log: Path, command: list[str]) -> subprocess.Popen:
    if log.parent.is_symlink():
        raise ValueError(f"日志目录不能是软链接：{log.parent}")
    log.parent.mkdir(parents=True, exist_ok=True)
    if log.is_symlink() or (log.exists() and not log.is_file()):
        raise ValueError(f"日志必须为普通文件：{log}")
    # 先锁定再清空。子进程继承 stdout 文件描述符，退出时自动释放锁。
    fd = os.open(log, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, "wb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError(f"日志必须是独立的普通文件：{log}")
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise FileExistsError(f"已有后台任务正在写入 {log}") from exc
        os.ftruncate(fd, 0)
        process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    return process


if __name__ == "__main__":
    path = Path(sys.argv[1]).absolute()
    try:
        process = launch(path, sys.argv[2:])
    except (OSError, ValueError) as error:
        sys.exit(f"启动失败：{error}")
    print(f"后台 PID：{process.pid}\n查看进度：tail -f {shlex.quote(str(path))}")
