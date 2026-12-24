"""供 Atman 或其他 MCP 客户端使用的只读文档服务。只在 stdio 上传输数据。"""

from contextlib import contextmanager
import os
from pathlib import Path
import stat
import sys



MAX_BYTES = 24 * 1024


def visible(name):
    return (name.isprintable() and not name.startswith(".") and name == name.strip()
            and not any(c in name for c in "/\\:"))


def document(name):
    return name.lower().endswith((".txt", ".md"))


@contextmanager
def directory(root, parts, identity=None):
    # 逐级按目录描述符打开，防止路径校验后目录被换成符号链接。
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    fd = os.open(root, flags)
    try:
        info = os.fstat(fd)
        if identity and identity != (info.st_dev, info.st_ino):
            raise ValueError("授权目录已变更，请重新启动服务。")
        for part in parts:
            child = os.open(part, flags, dir_fd=fd)
            os.close(fd)
            fd = child
        yield fd
    finally:
        os.close(fd)


def inspect_path(root, path, *, listing, identity=None, max_bytes=MAX_BYTES):
    parts = [] if listing and path == "." else path.split("/")
    if len(path) > 512 or len(parts) > 16 or not all(visible(p) for p in parts):
        raise ValueError("请使用文档目录内的相对路径。")
    with directory(root, parts if listing else parts[:-1], identity) as fd:
        if listing:
            entries = []
            with os.scandir(fd) as files:
                for count, item in enumerate(files, 1):
                    if count > 1000:
                        raise ValueError("目录条目过多，请指定更小的目录。")
                    if not visible(item.name):
                        continue
                    if item.is_dir(follow_symlinks=False):
                        entries.append(item.name + "/")
                    elif (document(item.name) and item.is_file(follow_symlinks=False)
                          and item.stat(follow_symlinks=False).st_nlink == 1):
                        entries.append(item.name)
                    if len(entries) > 100:
                        raise ValueError("目录条目过多，请指定更小的目录。")
            text = "\n".join(sorted(entries)) or "目录中没有可用的文档。"
        else:
            if not document(parts[-1]):
                raise ValueError("只允许读取 .md 和 .txt 文件。")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
            with os.fdopen(os.open(parts[-1], flags, dir_fd=fd), "rb") as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                    raise ValueError("只允许读取普通文档。")
                data = stream.read(max_bytes + 1)
            if len(data) > max_bytes:
                raise ValueError(f"文档超过 {max_bytes // 1024} KiB。")
            text = data.decode("utf-8-sig") or "（空文档）"
        if len(text.encode()) > max_bytes or not all(c.isprintable() or c in "\r\n\t" for c in text):
            raise ValueError("内容过长或含有控制字符。")
        return text


def serve(root, identity=None):
    from mcp.server.fastmcp import FastMCP
    from mcp.types import ToolAnnotations

    read_only = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=False)
    service = FastMCP("atman-files", log_level="ERROR")

    def lookup(path, listing):
        try:
            return inspect_path(root, path, listing=listing, identity=identity)
        except (OSError, UnicodeError):
            # 不把服务器的绝对路径和系统错误返回给调用方。
            raise ValueError("请检查相对路径、访问权限和 UTF-8 编码。") from None

    @service.tool(annotations=read_only, structured_output=False)
    def list_files(path: str = ".") -> str:
        """列出指定相对目录中的子目录和可读文档。"""
        return lookup(path, True)

    @service.tool(annotations=read_only, structured_output=False)
    def read_file(path: str) -> str:
        """按相对路径读取一份 UTF-8 文档。"""
        return lookup(path, False)

    service.run(transport="stdio")


if __name__ == "__main__":
    serve(Path(sys.argv[1]), tuple(map(int, sys.argv[2:])) or None)
