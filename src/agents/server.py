"""网页服务入口已移至 src.api.server。"""

from ..api.server import Handler, Sessions, allowed_source, main, make_server

if __name__ == "__main__":
    main()
