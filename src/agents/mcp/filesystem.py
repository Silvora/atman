"""兼容既有 MCP 配置。"""

import sys
from ...harness.mcp import filesystem as implementation

if __name__ == "__main__":
    implementation.serve(implementation.Path(sys.argv[1]), tuple(map(int, sys.argv[2:])) or None)
sys.modules[__name__] = implementation
