"""兼容既有 MCP 配置。"""

import sys
from ...harness.mcp import search as implementation

if __name__ == "__main__":
    implementation.serve(sys.argv[1] if len(sys.argv) > 1 else None)
sys.modules[__name__] = implementation
