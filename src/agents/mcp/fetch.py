"""兼容既有 MCP 配置。"""

import sys
from ...harness.mcp import fetch as implementation

if __name__ == "__main__":
    implementation.serve()
sys.modules[__name__] = implementation
