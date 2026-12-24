"""兼容既有 MCP 配置。"""

import sys
from ...harness.mcp import client as implementation

sys.modules[__name__] = implementation
