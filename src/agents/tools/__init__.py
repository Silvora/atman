"""保留旧的内置工具导入路径。"""

from ...harness.tools import clock, converter

import sys

sys.modules[__name__ + ".clock"] = clock
sys.modules[__name__ + ".converter"] = converter
