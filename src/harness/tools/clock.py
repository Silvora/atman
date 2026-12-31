"""明确的日期、星期和时间查询。使用带时区的系统时钟。"""

from datetime import datetime, timedelta, timezone
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from ..registry import Tool, ToolError


ZONES = {"北京": "Asia/Shanghai", "上海": "Asia/Shanghai", "东京": "Asia/Tokyo",
         "伦敦": "Europe/London", "纽约": "America/New_York", "UTC": "UTC"}
QUERY = re.compile(
    r"(?:请问|请告诉我|告诉我|查询)?(?:现在|今天)?"
    r"(?:(北京|上海|东京|伦敦|纽约|UTC)(?:时间)?)?(?:现在|今天)?(?:是)?"
    r"(几点(?:了|钟)?|什么时间|当前时间|时间(?:是多少)?|什么日期|日期(?:是什么)?|几月几[号日]|几号|星期几|周几)?", re.I)


def match(text):
    found = QUERY.fullmatch(text)
    if not found or not (found[2] or (found[1] and text.endswith("时间"))):
        return None
    zone, query = found.groups()
    kind = "time"
    if query and query.startswith(("星期", "周")):
        kind = "weekday"
    elif query and query.startswith(("日期", "什么日期", "几月", "几号")):
        kind = "date"
    return {"zone": (zone or "北京").upper(), "kind": kind}


def validate(args):
    if (set(args) != {"zone", "kind"} or not isinstance(args["zone"], str)
            or args["zone"] not in ZONES or args["kind"] not in ("time", "date", "weekday")):
        raise ToolError("invalid_arguments", "请指定支持的时区和查询类型。")


def read_clock(args, *, instant=None):
    zone = args["zone"]
    try:
        tz = ZoneInfo(ZONES[zone])
    except ZoneInfoNotFoundError:
        offsets = {"北京": 8, "上海": 8, "东京": 9, "UTC": 0}
        if zone not in offsets:
            raise ToolError("timezone_missing", "当前环境缺少时区数据，请安装 tzdata。") from None
        tz = timezone(timedelta(hours=offsets[zone]))
    # 评测可传入带时区的固定时刻，线上请求始终读取系统时间。
    now = datetime.now(tz) if instant is None else instant.astimezone(tz)
    weekday = "星期" + "一二三四五六日"[now.weekday()]
    if args["kind"] == "weekday":
        return weekday
    if args["kind"] == "date":
        return f"{now:%Y年%m月%d日} {weekday}"
    return f"{zone}时间 {now:%Y-%m-%d %H:%M:%S} {weekday}"


CLOCK = Tool("datetime", validate, read_clock, lambda s: bool(re.fullmatch(
    r"(?:(?:北京|上海|东京|伦敦|纽约|UTC)时间 [0-9-]{10} [0-9:]{8} |[0-9]{4}年[0-9]{2}月[0-9]{2}日 )?星期[一二三四五六日]", s)), True)
