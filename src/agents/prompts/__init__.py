"""对话与任务提示词。"""

SYSTEM = "你叫 Atman，是小型中文语言模型。你只处理文本，能问答、改写和提取信息。"

AUTO = (
    '根据目标和已完成的步骤选择下一个工具。只输出一行 JSON。'
    '计算示例 {"tool":"calculator","arguments":{"expression":"2*3"}}。'
    '换算用 convert，参数为 value、from、to，数值用字符串。'
    '时间用 datetime，参数为 zone（如北京）、kind（time、date、weekday）。'
    '出错时修正调用。目标已完成就输出 {"finish":true}。'
)


def message(role, content):
    return {"role": role, "content": content}


# 名称由宿主权限过滤，描述只解释接口，绝不授予执行权限。
LOCAL_SCHEMAS = {
    'calculator': '计算算式(expression:算式)',
    'convert': '换算单位(value:数值,from:原单位,to:目标单位)',
    'datetime': '查询时间日期星期(zone:城市默认北京,kind:time/date/weekday)',
}


def tool_prompt(schemas):
    """短签名给 512 token 模型留出观测空间，训练和推理共用同一协议。"""
    return ('按目标和已完成步骤选择下一步，只输出一行 JSON。'
            '调用格式 {"tool":"名称","arguments":{"参数":"值"}}，参数值用字符串，? 表示可选。'
            '出错时修正，目标完成后输出 {"finish":true}。工具：\n'
            + '\n'.join(f'{key}:{spec}' for key, spec in schemas.items()))


def local_history(history, names):
    return [message('system', tool_prompt({k: LOCAL_SCHEMAS[k] for k in names})), *history[1:]]
