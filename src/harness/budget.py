"""所有子任务共用的执行预算。恢复时继承已使用的次数和 token。"""

from time import monotonic

from .executor import ToolError


class Budget:
    def __init__(self, usage, seconds, cancel=None, max_steps=4):
        self.usage = usage
        self.deadline = monotonic() + seconds
        self.cancel = cancel
        self.max_steps = max_steps

    def remaining(self):
        return self.deadline - monotonic()

    def is_set(self):
        # 与推理端使用的 Event 接口一致，逐 token 检测停止和超时。
        return self.remaining() <= 0 or bool(self.cancel and self.cancel.is_set())

    def check(self):
        if self.cancel and self.cancel.is_set():
            raise ToolError("cancelled", "任务已取消。")
        if self.remaining() <= 0:
            raise ToolError("timeout", "任务已超时。")

    def authorize_step(self, completed):
        self.check()
        if completed >= self.max_steps or self.usage["attempts"] >= self.max_steps + 2:
            raise ToolError("step_limit", "已达到任务步骤或调用上限。")
        self.usage["attempts"] += 1

    def generate(self, generate, messages):
        from .inference import bounded_generate

        self.check()
        limit = min(128, 512 - self.usage["tokens"])
        if limit <= 0 or self.usage["decisions"] >= self.max_steps + 2:
            raise ToolError("model_limit", "已达到模型决策或生成上限。")
        self.usage["decisions"] += 1
        # 中断时无法取得完整的计数，保守地扣除本次预留量。
        try:
            reply = bounded_generate(generate, messages, limit, self)
        except (InterruptedError, KeyboardInterrupt):
            self.usage["tokens"] += limit
            raise
        used = reply.get("generated_tokens", limit)
        if type(used) is not int or not 0 <= used <= limit:
            raise ToolError("model_limit", "模型输出超出本次生成预算。")
        self.usage["tokens"] += used
        self.check()
        return reply
