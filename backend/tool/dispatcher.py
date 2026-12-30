from collections.abc import Callable
import inspect

from pydantic import BaseModel, Field, ValidationError, create_model

from backend.models import ToolCall
from docstring_parser import Docstring, parse
from dataclasses import dataclass, field
from typing import Any, get_type_hints
import json


@dataclass
class ToolCallRequest:
    tool_call_id: str = ""
    name: str = ""
    params: str = "{}"


@dataclass
class ToolOutput:
    """工具的文本 + 结构化结果。

    text       → 回灌给模型的正文
    structured → 给观测/评测/程序消费，**不进模型上下文**

    dispatcher 只透传 structured，**不解释里面的键** —— 键名由各工具自己声明：
    知识检索用 {"chunk_ids": [...]}，将来的外部搜索可以用 {"urls": [...]}，
    数据库检索可以用 {"row_count": n, "table": "..."}。加新工具族时 dispatcher 零改动。

    约束：structured 只放摘要级原始类型（id 列表、URL、计数），**不放正文** ——
    它会被带进事件流（tool_result 事件）并落进 trace 文件，正文只该走 trace 的
    tool_output 字段。

    text 与 structured 刻意分开：把 id 列表混进给模型看的正文会白烧 token，
    还会诱导模型在答案里复述 id。
    """

    text: str = ""
    structured: dict[str, Any] = field(default_factory=dict)


@dataclass
class ToolCallResult:
    tool_call_id: str = ""
    name: str = ""
    succeeded: bool = False  # 是否调用成功
    content: str = ""  # 工具调用结果（回灌给模型的文本）
    error_msg: str = ""  # 工具调用失败时的响应消息
    deduped: bool = False
    # 工具自报的结构化结果，dispatcher 原样透传。空 = 该工具没有结构化产出。
    # 评测侧的 doc_recall / ctx_recall 就靠这里的 chunk_ids —— 片段头里只有文档
    # title、没有 id，从正文反解析是反推不出来的。
    structured: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _RegisteredTool:
    name: str
    func: Callable[..., Any]
    description: str
    args_model: type[BaseModel]
    parameter_schema: dict[str, Any]


def build_tool_call_request(tool_call: ToolCall) -> ToolCallRequest:
    return ToolCallRequest(
        tool_call_id=tool_call.id, name=tool_call.name, params=tool_call.arguments
    )


INTERNAL_PARAMS = frozenset({"max_chars"})


class ToolDispatcher:
    def __init__(self):
        self._tools: dict[str, _RegisteredTool] = {}

    def register(self, func=None, *, name=None):
        if func is None:

            def decorator(f):
                self._add_tool(f, name)
                return f

            return decorator
        self._add_tool(func, name)
        return func

    def _add_tool(self, func, name: str | None) -> None:
        """注册的唯一入口：校验通过才登记（装饰器写法与直接调用都走这里）。"""
        func_name = name or func.__name__
        doc = _validate_tool_definition(func, func_name)
        args_model = _build_args_model(func, doc)
        parameter_schema = _clean_schema(args_model)
        registered_tool = _RegisteredTool(
            name=func_name,
            func=func,
            description=(doc.description or "").strip(),
            args_model=args_model,
            parameter_schema=parameter_schema,
        )
        self._tools[func_name] = registered_tool

    def dispatch(self, request: ToolCallRequest) -> ToolCallResult:
        tool_call_id = request.tool_call_id
        func_name = request.name
        if func_name not in self._tools:
            return ToolCallResult(
                tool_call_id=tool_call_id,
                name=func_name,
                succeeded=False,
                error_msg=f"未能找到tool:{func_name}",
            )
        registered_tool = self._tools.get(func_name)
        func = registered_tool.func
        if not (request.params or "").strip():
            parameters_json = {}
        else:
            try:
                parameters_json = json.loads(request.params)
            except json.JSONDecodeError:
                return ToolCallResult(
                    tool_call_id=tool_call_id,
                    name=func_name,
                    succeeded=False,
                    error_msg=f"工具调用参数不是合法的 JSON 字符串",
                )
        
        if not isinstance(parameters_json, dict):
            return ToolCallResult(
                tool_call_id=tool_call_id,
                name=func_name,
                succeeded=False, 
                error_msg=f"工具调用参数不是合法的 JSON 对象",
            )

        try:
            validated =  registered_tool.args_model.model_validate(parameters_json)
        except ValidationError as e:
            return ToolCallResult(
                tool_call_id=tool_call_id,
                name=func_name,
                succeeded=False,
                error_msg=_format_validation_error(e),
            )
        
        validated_kwargs = {
            k: getattr(validated, k) for k in registered_tool.args_model.model_fields
        }   
        # 这里**不**做任何预算注入：单次输出预算由各工具自己的默认预算决定
        # （知识检索是 settings.knowledge_max_chars），调度层不参与。
        # 曾经有过"dispatcher 给工具塞 max_chars"的隐式约定，代价是每个工具都必须
        # 记得声明这个参数，忘一个就在运行期变成 TypeError（而报错看起来像参数写错）；
        # 模型硬塞的同名参数也会在这里被 properties 过滤丢掉 —— 它不在 schema 里。
        raw = func(**validated_kwargs)
        # 三种返回形状归一到一个契约上：
        #   ToolOutput → text + structured
        #   str        → text，structured 为空
        #   其他/None  → 转成字符串，绝不让 None 流进 content
        #     （content 声明是 str，None 会在后续 len()/切片处炸成无关的 TypeError）
        if isinstance(raw, ToolOutput):
            content = raw.text
            structured = dict(raw.structured)
        elif isinstance(raw, str):
            content = raw
            structured = {}
        else:
            content = "" if raw is None else str(raw)
            structured = {}
        return ToolCallResult(
            tool_call_id=tool_call_id,
            name=func_name,
            content=content,
            succeeded=True,
            structured=structured,
        )

    def build_schema(self) -> list[dict]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameter_schema,
                },
            }
            for tool in sorted(self._tools.values(), key=lambda t: t.name)
        ]


def _validate_tool_definition(func, func_name: str) -> Docstring:
    """注册期校验：宁可在 import 时炸，也不要等到模型调用它时才失败。

    为什么"没有 description"必须拦在注册期：工具 description 是模型选择工具的
    唯一依据（`tools=` 里描述"何时用它"的就只有这一个字段）。空 description 的工具
    在 schema 里是一张白纸，模型不可能可靠地选中它 —— 这是**配置错误**，
    不是运行期偶发故障，所以要在注册那一刻就暴露，而不是每次调用都返回一句
    "工具执行失败"，让模型和人都以为是自己参数写错了。

    判定用 `doc.description` 而不是 `func.__doc__`，两个原因：
      1. docstring_parser 会把第一个段落之后的 `Args:` / `Returns:` 段从
         description 里剥掉 —— 只有 `Returns:` 段的 docstring，description 是 None，
         它同样进不了 schema，属于同一类错误；
      2. 纯空白的 docstring 会解析出 `'  '`（真值判定为真），必须 strip 后再比。
    """
    doc: Docstring = parse(func.__doc__ or "")
    if (doc.description or "").strip():
        return doc

    raw = (func.__doc__ or "").strip()
    shown = repr(raw[:60]) if raw else "<没有 docstring>"
    raise ValueError(
        f"工具 {func_name!r} 缺少 docstring 描述，拒绝注册。\n"
        f"  要求：函数 docstring 的第一段写明「做什么 / 何时用 / 何时不用」，"
        f"它会原样成为模型看到的 description。\n"
        f"  实际：{shown}"
    )


def _build_args_model(func, doc: Docstring) -> type[BaseModel]:
    sig = inspect.signature(func)
    type_hints = get_type_hints(func, include_extras=True)

    doc_param_descs = {p.arg_name: p.description for p in doc.params}

    field_defs: dict[str, Any] = {}
    for param_name, param in sig.parameters.items():
        # 1) 跳过 *args / **kwargs 以及隐藏的内部参数（如 max_chars）
        if param.kind in (
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        ):
            continue
        if param_name in INTERNAL_PARAMS:
            continue

        # 2) 取类型注解（没写注解则兜底 Any）
        annotation = type_hints.get(param_name, Any)
        desc = doc_param_descs.get(param_name, None)

        # 3) 判断是否必填：必须用 `is inspect.Parameter.empty`，绝不能用 `is None`！
        #    因为 `x: int | None = None` 的默认值就是 None，它是可选参数，不是必填。
        if param.default is inspect.Parameter.empty:
            field_defs[param_name] = (annotation, Field(..., description=desc))
        else:
            field_defs[param_name] = (
                annotation,
                Field(default=param.default, description=desc),
            )

    args_model = create_model(f"{func.__name__}_Args", **field_defs)
    return args_model


def _clean_schema(args_model: type[BaseModel]) -> dict[str, Any]:

    def _recursive_clean(mapping: dict[str, Any]) -> None:
        for v in mapping.values():
            if not isinstance(v, dict):
                continue
            if isinstance(v.get("title"), str):
                del v["title"]
            if isinstance(v.get("properties"), dict):
                _recursive_clean(v["properties"])
            if isinstance(v.get("$defs"), dict):
                _recursive_clean(v["$defs"])

    """把 pydantic 的 schema 里多余的字段去掉，留下模型定义的部分。"""
    schema = args_model.model_json_schema()
    properties = schema.get("properties", {})
    if "title" in schema:
        del schema["title"]
    if "$defs" in schema:
        _recursive_clean(schema["$defs"])
    _recursive_clean(properties)
    schema.setdefault("required", [])
    return schema


def _format_validation_error(e: ValidationError) -> str:
    """把 pydantic 的 ValidationError 转成一行字符串，方便回灌给模型。"""
    err_msg = "; ".join(
        f"{'.'.join(str(loc) or "params" for loc in err['loc'])}: {err['msg']}"
        for err in e.errors()
    )
    return err_msg + "\n请修正上述参数后重新调用工具"


dispatcher = ToolDispatcher()
