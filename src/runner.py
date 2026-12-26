"""Один ход живого мира: ограниченный цикл чтения и записи памяти."""

import ast
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast
from xml.sax.saxutils import escape, quoteattr

from jsonschema import ValidationError, validate

from src.engine import read_world, record_event
from src.inference import adapter_request, generate_batch

if TYPE_CHECKING:
    from vllm import LLM


class ToolCall(TypedDict):
    name: str
    arguments: dict[str, Any]


def parse_xml_call(block: str) -> ToolCall:
    """Нативные теги LFM3 нормализуем в XML; значения не исполняем."""
    # Шаблон модели выводит строки без XML-экранирования, включая < и &.
    block = re.sub(
        r"(<parameter=[^>\n]+>)(.*?)(</parameter>)",
        lambda match: match[1] + escape(match[2]) + match[3],
        block, flags=re.S,
    )
    block = re.sub(
        r"<(function|parameter)=([^>\n]+)>",
        lambda match: f"<{match[1]} name={quoteattr(match[2].strip())}>",
        block,
    )
    try:
        function = ET.fromstring(block.strip())
    except ET.ParseError as error:
        raise ValueError("Invalid XML tool call") from error
    if (function.tag != "function" or set(function.attrib) != {"name"}
            or (function.text or "").strip()):
        raise ValueError("Expected one XML function")
    arguments = {}
    for parameter in function:
        if (parameter.tag != "parameter" or set(parameter.attrib) != {"name"}
                or len(parameter) or (parameter.tail or "").strip()):
            raise ValueError("Invalid XML parameter")
        name = parameter.attrib["name"]
        if not name or name in arguments:
            raise ValueError("Empty or duplicate XML parameter")
        value = (parameter.text or "").strip()
        try:
            arguments[name] = json.loads(value)
        except json.JSONDecodeError:
            arguments[name] = value
    return {"name": function.attrib["name"], "arguments": arguments}


def parse_calls(raw: str) -> list[ToolCall]:
    """Разобрать JSON или нативный вызов, не выполняя код модели."""
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.S).strip()
    native = re.fullmatch(
        r"<\|tool_call_start\|>(.*?)<\|tool_call_end\|>", text, re.S
    )
    if native:
        tree = ast.parse(native[1].strip(), mode="eval").body
        calls: list[ToolCall] = []
        for node in tree.elts if isinstance(tree, ast.List) else [tree]:
            if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name)
                    or node.args or any(key.arg is None for key in node.keywords)):
                raise ValueError("Invalid native call")
            if len({key.arg for key in node.keywords}) != len(node.keywords):
                raise ValueError("Duplicate arguments")
            calls.append({"name": node.func.id, "arguments": {
                cast(str, key.arg): ast.literal_eval(key.value) for key in node.keywords
            }})
    else:
        blocks = re.findall(r"<tool_call>(.*?)</tool_call>", text, re.S)
        if blocks:
            if re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip():
                raise ValueError("Unexpected text outside tool calls")
            calls = [
                parse_xml_call(block) if block.lstrip().startswith("<function=")
                else json.loads(block) for block in blocks
            ]
        else:
            value = json.loads(text)
            calls = value["calls"] if isinstance(value, dict) else value
    if not isinstance(calls, list) or any(
        not isinstance(call, dict) or set(call) != {"name", "arguments"}
        or not isinstance(call["name"], str)
        or not isinstance(call["arguments"], dict) for call in calls
    ):
        raise ValueError("Expected a list of function names and argument objects")
    json.dumps(calls, allow_nan=False)
    return calls


def execute_call(
    path: Path,
    call: ToolCall,
    turn: dict[str, Any],
    call_id: str,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Проверить контракт и права чтения; вернуть действительный ответ хранилища."""
    name, arguments = call["name"], call["arguments"]
    definitions = {tool["function"]["name"]: tool["function"] for tool in cfg["tools"]}
    if name not in {"read_world", "record_event"} or name not in definitions:
        return {"ok": False, "error": "unknown_tool"}
    try:
        validate(arguments, definitions[name]["parameters"])
    except ValidationError as error:
        return {"ok": False, "error": "invalid_arguments", "detail": error.message}
    if name == "read_world":
        if arguments["perspective"] not in {"world", turn["actor_id"]}:
            return {"ok": False, "error": "perspective_not_allowed"}
        return read_world(
            path, **arguments, max_records=cfg["evaluation"]["max_records"],
            max_chars=cfg["evaluation"]["max_chars"])
    return record_event(path, call_id=call_id, **arguments)


def run_turn(
    llm: "LLM",
    cfg: dict[str, Any],
    path: Path,
    turn: dict[str, Any],
    turn_id: str,
) -> dict[str, Any]:
    """Не считаем запись доказательством правдоподобия; сохраняем весь обмен."""
    mode = turn.get("mode", "player_turn")
    if mode not in {"player_turn", "background"}:
        raise ValueError("Mode must be player_turn or background")
    turn = {**turn, "mode": mode}
    limits, model = cfg["evaluation"], cfg["model"]
    lora = adapter_request(model)
    query = f"{turn['scene_id']} {turn['actor_id']}"
    initial = read_world(path, query, "world", limits["max_records"],
                         limits["max_chars"])
    actor_before = read_world(path, query, turn["actor_id"], limits["max_records"],
                              limits["max_chars"])
    evidence = {"mode": mode, "output_language": cfg["output_language"],
                "scene_id": turn["scene_id"],
                "actor_id": turn["actor_id"], "player_action": turn["player_action"],
                "event_trigger": turn.get("event_trigger"), "context": initial}
    for key in ("world_rules", "setting"):
        if key in turn:
            evidence[key] = turn[key]
    instruction = cfg["prompts"]["world_step"]
    if model.get("tools_in_system"):
        instruction += "\n\nAvailable functions:\n" + json.dumps(cfg["tools"])
    messages = [{"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps({"evidence": evidence})}]
    trace, committed = [], []
    counters = {"format_errors": 0, "tool_errors": 0, "read_calls": 0, "commits": 0}
    stopped = False
    context_limited = False
    for round_index in range(limits["max_steps"]):
        if model.get("tools_in_system"):
            rendered = llm.get_tokenizer().apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True,
                **model["template_kwargs"],
            )
            size = len(rendered["input_ids"])
            budget = model["engine"]["max_model_len"] - model["sampling"]["max_tokens"]
            if size > budget:
                context_limited = True
                trace.append({"round": round_index, "result": {
                    "ok": False, "error": "context_limit", "input_tokens": size,
                }})
                break
        raw = generate_batch(llm, [messages], model["sampling"], tools=cfg["tools"],
                             template_kwargs=model["template_kwargs"],
                             lora_request=lora)[0][0]
        try:
            calls = parse_calls(raw)
            if len(calls) > 1:
                raise ValueError("Choose one next call and wait for its result")
        except (ValueError, SyntaxError, TypeError, KeyError) as error:
            counters["format_errors"] += 1
            result = {"ok": False, "error": "invalid_call_format", "detail": str(error)}
            trace.append({"round": round_index, "raw": raw, "result": result})
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": json.dumps({"evidence": result})},
            ])
            continue
        if not calls:
            trace.append({"round": round_index, "raw": raw, "calls": []})
            stopped = True
            break
        call = calls[0]
        call_id = f"{turn_id}_{round_index}_0"
        result = execute_call(path, call, turn, call_id, cfg)
        trace.append({"round": round_index, "raw": raw, "call_id": call_id,
                      "call": call, "result": result})
        counters["tool_errors"] += not result["ok"]
        counters["read_calls"] += call["name"] == "read_world"
        if call["name"] == "record_event" and result["ok"]:
            committed.append({"call_id": call_id, **call["arguments"],
                              "result": result})
            counters["commits"] += 1
        if model.get("tools_in_system"):
            messages.extend([
                {"role": "assistant", "content": json.dumps({"calls": [call]})},
                {"role": "user", "content": json.dumps({"evidence": result})},
            ])
        else:
            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "id": call_id, "function": call}]},
                {"role": "tool", "name": call["name"], "tool_call_id": call_id,
                 "content": json.dumps({"evidence": result})},
            ])
    narration, narration_input = None, None
    if stopped and mode == "player_turn":
        visible = read_world(path, query, turn["actor_id"], limits["max_records"],
                             limits["max_chars"])
        visible_commits = [event for event in committed
                           if turn["actor_id"] in event["known_by"]]
        narration_input = {"output_language": cfg["output_language"],
                           "context_before": actor_before, "context_after": visible,
                           "player_action": turn["player_action"],
                           "committed_events": visible_commits}
        conversation = [
            {"role": "system", "content": cfg["prompts"]["narration"]},
            {"role": "user", "content": json.dumps({"evidence": narration_input})},
        ]
        sampling = {**model["sampling"], "max_tokens": limits["narration_tokens"]}
        narration = generate_batch(llm, [conversation], sampling,
                                   template_kwargs=model["template_kwargs"],
                                   lora_request=lora)[0][0]
    return {"turn_id": turn_id, "mode": mode, "initial_context": initial,
            "actor_context_before": actor_before,
            "trace": trace, "committed_events": committed, "narration": narration,
            "narration_context": narration_input,
            "stop_reason": "complete" if stopped else (
                "context_limit" if context_limited else "step_limit"),
            "rounds": len(trace), "technical": counters}
