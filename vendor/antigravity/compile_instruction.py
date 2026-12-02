"""Translate one instruction to the G2 task schema using a Gemini endpoint."""

import argparse
import json
import os
from pathlib import Path
import re
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from verify_run import REQUIRED_PHASES


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def compile_instruction(instruction, model, base_url):
    parsed = urlsplit(base_url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Gemini endpoint must be an HTTPS origin without embedded credentials")
    if parsed.query or parsed.fragment or not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
        raise ValueError("Use a Gemini model ID and an HTTPS origin without query parameters")
    key = os.environ["GEMINI_API_KEY"]
    schema = {
        "type": "OBJECT",
        "properties": {
            "supported": {"type":"BOOLEAN"},
            "robot_id": {"type":"STRING"},
            "asset": {"type":"STRING"},
            "target_g": {"type":"NUMBER"},
            "phases": {"type":"ARRAY","items":{"type":"STRING","enum":list(REQUIRED_PHASES)}},
            "missing": {"type":"ARRAY","items":{"type":"STRING"}},
        },
        "required": ["supported","robot_id","asset","target_g","phases","missing"],
    }
    request = {
        "systemInstruction":{"parts":[{"text":(
            "Compile the user request into a simulation task. The only qualified scene and skills "
            "are for a G2 g2crsb90d robot weighing 1.25 g of inert simulated particles on an XPR204E. "
            "The complete phase list in required order is "
            + ", ".join(REQUIRED_PHASES)
            + ". Treat right wrist rotation as tilting the gripped vial. If the user asks for a "
              "different robot, fixture, physical sample amount or operation, report supported=false "
              "and give the missing requirements. Use robot_id=g2crsb90d and asset=xpr204e when supported. "
              "Emit a structured phase plan. Do not emit coordinates, code or commands."
        )}]},
        "contents":[{"role":"user","parts":[{"text":instruction}]}],
        "generationConfig":{"responseMimeType":"application/json","responseSchema":schema},
    }
    endpoint = base_url.rstrip("/") + f"/v1beta/models/{model}:generateContent"
    call = Request(endpoint, json.dumps(request).encode(),
                   {"Content-Type":"application/json","x-goog-api-key":key})
    try:
        with build_opener(NoRedirect()).open(call, timeout=45) as response:
            body = json.loads(response.read(1_000_000))
    except HTTPError as exc:
        raise RuntimeError(f"Gemini gateway returned HTTP {exc.code}") from None
    parts = body["candidates"][0]["content"]["parts"]
    plan = json.loads("".join(p.get("text","") for p in parts if not p.get("thought")))
    if not plan.get("supported"):
        raise ValueError("Unsupported request. Missing: " + ", ".join(plan.get("missing", [])))
    if plan["robot_id"]!="g2crsb90d" or plan["asset"]!="xpr204e" or plan["target_g"]!=1.25:
        raise ValueError("Plan selected a robot or asset outside the configured task")
    if tuple(plan["phases"]) != REQUIRED_PHASES:
        raise ValueError("The plan failed the ordered physical-step validation")
    plan.update(source="gemini_generate_content", instruction=instruction,
                requested_model=model, model_version=body.get("modelVersion"))
    return plan


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--instruction", required=True)
    p.add_argument("--base-url", default="https://generativelanguage.googleapis.com")
    p.add_argument("--model", required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    plan = compile_instruction(args.instruction,args.model,args.base_url)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(plan,out,indent=2,ensure_ascii=False)
        out.write("\n")


if __name__ == "__main__":
    main()
