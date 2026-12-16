"""주기 정규화 — Qwen3-VL-8B-Instruct (Apache 2.0), 폐쇄망 GPU 서버에서 vLLM으로 서빙.

입력: OCR 글자("⑤ 버스 5대") + 객체 주변 원본 크롭
출력: {"class": "bus", "count": 5, "no": 5, "attrs": {...}, "confidence": 0.0~1.0}

서버 기동(폐쇄망, 반입한 가중치 폴더 지정):
    bash mlops/serve_vllm.sh   (또는 vllm serve /opt/pandok/models/qwen3-vl/Qwen3-VL-8B-Instruct \
        --served-model-name qwen3-vl --port 8100 ...)

GPU가 없거나 서버가 내려가 있으면 RuleNormalizer(분류표 aliases 기반)로 대체할 수 있다.
"""
import base64
import json
import re

import cv2

from ..offline import enforce_offline

enforce_offline()

PROMPT = """당신은 위성영상 판독 결과를 표준 분류로 정리하는 도우미입니다.
판독관이 영상에 적은 주기(메모)와 해당 객체 주변 영상이 주어집니다.
아래 분류표의 name 중 하나를 고르고, 주기에 수량이 있으면 count에, 동그라미 번호가 있으면 no에 숫자로 적으세요.
주기에 있는 다른 정보(상태, 용도 등)는 attrs에 넣으세요. 확실하지 않으면 class를 "unknown"으로 하세요.
분류표: {taxonomy}
주기 원문: "{text}"
JSON으로만 답하세요."""

SCHEMA = {
    "type": "object",
    "properties": {
        "class": {"type": "string"},
        "count": {"type": ["integer", "null"]},
        "no": {"type": ["integer", "null"]},
        "attrs": {"type": "object"},
        "confidence": {"type": "number"},
    },
    "required": ["class", "count", "no", "attrs", "confidence"],
}


def _b64_jpeg(img_bgr, max_side=768):
    h, w = img_bgr.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1:
        img_bgr = cv2.resize(img_bgr, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return base64.b64encode(buf.tobytes()).decode()


class QwenNormalizer:
    def __init__(self, cfg: dict, taxonomy: dict):
        from openai import OpenAI

        c = cfg["normalize"]
        self.client = OpenAI(base_url=c["base_url"], api_key="EMPTY")  # 폐쇄망 내부 vLLM
        self.model = c["model"]
        self.names = [x["name"] for x in taxonomy["classes"]]
        self.tax_str = ", ".join(f'{x["name"]}({x["ko"]})' for x in taxonomy["classes"])

    def normalize(self, text: str, context_bgr) -> dict:
        msg = [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{_b64_jpeg(context_bgr)}"}},
            {"type": "text", "text": PROMPT.format(taxonomy=self.tax_str, text=text)},
        ]}]
        r = self.client.chat.completions.create(
            model=self.model, messages=msg, temperature=0.0, max_tokens=256,
            response_format={"type": "json_schema", "json_schema": {"name": "label", "schema": SCHEMA}},
        )
        try:
            out = json.loads(r.choices[0].message.content)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", r.choices[0].message.content, re.S)
            out = json.loads(m.group(0)) if m else {"class": "unknown", "count": None, "no": None, "attrs": {}, "confidence": 0}
        if out.get("class") not in self.names:
            out["class"] = "unknown"
        return out


class RuleNormalizer:
    """GPU 없이 쓰는 대체 정규화: 분류표 aliases 문자열 매칭 + 숫자 추출."""

    CIRCLED = {chr(0x2460 + i): i + 1 for i in range(20)}  # ①~⑳

    def __init__(self, taxonomy: dict):
        self.tax = taxonomy["classes"]

    def normalize(self, text: str, context_bgr=None) -> dict:
        t = text or ""
        no = next((v for k, v in self.CIRCLED.items() if k in t), None)
        m = re.search(r"(\d+)\s*(대|동|척|기|개)", t)
        count = int(m.group(1)) if m else None
        best, best_len = "unknown", 0
        for c in self.tax:
            for a in c["aliases"] + [c["ko"]]:
                if a in t and len(a) > best_len:
                    best, best_len = c["name"], len(a)
        return {"class": best, "count": count, "no": no, "attrs": {}, "confidence": 0.9 if best != "unknown" else 0.0}
