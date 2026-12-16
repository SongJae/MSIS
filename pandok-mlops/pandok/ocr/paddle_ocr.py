"""주기 글자 인식 — PaddleOCR PP-OCRv5 한국어 인식 모델 (Apache 2.0).

역추출에서 잘라낸 주기 크롭(한 줄 글자)을 읽는다. 검출 단계가 필요 없으므로 인식 모델(TextRecognition)만 쓴다.
폐쇄망: model_dir 에 반입한 모델 폴더를 지정한다(지정하지 않으면 PaddleX가 인터넷에서 받으려 함).

판독관 글씨(그림판 글꼴·손글씨)는 일반 문서와 달라, 역추출로 모은 크롭 수백 장을 검수해
미세조정하면 정확도가 오른다(PaddleOCR 공식 문서의 '텍스트 인식 모듈 학습' 절차 참고).
"""
from ..offline import enforce_offline, model_path

enforce_offline()


class KoreanOCR:
    def __init__(self, cfg: dict, device: str = "gpu:0"):
        from paddleocr import TextRecognition

        model_dir = model_path(cfg, cfg["models"]["paddleocr_rec_dir"])
        self.model = TextRecognition(model_name=cfg["ocr"]["model_name"], model_dir=str(model_dir), device=device)

    @staticmethod
    def _parse(res) -> tuple[str, float]:
        # PaddleOCR 3.x 결과 객체: res.json == {"res": {"rec_text": ..., "rec_score": ...}}
        d = getattr(res, "json", None) or res
        d = d.get("res", d) if isinstance(d, dict) else d
        return str(d.get("rec_text", "")), float(d.get("rec_score", 0.0))

    def read(self, image_paths: list[str], batch_size: int = 16) -> list[dict]:
        out = []
        for res in self.model.predict(input=image_paths, batch_size=batch_size):
            text, score = self._parse(res)
            out.append({"text": text, "score": score})
        return out
