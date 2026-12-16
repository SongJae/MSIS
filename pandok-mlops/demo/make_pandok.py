"""원본영상(공개 DOTA 샘플)에서 '그림판 스타일' 판독영상을 합성한다.
- 원본 일부를 화면 캡처하듯 잘라 축소
- 빨간 손그림 박스·원, 빨간 주기(한글)·지시선
- 상단 판독 정보 띠
- JPEG 재압축
정답(GT) 박스를 원본 좌표로 저장해 역추출 정확도 측정에 쓴다.
"""
import json, random
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont

random.seed(7)
SRC = '/home/claude/dl/dota_demo.jpg'
FONT = '/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc'
orig = Image.open(SRC).convert('RGB')

# 캡처 영역(원본 좌표)과 축소 배율
CX0, CY0, CX1, CY1 = 140, 250, 1540, 1430
S = 0.72
HEADER = 54
cap = orig.crop((CX0, CY0, CX1, CY1))
cw, ch = int(cap.width * S), int(cap.height * S)
cap = cap.resize((cw, ch), Image.LANCZOS)
canvas = Image.new('RGB', (cw, ch + HEADER), (30, 30, 30))
canvas.paste(cap, (0, HEADER))
d = ImageDraw.Draw(canvas)

def o2p(x, y):  # 원본 좌표 -> 판독영상 좌표
    return ((x - CX0) * S, (y - CY0) * S + HEADER)

RED = (235, 20, 20)
def jitter_line(p, q, w=3):
    n = 6
    pts = []
    for i in range(n + 1):
        t = i / n
        x = p[0] + (q[0] - p[0]) * t + random.uniform(-1.2, 1.2)
        y = p[1] + (q[1] - p[1]) * t + random.uniform(-1.2, 1.2)
        pts.append((x, y))
    d.line(pts, fill=RED, width=w, joint='curve')

def hand_box(x0, y0, x1, y1):
    a, b = o2p(x0, y0), o2p(x1, y1)
    c = [(a[0], a[1]), (b[0], a[1]), (b[0], b[1]), (a[0], b[1])]
    for i in range(4):
        p, q = c[i], c[(i + 1) % 4]
        # 그림판처럼 모서리를 살짝 넘겨 그림
        jitter_line((p[0] - (2 if i == 0 else 0), p[1]), q)

font = ImageFont.truetype(FONT, 26, index=1)
font_s = ImageFont.truetype(FONT, 20, index=1)

# (원본좌표 박스, 주기, 주기 위치 방식)
gt = [
    {'box': [170, 818, 618, 942], 'text': '① 버스 주기 8대', 'label': 'bus_group', 'mode': 'above'},
    {'box': [180, 295, 405, 610], 'text': '② 승용차 주차구역', 'label': 'car_parking', 'mode': 'leader', 'tp': (165, 690)},
    {'box': [482, 292, 1165, 612], 'text': '③ 본관 건물', 'label': 'building', 'mode': 'inside'},
    {'box': [168, 1243, 442, 1402], 'text': '④ 창고', 'label': 'warehouse', 'mode': 'above'},
    {'box': [1290, 278, 1482, 398], 'text': '⑤ 버스 5대', 'label': 'bus_group', 'mode': 'leader', 'tp': (1180, 1000)},
]
for g in gt:
    x0, y0, x1, y1 = g['box']
    hand_box(x0, y0, x1, y1)
    a, b = o2p(x0, y0), o2p(x1, y1)
    if g['mode'] == 'above':
        tx, ty = a[0] + 4, a[1] - 34
    elif g['mode'] == 'inside':
        tx, ty = a[0] + 12, a[1] + 8
    else:
        tp = o2p(*g['tp'])
        tx, ty = tp
        # 지시선: 주기 -> 박스 모서리
        anchor = (a[0], b[1]) if tx < a[0] + 50 else (a[0] + (b[0] - a[0]) / 2, b[1])
        jitter_line((tx + 40, ty), anchor, w=2)
    d.text((tx, ty), g['text'], font=font, fill=RED)
    g['text_xy'] = [tx, ty]

# 원 표기 (적색 차량)
cx, cy = o2p(196, 551)
r = 22
d.ellipse((cx - r, cy - r, cx + r, cy + r), outline=RED, width=3)
d.text((cx + r + 6, cy - 14), '적색차량', font=font_s, fill=RED)
gt.append({'box': [196 - r / S, 551 - r / S, 196 + r / S, 551 + r / S], 'text': '적색차량', 'label': 'vehicle', 'mode': 'circle'})

# 상단 판독 정보 띠
d.text((14, 12), '판독결과  |  지역: [○○ 일대]  |  촬영: [YYYY.MM.DD]  |  판독관: [○○○]', font=font_s, fill=(240, 240, 240))

canvas.save('pandok_raw.png')
# JPEG 재압축(배포·캡처 과정 열화 모사)
canvas.save('pandok.jpg', quality=82)
orig.save('orig.png')
json.dump({'gt': gt, 'capture': [CX0, CY0, CX1, CY1], 'scale': S, 'header': HEADER}, open('gt.json', 'w'), ensure_ascii=False, indent=1)
print(canvas.size)
