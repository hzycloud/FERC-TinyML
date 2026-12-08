"""Draw new, exact numbered diagrams; does not edit a supplied photograph."""
import csv
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/assets'
FONT = 'C:/Windows/Fonts/msyh.ttc'
# All modules stay beside the breadboard. Each entry is a separate jumper.
NETS = [
    (3, '#168344', 'DAP DIO', 'STM32 TMS / PA13', ''),
    (5, '#7948B5', 'DAP CLK', 'STM32 TCK / PA14', ''),
    (7, '#222222', 'DAP GND', 'STM32 GND', 'h7：INA226 GND'),
    (9, '#BA6B00', 'DAP RST（可选）', 'STM32 RST（可选）', ''),
    (13, '#C52D36', 'STM32 3V3', 'INA226 VCC', ''),
    (17, '#205FC7', 'STM32 B6 / PB6', 'INA226 SCL', ''),
    (21, '#007F86', 'STM32 B7 / PB7', 'INA226 SDA', ''),
]


def text(draw, xy, value, size=32, color='#16263D', anchor='la'):
    draw.text(xy, value, font=ImageFont.truetype(FONT, size), fill=color, anchor=anchor)


def grid(draw, start_x, start_y, pitch, row_pitch, columns):
    selected = {f'{r}{c}': color for c, color, *_ in NETS for r in ('j', 'f')}
    selected['h7'] = '#222222'
    rows = 'jihgf' if columns == 24 else 'jihgfedcba'
    ys = {r: start_y + i * row_pitch + (70 if i >= 5 else 0)
          for i, r in enumerate(rows)}
    for c, color, *_ in NETS:
        x = start_x + (c - 1) * pitch
        draw.rounded_rectangle((x-19, ys['j']-22, x+19, ys['f']+22),
                               radius=16, fill='#E8EDF2', outline=color, width=2)
    for c in range(1, columns+1):
        x = start_x + (c-1) * pitch
        text(draw, (x, start_y-55), str(c), 25 if columns == 24 else 22, anchor='mm')
        text(draw, (x, max(ys.values())+50), str(c), 25 if columns == 24 else 22, anchor='mm')
        for r, y in ys.items():
            key = f'{r}{c}'
            color = selected.get(key)
            radius = 15 if color else 8
            draw.ellipse((x-radius, y-radius, x+radius, y+radius),
                         fill=color or '#FFFFFF', outline=color or '#A7B1BD', width=2)
    for r, y in ys.items():
        text(draw, (start_x-70, y), r, 36, anchor='mm')
        text(draw, (start_x+(columns-1)*pitch+70, y), r, 36, anchor='mm')
    return ys


def rails(draw, y, prefix):
    # Fifty holes in ten groups of five, as on the pictured 830-hole layout.
    for offset, sign, color in ((0, '-', '#276EBE'), (70, '+', '#C52D36')):
        text(draw, (130, y+offset), prefix+sign, 30, color, 'mm')
        for i in range(50):
            x = 348 + i*54 + (i//5)*54
            draw.ellipse((x-8, y+offset-8, x+8, y+offset+8),
                         fill='white', outline='#A7B1BD', width=2)
            if offset == 0:
                text(draw, (x, y-29), str(i+1), 16, '#667587', 'mm')
        draw.line((300, y+offset+20, 3545, y+offset+20), fill=color, width=4)


def table(draw, x, y, width, row_height):
    cuts = [x, x+int(width*.12), x+int(width*.44), x+int(width*.77), x+width]
    headers = ['编号', 'j 孔插这根线', 'f 孔插这根线', '另外一根']
    draw.rounded_rectangle((x, y, x+width, y+row_height*8), radius=16, fill='#F0F4F8')
    draw.rectangle((x, y, x+width, y+row_height), fill='#173D70')
    for i, h in enumerate(headers):
        text(draw, (cuts[i]+18, y+row_height/2), h, 32, 'white', 'lm')
    for i, (c, color, top, bottom, extra) in enumerate(NETS, 1):
        yy = y+i*row_height
        draw.line((x, yy, x+width, yy), fill='#D1DAE4', width=2)
        cells = [str(c), f'j{c} ← {top}', f'f{c} ← {bottom}', extra or '留空']
        for k, value in enumerate(cells):
            text(draw, (cuts[k]+18, yy+row_height/2), value,
                 30 if width < 2500 else 36, color if k == 0 else '#16263D', 'lm')


def render_full():
    im = Image.new('RGB', (3840, 2300), 'white')
    d = ImageDraw.Draw(im)
    text(d, (140, 55), '全板孔位图：按你照片的方向摆放', 62)
    text(d, (140, 150), '左边是 1，右边是 63；上半区 j → f，下半区 e → a。彩色孔才插线，其余全部空着。', 36)
    text(d, (140, 230), '模块放在面包板旁边；母对公杜邦线：母头接模块针脚，公头插图中指定孔。', 34)
    d.rounded_rectangle((85, 315, 3755, 1390), radius=35, fill='#F6F7F9', outline='#AAB4BF', width=3)
    rails(d, 370, 'U')
    ys = grid(d, 240, 550, 54, 46, 63)
    d.rounded_rectangle((160, ys['f']+35, 3670, ys['e']-35), radius=9, fill='#D9E1E9')
    text(d, (2100, (ys['f']+ys['e'])/2), '中间槽：上下两半不相通', 28, '#4B5C70', 'mm')
    rails(d, 1235, 'L')
    text(d, (140, 1420), '四条长电源排全部留空。本图 U/L 电源孔编号为自编，实际接线只用 f–j 区。', 32)
    table(d, 140, 1500, 3560, 72)
    text(d, (140, 2120), '例：j3 和 f3 在面包板内部相通，因此 DAP DIO 与 STM32 TMS 会连起来，无需另加短接线。', 33)
    text(d, (140, 2190), '先断电接线。电池、ICM-20948，以及 INA226 的 IN+ / IN− / VBS / ALERT 本次均留空。', 33, '#A32E2E')
    return im


def render_zoom():
    im = Image.new('RGB', (2400, 1740), 'white')
    d = ImageDraw.Draw(im)
    text(d, (100, 45), '照着插：只用面包板左上方这些孔', 58)
    text(d, (100, 140), '先找到照片上方的 j 行；数字从左向右增大。本图是 1–24 列放大。', 32)
    d.rounded_rectangle((100, 240, 2310, 735), radius=26, fill='#F6F7F9', outline='#AAB4BF', width=3)
    grid(d, 240, 340, 82, 72, 24)
    text(d, (100, 775), '下表每行用两根杜邦线，分别插 j 孔和 f 孔；7 号这一行再加一根插 h7。', 32)
    table(d, 100, 850, 2200, 77)
    text(d, (100, 1510), 'USB 线 1：电脑 → STM32 的 USB TO UART；USB 线 2：电脑 → DAP。', 31)
    text(d, (100, 1570), 'DAP 的 3V3/5V 不接；STM32 的 USB DEVICE 不接；所有长电源排留空。', 31)
    text(d, (100, 1630), 'INA226 当前只是通信预接线：现有固件尚未读取它，不能据此测功耗。', 31, '#A32E2E')
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_holes = {f'{r}{c}' for r in 'abcdefghij' for c in range(1, 64)}
    all_holes |= {f'{p}{s}{c}' for p in ('U', 'L') for s in ('+', '-') for c in range(1, 51)}
    assert len(all_holes) == 830
    wires = [(top, f'j{c}', str(c)) for c, _, top, _, _ in NETS]
    wires += [(bottom, f'f{c}', str(c)) for c, _, _, bottom, _ in NETS]
    wires.append(('INA226 GND', 'h7', '7'))
    assert len(wires) == len({hole for _, hole, _ in wires}) == 15
    assert all(hole in all_holes and hole[1:] == net for _, hole, net in wires)
    paths = []
    for name, picture in [('breadboard_all_holes_2026-11-11.png', render_full()),
                          ('breadboard_wiring_zoom_2026-11-11.png', render_zoom())]:
        path = OUT/name
        picture.save(path)
        paths.append(path)
    path = OUT/'breadboard_wires_2026-11-11.csv'
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['module_pin', 'breadboard_hole', 'internal_group'])
        writer.writerows(sorted(wires, key=lambda row: (int(row[2]), row[1])))
    paths.append(path)
    print(json.dumps({'status': 'PASS_DRAWING_COORDINATES', 'terminal_holes': 630,
                      'rail_holes': 200, 'unique_wire_endpoints': len(wires),
                      'artifacts': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in paths}}, indent=2))


if __name__ == '__main__':
    main()
