#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Defense-style PPT: cover + TOC + section dividers + metric cards + numbered figures."""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

NAVY  = RGBColor(0x1F, 0x38, 0x64)   # deep navy
GOLD  = RGBColor(0xBF, 0x90, 0x00)   # academic gold
BLUE  = RGBColor(0x2E, 0x5F, 0x8A)
DARK  = RGBColor(0x33, 0x33, 0x33)
GRAY  = RGBColor(0x6B, 0x72, 0x80)
RED   = RGBColor(0xC0, 0x39, 0x2B)
GREEN = RGBColor(0x1E, 0x7D, 0x32)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
LIGHT = RGBColor(0xF4, 0xF6, 0xF8)
GOLDBG= RGBColor(0xFB, 0xF5, 0xE6)

FONT = "Microsoft YaHei"
SW, SH = Inches(13.333), Inches(7.5)
PAGE = [0]
MEDIA = "results/media"

prs = Presentation()
prs.slide_width = SW
prs.slide_height = SH
BLANK = prs.slide_layouts[6]


def _f(run, size, bold=False, color=DARK, italic=False):
    f = run.font
    f.size = Pt(size); f.bold = bold; f.italic = italic
    f.color.rgb = color; f.name = FONT


def tb(slide, l, t, w, h, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(l, t, w, h)
    tf = box.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    return box, tf


def rect(slide, l, t, w, h, fill, round_=False):
    shp = MSO_SHAPE.ROUNDED_RECTANGLE if round_ else MSO_SHAPE.RECTANGLE
    sp = slide.shapes.add_shape(shp, l, t, w, h)
    sp.fill.solid(); sp.fill.fore_color.rgb = fill
    sp.line.fill.background(); sp.shadow.inherit = False
    return sp


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def header(slide, title):
    # top navy band
    rect(slide, 0, 0, SW, Inches(0.88), NAVY)
    # gold accent line
    rect(slide, 0, Inches(0.88), SW, Inches(0.05), GOLD)
    b, tf = tb(slide, Inches(0.55), Inches(0.08), Inches(12.3), Inches(0.72),
               anchor=MSO_ANCHOR.MIDDLE)
    r = tf.paragraphs[0].add_run(); r.text = title
    _f(r, 25, bold=True, color=WHITE)
    # small footer: page number
    PAGE[0] += 1
    fb, ftf = tb(slide, Inches(12.5), Inches(7.1), Inches(0.6), Inches(0.3))
    p = ftf.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
    r = p.add_run(); r.text = str(PAGE[0])
    _f(r, 10, color=GRAY)


def bullets(slide, items, l=Inches(0.6), t=Inches(1.35), w=Inches(12.1),
            h=Inches(5.5), size=16, gap=9):
    b, tf = tb(slide, l, t, w, h)
    first = True
    for text, level, color, bold in items:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = level; p.space_after = Pt(gap); p.space_before = Pt(2)
        glyph = "▪  " if (level == 0 and bold) else ("•  " if level == 0 else "–  ")
        r = p.add_run(); r.text = glyph
        _f(r, size, bold=True, color=GOLD if bold else GRAY)
        r2 = p.add_run(); r2.text = text
        _f(r2, size, bold=bold, color=color)


def metric_cards(slide, metrics, t=Inches(1.4), h=Inches(2.6)):
    """metrics: list of (number, unit, label). 4 cards max."""
    n = len(metrics)
    gap = Inches(0.3)
    total_w = Inches(12.1)
    card_w = (total_w - gap * (n - 1)) / n
    x = Inches(0.6)
    for num, unit, label in metrics:
        rect(slide, x, t, card_w, h, LIGHT, round_=True)
        rect(slide, x, t, card_w, Inches(0.07), GOLD)
        b, tf = tb(slide, x, t + Inches(0.35), card_w, Inches(1.1), anchor=MSO_ANCHOR.MIDDLE)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = num
        _f(r, 40, bold=True, color=NAVY)
        r2 = p.add_run(); r2.text = " " + unit
        _f(r2, 18, bold=True, color=NAVY)
        b2, tf2 = tb(slide, x, t + Inches(1.55), card_w, Inches(0.9), anchor=MSO_ANCHOR.MIDDLE)
        p2 = tf2.paragraphs[0]; p2.alignment = PP_ALIGN.CENTER
        r3 = p2.add_run(); r3.text = label
        _f(r3, 13, color=GRAY)
        x += card_w + gap


def cover():
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, SW, SH, NAVY)
    rect(s, 0, Inches(2.1), Inches(0.14), SH - Inches(2.1), GOLD)
    b, tf = tb(s, Inches(1.1), Inches(2.55), Inches(11.2), Inches(2.0))
    r = tf.paragraphs[0].add_run()
    r.text = "低延迟边缘大语言模型的自动驾驶超车决策"
    _f(r, 34, bold=True, color=WHITE)
    b2, tf2 = tb(s, Inches(1.1), Inches(4.55), Inches(11.2), Inches(1.0))
    r = tf2.paragraphs[0].add_run()
    r.text = "Low-Latency Edge LLM Tactical Decision-Making for Autonomous Overtaking"
    _f(r, 15, color=RGBColor(0xC9, 0xD3, 0xDE))
    # author block
    b3, tf3 = tb(s, Inches(1.1), Inches(6.15), Inches(11.4), Inches(1.1))
    for i, (n, sid, role) in enumerate(
            [("叶骏豪", "12632103", "系统与训练"), ("戴弘毅", "22527164", "实验与评测")]):
        p = tf3.paragraphs[0] if i == 0 else tf3.add_paragraph()
        r = p.add_run(); r.text = f"汇报人：{n}　学号：{sid}"
        _f(r, 15, color=RGBColor(0xC9, 0xD3, 0xDE))
        r2 = p.add_run(); r2.text = f"　　（{role}）"
        _f(r2, 13, color=GOLD)
    notes(s, "各位老师好，我汇报的题目是「低延迟边缘大语言模型的自动驾驶超车决策」。"
             "请各位老师批评指正。下面按背景、方法、结果、总结四个部分展开。")


def toc():
    s = prs.slides.add_slide(BLANK)
    header(s, "目录")
    items = [
        ("01", "研究背景", "自动驾驶决策的挑战与 LLM 的机遇"),
        ("02", "系统与方法", "两层架构 · 反事实数据 · LoRA 微调"),
        ("03", "实验结果", "零样本泛化 · 预判性时机 · 低延迟"),
        ("04", "总结与展望", "贡献 · 局限性 · 未来工作"),
    ]
    y = Inches(1.6)
    for num, title, desc in items:
        rect(s, Inches(0.9), y, Inches(11.5), Inches(1.15), LIGHT, round_=True)
        b, tf = tb(s, Inches(1.25), y + Inches(0.12), Inches(1.2), Inches(0.9), anchor=MSO_ANCHOR.MIDDLE)
        r = tf.paragraphs[0].add_run(); r.text = num
        _f(r, 30, bold=True, color=GOLD)
        b2, tf2 = tb(s, Inches(2.6), y + Inches(0.12), Inches(9.5), Inches(0.9), anchor=MSO_ANCHOR.MIDDLE)
        p = tf2.paragraphs[0]
        r = p.add_run(); r.text = title + "  "
        _f(r, 20, bold=True, color=NAVY)
        r2 = p.add_run(); r2.text = "· " + desc
        _f(r2, 14, color=GRAY)
        y += Inches(1.35)
    notes(s, "这是今天的目录，分四部分：研究背景、系统与方法、实验结果、总结与展望。"
             "右下角是我们的分工，两个人各负责一半，汇报时也按这个分工交替来讲。")


def division():
    """两人分工页：左右并列两张卡，各自 50% 工作量。"""
    s = prs.slides.add_slide(BLANK)
    header(s, "团队分工：两条主线，各承担 50%")
    cols = [
        ("叶骏豪　12632103", "系统与训练",
         ["两层时间尺度架构（LLM 战术层 + 20 Hz 控制层）",
          "反事实数据标注与数据集构建（1225 / 209 / 179）",
          "LoRA 微调与 short 输出改造（1.08 s → 0.59 s）",
          "模型选型实验（0.5B / 1.5B / 3B / 7B 对比）"],
         "闭环超车系统 · 数据与模型",
         "负责「怎么搭、怎么训」：从架构设计到数据流程再到模型微调，也包括选型实验。",
         [["职责", "架构 / 数据 / 训练 / 选型"],
          ["交付物", "1.5B-short 模型权重 + 训练流水线"],
          ["对应页面", "第 9–16 页（系统与方法）"]]),
        ("戴弘毅　22527164", "实验与评测",
         ["CARLA 闭环评测框架（10 场景 × 10 种子）",
          "公平基线复现（规则 stub / MLP 同控制层）",
          "延迟测量与全局俯视图、轨迹可视化",
          "统计显著性分析与消融实验"],
         "评测协议 · 基线与证据",
         "负责「怎么证明」：搭建闭环评测协议，复现规则和 MLP 基线，并完成延迟测量、可视化和统计分析。",
         [["职责", "评测协议 / 基线 / 测量 / 统计"],
          ["交付物", "100×3 闭环结果 + 基线代码 + 全部图表"],
          ["对应页面", "第 18–27 页（评测与结果）"]]),
    ]
    card_w = Inches(5.75)
    gap = Inches(0.6)
    for i, (who, role, items, tagline, note_txt, sub) in enumerate(cols):
        x = Inches(0.6) + i * (card_w + gap)
        y = Inches(1.35)
        rect(s, x, y, card_w, Inches(5.15), LIGHT, round_=True)
        rect(s, x, y, card_w, Inches(0.66), NAVY if i == 0 else GOLD, round_=True)
        b, tf = tb(s, x + Inches(0.25), y + Inches(0.05), card_w - Inches(0.5), Inches(0.56),
                   anchor=MSO_ANCHOR.MIDDLE)
        r = tf.paragraphs[0].add_run(); r.text = who + "　"
        _f(r, 16, bold=True, color=WHITE)
        r2 = tf.paragraphs[0].add_run(); r2.text = role
        _f(r2, 13, color=WHITE)
        # 50% bar
        b2, tf2 = tb(s, x + Inches(0.3), y + Inches(0.82), card_w - Inches(0.6), Inches(0.45))
        r = tf2.paragraphs[0].add_run(); r.text = "工作量占比　"
        _f(r, 12, color=GRAY)
        r = tf2.paragraphs[0].add_run(); r.text = "50%"
        _f(r, 15, bold=True, color=NAVY if i == 0 else GOLD)
        bar_w = card_w - Inches(0.6)
        rect(s, x + Inches(0.3), y + Inches(1.30), bar_w, Inches(0.16),
             RGBColor(0xD9, 0xDD, 0xE4))
        rect(s, x + Inches(0.3) + bar_w / 2, y + Inches(1.30), bar_w / 2, Inches(0.16),
             NAVY if i == 0 else GOLD)
        # items
        b3, tf3 = tb(s, x + Inches(0.3), y + Inches(1.65), card_w - Inches(0.6), Inches(2.8))
        for k, it in enumerate(items):
            p = tf3.paragraphs[0] if k == 0 else tf3.add_paragraph()
            p.space_after = Pt(7)
            r = p.add_run(); r.text = "▪  "
            _f(r, 12, bold=True, color=NAVY if i == 0 else GOLD)
            r2 = p.add_run(); r2.text = it
            _f(r2, 12.5, color=DARK)
        # tagline
        b4, tf4 = tb(s, x + Inches(0.3), y + Inches(3.55), card_w - Inches(0.6), Inches(0.45))
        p = tf4.paragraphs[0]
        r = p.add_run(); r.text = tagline
        _f(r, 12.5, bold=True, color=NAVY if i == 0 else GOLD)
        # 职责 / 交付物 / 对应页面
        b5, tf5 = tb(s, x + Inches(0.3), y + Inches(3.95), card_w - Inches(0.6), Inches(1.2))
        for k, (k1, v1) in enumerate(sub):
            p = tf5.paragraphs[0] if k == 0 else tf5.add_paragraph()
            p.space_after = Pt(3)
            r = p.add_run(); r.text = k1 + "："
            _f(r, 11.5, bold=True, color=GRAY)
            r2 = p.add_run(); r2.text = v1
            _f(r2, 11.5, color=DARK)
        notes(s, (
            "说明一下分工。我们两个人是并列的，各承担百分之五十的工作量，是一条主线两端的关系。"
            "叶骏豪负责系统与训练，也就是「怎么搭、怎么训」：从两层架构设计，到反事实数据标注和数据集构建，"
            "再到 LoRA 微调和 short 输出改造，以及模型规模的选型实验。"
            "戴弘毅负责实验与评测，也就是「怎么证明」：搭闭环评测框架，复现规则和 MLP 两条公平基线，"
            "完成延迟测量、全局俯视图和轨迹可视化，并做统计分析。"
            "两条线在接口上是耦合的：系统输出的 latency_events 和 ticks 直接构成评测输入，"
            "所以后面的每一页结果都是两个人共同完成的。汇报时我们按这个分工交替来讲。"
        ))


def section(num, title, subtitle):
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, SW, SH, NAVY)
    rect(s, Inches(0.9), Inches(2.1), Inches(0.14), Inches(1.6), GOLD)
    b, tf = tb(s, Inches(1.4), Inches(2.0), Inches(11), Inches(1.6))
    p = tf.paragraphs[0]
    r = p.add_run(); r.text = num + "  "
    _f(r, 44, bold=True, color=GOLD)
    r2 = p.add_run(); r2.text = title
    _f(r2, 36, bold=True, color=WHITE)
    b2, tf2 = tb(s, Inches(1.4), Inches(3.8), Inches(11), Inches(0.8))
    r = tf2.paragraphs[0].add_run(); r.text = subtitle
    _f(r, 17, color=RGBColor(0xC9, 0xD3, 0xDE))
    PAGE[0] += 1
    notes(s, f"进入第{num}部分：{title}。")


def content(title, items, note, size=16, bullets_h=Inches(5.5)):
    s = prs.slides.add_slide(BLANK)
    header(s, title)
    bullets(s, items, h=bullets_h, size=size)
    notes(s, note)
    return s


def fig_slide(title, img, cap, bullets_, note, img_w=Inches(6.8),
              bullets_t=Inches(6.05)):
    s = prs.slides.add_slide(BLANK)
    header(s, title)
    pic = s.shapes.add_picture(img, SW / 2 - img_w / 2, Inches(1.25), width=img_w)
    b, tf = tb(s, SW / 2 - img_w / 2, Inches(1.25) + pic.height + Inches(0.06),
               img_w, Inches(0.5))
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = cap
    _f(r, 11, color=GRAY, italic=True)
    bullets(s, bullets_, l=Inches(0.6), t=bullets_t, w=Inches(12.1),
            h=Inches(1.2), size=13, gap=2)
    notes(s, note)


def side_fig_slide(title, img, cap, bullets_, note, img_h=Inches(4.9), size=14):
    """Left figure, right bullets — for tall/near-square figures."""
    s = prs.slides.add_slide(BLANK)
    header(s, title)
    pic = s.shapes.add_picture(img, Inches(0.55), Inches(1.25), height=img_h)
    b, tf = tb(s, Inches(0.55), Inches(1.25) + img_h + Inches(0.04),
               pic.width, Inches(0.4))
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = cap
    _f(r, 10.5, color=GRAY, italic=True)
    right_l = Inches(0.55) + pic.width + Inches(0.3)
    bullets(s, bullets_, l=right_l, t=Inches(1.55),
            w=Inches(13.1) - right_l, h=Inches(4.7), size=size, gap=12)
    notes(s, note)
    return s


def video_slide(title, movie, poster, cap, bullets_, note,
                vid_w=Inches(9.0), aspect=0.75):
    """Video slide. aspect = height / width of the movie frame."""
    s = prs.slides.add_slide(BLANK)
    header(s, title)
    vid_h = Emu(int(vid_w * aspect))
    left = int(SW / 2 - vid_w / 2)
    s.shapes.add_movie(movie, left, Inches(1.2), vid_w, vid_h,
                       poster_frame_image=poster, mime_type="video/mp4")
    b, tf = tb(s, left, Inches(1.2) + vid_h + Inches(0.04), vid_w, Inches(0.4))
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = cap
    _f(r, 11, color=GRAY, italic=True)
    bullets(s, bullets_, l=Inches(0.6), t=Inches(1.2) + vid_h + Inches(0.42),
            w=Inches(12.1), h=Inches(1.4), size=13, gap=2)
    notes(s, note)
    return s


def table(slide, rows, l, t, w, col_w=None, row_hh=Inches(0.38),
          size=13, header_size=13, highlight_row=None):
    """rows[0] is header. highlight_row: index (0-based incl. header) to tint gold."""
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, l, t, w, row_hh * nr)
    tbl = shp.table
    tbl.first_row = True
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for ri, row in enumerate(rows):
        tbl.rows[ri].height = row_hh
        for ci, val in enumerate(row):
            cell = tbl.cell(ri, ci)
            cell.margin_left = Inches(0.1); cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.03); cell.margin_bottom = Inches(0.03)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and ri == highlight_row:
                cell.fill.fore_color.rgb = GOLDBG
            else:
                cell.fill.fore_color.rgb = WHITE if ri % 2 else LIGHT
            tf = cell.text_frame; tf.word_wrap = True
            p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = str(val)
            _f(r, header_size if ri == 0 else size,
               bold=(ri == 0 or (highlight_row is not None and ri == highlight_row)),
               color=WHITE if ri == 0 else DARK)
    # table style: kill banding borders
    return shp


def latency_bars(slide, items, l, t, w, max_val, size=12, bar_h=Inches(0.30),
                 row_gap=Inches(0.58), highlight=0):
    """items: list of (label, seconds, color). Simple horizontal bar chart."""
    label_w = Inches(2.5)
    bar_w = w - label_w - Inches(1.0)
    y = t
    for i, (label, val, color) in enumerate(items):
        b, tf = tb(slide, l, y, label_w, bar_h, anchor=MSO_ANCHOR.MIDDLE)
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.RIGHT
        r = p.add_run(); r.text = label
        _f(r, size, bold=(i == highlight), color=DARK)
        bx = l + label_w + Inches(0.12)
        bw = Emu(int(bar_w * val / max_val))
        rect(slide, bx, y, bw, bar_h, color)
        b2, tf2 = tb(slide, bx + bw + Inches(0.1), y, Inches(0.9), bar_h,
                     anchor=MSO_ANCHOR.MIDDLE)
        r2 = tf2.paragraphs[0].add_run(); r2.text = f"{val:.2f}s"
        _f(r2, size, bold=(i == highlight), color=color)
        y += row_gap


def ending():
    s = prs.slides.add_slide(BLANK)
    rect(s, 0, 0, SW, SH, NAVY)
    rect(s, 0, Inches(4.0), SW, Inches(0.06), GOLD)
    b, tf = tb(s, Inches(0.9), Inches(2.5), Inches(11.5), Inches(1.2))
    r = tf.paragraphs[0].add_run(); r.text = "谢谢！"
    _f(r, 44, bold=True, color=WHITE)
    b2, tf2 = tb(s, Inches(0.9), Inches(4.25), Inches(11.5), Inches(0.8))
    r = tf2.paragraphs[0].add_run(); r.text = "请各位老师批评指正"
    _f(r, 20, color=RGBColor(0xC9, 0xD3, 0xDE))
    notes(s, "我的汇报到此结束，谢谢各位老师，请批评指正。")


# =================== 封面 + 目录 ===================
cover()
toc()
division()

# =================== 一、研究背景 ===================
section("一", "研究背景", "自动驾驶决策的挑战与 LLM 的机遇")

fig_slide("我们要解决的是什么场景：CARLA Town04 弯道", os.path.join(MEDIA, "fig_keyframes_llm.png"),
          "图 1　Town04 不同弯道位置的鸟瞰实拍（(1)–(7)）与车载前视（(8)）",
          [("前方有车、单车道受限、只剩对向/内侧可借：这就是超车决策发生的地方", 0, DARK, True),
           ("弯道半径从 83 m 到 208 m，视距与可用横移空间随弯道剧烈变化", 0, GOLD, True)],
          "先给大家看看真实场景长什么样。这是 CARLA 的 Town04 地图，八张图是同一张地图上不同位置的实际画面："
          "前七张是鸟瞰，第八张是车载前视。可以看到共同点：前方永远有一辆车走在同一条车道上，"
          "我们能用的横向空间很有限，而且几乎都发生在弯道里。"
          "弯道半径从八十三米到二百零八米，视距、可用横移空间随弯道剧烈变化——"
          "这就是为什么超车这件事，不是一个固定的距离阈值能解决的，后面我会反复回到这一点。",
          img_w=Inches(11.2),
          bullets_t=Inches(6.35))

content("自动驾驶决策的两条路线", [
    ("传统路线：感知 → 预测 → 规划 → 控制", 0, DARK, True),
    ("基于规则 / 优化 / MPC，鲁棒但缺乏语义与常识推理", 1, GRAY, False),
    ("LLM 路线：大语言模型作为决策者", 0, DARK, True),
    ("拥有世界知识与常识，能解释「为什么这样做」", 1, GRAY, False),
    ("关键问题：LLM 的语义能力能否落地到高速安全场景？", 0, GOLD, True),
], "自动驾驶决策传统上是感知、预测、规划、控制这条路线，基于规则和优化，很鲁棒，"
   "但遇到需要语义和常识推理的场景就比较脆弱。大语言模型带来了新的可能。"
   "关键问题是：LLM 的语义能力能不能真正落地到高速安全场景。")

s = content("LLM 落地驾驶的两个瓶颈", [
    ("瓶颈 1：延迟", 0, DARK, True),
    ("云端 LLM 端到端 1.2–1.8 秒；决策结果到达时车已经开出去几十米", 1, RED, True),
    ("瓶颈 2：物理接地", 0, DARK, True),
    ("LLM 有语义，但难以可靠预判动作的物理后果", 1, GRAY, False),
    ("方案：LLM 只做低频战术决策，控制层负责物理安全", 0, GOLD, True),
], bullets_h=Inches(2.0), note="LLM 落地驾驶有两个瓶颈：延迟和物理接地。"
   "先说延迟。高速超车的时候车速大概三十米每秒，我把不同延迟换算成车开出去的距离放在下表。"
   "云端大模型端到端要一秒多，等结果回来车已经跑出去三十多米，这个决策基本就过期了。"
   "第二个瓶颈是物理接地，模型懂语义，但对动作的物理后果判断不可靠。"
   "所以我们的方案是让 LLM 只做低频战术决策，物理安全交给控制层。")
b, tf = tb(s, Inches(0.6), Inches(3.35), Inches(12.1), Inches(0.35))
r = tf.paragraphs[0].add_run(); r.text = "延迟换算：30 m/s（108 km/h）下，决策结果「迟到」意味着车开出去了多远"
_f(r, 13, bold=True, color=NAVY)
table(s, [
    ["决策延迟", "车已行驶", "实际含义", "可用性"],
    ["0.10 s", "3 m", "规则 / MPC 级", "✓ 实时"],
    ["0.59 s", "18 m", "本项目 1.5B-short", "✓ 可接入 1 Hz 上层"],
    ["1.08 s", "32 m", "1.5B full（含 reason）", "△ 勉强，抖动大"],
    ["1.50 s", "45 m", "云端 LLM 下限", "✗ 超出决策窗口"],
    ["3.00 s", "90 m", "云端 LLM 上限", "✗ 等于一个弯道的长度"],
], Inches(0.6), Inches(3.75), Inches(12.1),
   col_w=[2.4, 2.4, 4.3, 3.0], row_hh=Inches(0.40),
   size=12, header_size=12, highlight_row=2)
b3, tf3 = tb(s, Inches(0.6), Inches(6.35), Inches(12.1), Inches(0.6))
r = tf3.paragraphs[0].add_run()
r.text = "结论：延迟不是「体验问题」，而是决定决策是否还能成立的硬约束"
_f(r, 13, bold=True, color=GOLD)

# =================== 二、系统与方法 ===================
section("二", "系统与方法", "两层架构 · 反事实数据 · LoRA 微调")

fig_slide("系统架构：两层时间尺度", os.path.join(MEDIA, "architecture_v3.png"),
          "图 2　两层时间尺度架构：LLM 战术层 + 20 Hz 控制层 + 几何 shield（全部连线正交路由）",
          [("LLM 战术层（~1 Hz）：输出 overtake/hold + 攻击偏移 + 速度因子", 0, DARK, True),
           ("控制层（20 Hz）：轨迹跟踪 + 净空门控 + 几何 shield，保证物理安全", 0, DARK, True),
           ("两条独立通路：LLM 出意图、控制层出指令；上一拍动作作为会话记忆回灌", 1, GRAY, False)],
          "这是系统架构。两层时间尺度：上面是 LLM 战术层，大概 1 赫兹，输出粗粒度意图；"
          "下面是 20 赫兹的控制层，做轨迹跟踪和净空门控。这个设计正好解决两个瓶颈："
          "LLM 慢就让它低频做高层，物理安全交给规则。图上所有连线都是横平竖直的正交路由："
          "观测向量上一路进 LLM，下一路进控制层；LLM 的意图再下发给控制层，控制层出指令给环境；"
          "虚线是两条反馈——金色是环境状态 20 赫兹重采样回观测，绿色是上一拍动作回灌给 LLM 当会话记忆。",
          img_w=Inches(10.4))

fig_slide("训练流程：五个阶段", os.path.join(MEDIA, "training_pipeline.png"),
          "图 3　从数据采集到 short 输出模型的完整流程",
          [("数据采集 → 反事实标注 → 数据集构建 → LoRA 微调 → short 输出", 0, DARK, True),
           ("LoRA：只训低秩适配矩阵（~0.1% 参数），bf16 · r=16 · 8GB GPU · 2 epochs", 0, DARK, True),
           ("最终数据集：train 1238 / val 212 / test 179（overtake 占 60%，刻意不均衡）", 0, GOLD, True)],
          "完整训练流程分五个阶段。第一，让规则专家跑 CARLA 闭环采集数据；第二，反事实标注，"
          "在关键状态对每个候选动作做短时 rollout，取代价最小的当标签；第三，构建数据集；"
          "第四，在 Qwen2.5-1.5B 上做 LoRA 微调，只更新大约千分之一的参数，所以 8GB 显存就够，"
          "训练两个 epoch；第五，把输出改成 short 形式。最终数据集是一千二百三十八条训练、"
          "二百一十二条验证、一百七十九条测试，其中超车动作占六成，这是刻意保留的，"
          "太保守的数据会让模型学成只会跟车。",
          img_w=Inches(9.4),
          bullets_t=Inches(5.05))

s = content("选型与提速：为什么是 1.5B + short？", [
    ("约束：消费级 8GB 显存 + 亚秒级延迟 —— 1.5B 是能以 bf16 完整微调的最大模型", 0, GOLD, True),
    ("0.5B 容量不足（75.7%）；3B/7B 只能 4-bit 量化，精度反降到 71.3% / 69.6%", 1, GRAY, False),
    ("short = 删掉 reason 解释字段：输出 token −60%，延迟 1.08s → 0.59s（−45%）", 0, DARK, True),
    ("代价仅准确率 −1.7 点（87.8% → 86.1%），P95 1.45s → 0.63s，尾部抖动消失", 1, GRAY, False),
], bullets_h=Inches(2.0), note="这一页回答两个最常被追问的问题：为什么是 1.5B，short 是什么。"
   "先说选型。约束是消费级 8GB 显存加亚秒级延迟，1.5B 是能在 bf16 下完整微调的最大模型。"
   "0.5B 容量不够只有七十五点七；3B 和 7B 塞不进 8GB，只能四比特量化，精度反而掉到七十一和三不到的七十。"
   "再说 short。full 模型输出里带一段 reason 自由文本解释，short 把它删掉，只输出决策本身。"
   "自回归生成的耗时和输出 token 数成正比，reason 是最长的一段，删掉后 token 少六成，"
   "延迟从一点零八秒降到零点五九秒，降了百分之四十五，准确率只掉一点七个百分点。"
   "P95 从一点四五秒压到零点六三秒，尾部抖动基本消失，这才是能接进 1 赫兹决策窗口的关键。"
   "另外必须保留攻击几何校正，一旦去掉，在防守和变速前车场景下本车会开出路面、通过率归零。")
b, tf = tb(s, Inches(0.6), Inches(3.25), Inches(12.1), Inches(0.35))
r = tf.paragraphs[0].add_run(); r.text = "五种模型规模对比（同一 8GB 约束，同一测试集 n=115）"
_f(r, 13, bold=True, color=NAVY)
table(s, [
    ["模型规模", "8GB 下微调", "离线准确率", "延迟均值", "结论"],
    ["0.5B（bf16）", "能", "75.7%", "0.86 s", "容量不足，学不会"],
    ["1.5B full（bf16）", "能", "87.8%", "1.08 s", "精度最高但偏慢"],
    ["1.5B short（bf16）", "能", "86.1%", "0.59 s", "✓ 最优折中"],
    ["3B（4-bit）", "仅 4-bit", "71.3%", "2.02 s", "量化后反而不如 1.5B"],
    ["7B（4-bit）", "仅 4-bit", "69.6%", "1.41 s", "量化后反而不如 1.5B"],
], Inches(0.6), Inches(3.65), Inches(12.1),
   col_w=[3.0, 2.0, 2.2, 2.2, 3.5], row_hh=Inches(0.44),
   size=12, header_size=12, highlight_row=3)
b3, tf3 = tb(s, Inches(0.6), Inches(6.6), Inches(12.1), Inches(0.5))
r = tf3.paragraphs[0].add_run()
r.text = "洞察：不是「越大越好」，而是「显存与延迟预算内能完整微调的最大容量」"
_f(r, 12.5, bold=True, color=GOLD)

side_fig_slide("选型的直观依据：精度-延迟 Pareto 图", os.path.join(MEDIA, "fig_model_pareto.png"),
          "图 6　五种配置在精度-延迟平面上的位置（同一测试集 n=115）",
          [("绿色区域 = 1 Hz 决策窗口内的可用范围", 0, DARK, True),
           ("只有 1.5B-short 落在窗口内，且精度 86.1% 远高于 0.5B 的 75.7%", 0, GOLD, True),
           ("1.5B full 精度略高（87.8%），但 1.08 s 已出窗口", 1, GRAY, False),
           ("3B / 7B 量化后跑到右下方：又慢又低，被结构性地淘汰", 1, GRAY, False),
           ("→ 「越大越强」在边缘预算下并不成立", 0, GOLD, True)],
          "这张图把上一页的表格画成一张图，一眼就能看出为什么选 1.5B-short。"
          "横轴是延迟，纵轴是准确率，绿色区域是 1 赫兹决策窗口内可用的范围。"
          "三个候选里，只有 1.5B-short 落在绿区内，而且精度还有八十六。"
          "1.5B full 精度高一丢丢，但延迟一点零八秒已经出窗口了。"
          "最反直觉的是 3B 和 7B：它们落在图的右下方，又慢又低——因为在 8GB 上只能四比特量化，"
          "量化损失把它本来应该有的容量优势全吃掉了。所以在这个预算下，大模型更强这句话并不成立。",
          img_h=Inches(4.3), size=13)

data = [
    ("采集：stub 在 R=188 跑 0.5 Hz 闭环，每 0.5 s 存一个状态，共 1430 条（11 段 episode）", 0, DARK, True),
    ("标注：规则自己选的动作为初始标签；对超车窗口（距弯心 −220 ~ +150 m、间距 6–60 m）里的每条超车动作，再造一条「车还在竞速线上、上一拍 hold」的起手样本，标签仍是 overtake", 0, DARK, True),
    ("过采样：overtake ×2、起手样本 ×2 → train 1225 / val 209 / test 179，overtake 占 60%", 0, DARK, True),
    ("切分与 short：按 episode 切分（train 11 段 / val 3 段 / test 3 段），删掉 reason 字段", 0, DARK, True),
]
s = content('数据集是怎么生成的：1430 条 → 1225 条，60% 超车是「造」出来的', data,
   "先讲数据集怎么来的，因为这是评审最会追问的地方。第一步采集：规则 stub 在 R 等于 188 的弯道上跑闭环，"
   "每半秒记一条状态，一共十一段 episode、一千四百三十条。第二步标注：初始标签就是规则自己选的动作；"
   "然后我们对超车窗口里的每一条超车动作，再造一条「车还在竞速线上、上一拍是 hold」的起手样本——"
   "这才是模型在闭环里真正要面对的那个瞬间，标签依然写 overtake。第三步过采样：把 overtake 和起手样本各复制一份，"
   "这样超车就占到六成，训练一千二百二十五、验证二百零九、测试一百七十九。最后按 episode 切分，"
   "同一个 episode 不会同时出现在训练和测试里，并删掉解释字段 reason。",
   bullets_h=Inches(3.9), size=14)

cards = [
    ("0.66", "", "规则闭环成功率\n（2 / 100，同 R=188 评价）"),
    ("59.8", "%", "训练集中超车标签占比\n（732 / 1225，过采样后）"),
    ("48", "%", "其中来自「起手改写」\n（326 / 732，规则没在闭环里做过）"),
]
frames = [(0.6, 5.55), (4.85, 5.55), (9.1, 5.55)]
for (num, unit, label), (x, y) in zip(cards, frames):
    card_w = Inches(3.65)
    rect(s, Inches(x), Inches(y), card_w, Inches(1.35), LIGHT)
    rect(s, Inches(x), Inches(y), Inches(0.09), Inches(1.35), GOLD)
    b, tf = tb(s, Inches(x) + Inches(0.25), Inches(y) + Inches(0.1), card_w - Inches(0.4), Inches(0.6))
    r = tf.paragraphs[0].add_run(); r.text = num
    _f(r, 30, bold=True, color=NAVY)
    r2 = tf.paragraphs[0].add_run(); r2.text = unit
    _f(r2, 15, bold=True, color=NAVY)
    b2, tf2 = tb(s, Inches(x) + Inches(0.25), Inches(y) + Inches(0.68), card_w - Inches(0.4), Inches(0.6))
    for k, line in enumerate(label.split("\n")):
        p = tf2.paragraphs[0] if k == 0 else tf2.add_paragraph()
        q = p.add_run(); q.text = line
        _f(q, 10.5, color=GRAY)

s = content('为什么规则不是「不会超车」，却在闭环里只过 2%？', [
    ("不是不会超：2 次成功证明同一条规则在同一弯道上能完成一次完整超越——它「能」，但窗口极窄", 0, DARK, True),
    ("是错过窗口：规则在距弯心约 201 m 才出手（98 段实测中位 201.1 m），模型是 240 m——40 m 的差距决定了能不能在弯心前用完横向空间", 0, DARK, True),
    ("窗口由速度曲线决定：规则自己设的速度优势带从弯心前 190 m 开始，出手晚 40 m，等于把可用的加速距离砍掉 20%；R≠188 时这个窗口还会整体错位", 0, GOLD, True),
    ("所以 60% 超车标签 ≠ 规则能超：732 条里 406 条来自规则轨迹，326 条是我们把「该起手的时刻」补造出来的；规则在闭环里从未执行过这 326 条", 0, GOLD, True),
], "规则并不是完全不会超车。我们的实测里，同一条规则在同一弯道上成功过两次，说明它的动作本身是可行的；"
   "它失败在时机和窗口上。规则在距弯心大概二百零一米才决定出手，而学出来的模型是二百四十米，就这四十米，"
   "决定了它能不能在弯心之前把横向空间用完。而且这个窗口是规则自己设的速度优势带决定的：从弯心前一百九十米开始，"
   "出手晚四十米，就相当于把可用的加速距离砍掉五分之一；换一个弯道半径，这个窗口还会整体错位。"
   "所以训练集里六成的超车标签，不代表规则在闭环里能超车：七百三十二条里四百零六条来自规则自己的轨迹，"
   "另外三百二十六条是我们在标注阶段补造出来的起手样本，规则自己从来没有在闭环里执行过这些动作。",
   bullets_h=Inches(4.0), size=14)

s = content("评测协议：怎么保证「公平」", [
    ("CARLA 闭环，10 个「弯道-前车」场景 × 10 个随机种子 = 100 次/策略", 0, DARK, True),
    ("训练只覆盖单一半径 R=188 —— 其余 8 个场景全部「零样本」", 0, GOLD, True),
    ("三策略共用同一控制层（pure-pursuit 20Hz、净空门控 2.5 m、偏移上限 4.5 m）", 0, DARK, True),
    ("唯一变量 = 决策层：何时超、偏多少、速度因子", 1, GRAY, False),
    ("合规判定：完成超越（pass）且全程无碰撞（collision）", 0, DARK, True),
], bullets_h=Inches(2.4), note="评测协议要考虑的是公平。第一，一共十个场景，四个弯道半径乘以三种前车行为，"
   "每个场景跑十个随机种子，每个策略一百次闭环。第二，训练数据只用了 R 等于 188 这一个半径，"
   "其他八个场景对模型来说都是零样本。第三点最关键：三套策略用的是完全一样的控制层、"
   "一样的净空门控和一样的偏移上限，唯一的区别就是决策层什么时候发起超车、往内偏多少。"
   "所以这个对比把控制能力这个变量固定住了，只比较决策能力。最后，通过的定义是"
   "完成超越并且全程不碰，两个条件都得满足。")
metric_cards(s, [
    ("10", "", "弯道-前车场景"),
    ("10", "", "每个场景随机种子"),
    ("100", "", "每个策略闭环次数"),
    ("8", "", "零样本场景数（R≠188）"),
], t=Inches(4.15), h=Inches(2.2))

fig_slide("规则基线到底怎么超车：六条手写阈值 + 滞回锁存", os.path.join(MEDIA, "fig_rule_flow.png"),
          "图 4　规则基线（StubBackend.decide）的完整判决流程：每 0.5 s 一次，两条前置判断 + 四条不出手条件",
          [("出手条件：不攻击 · 距弯心 ≥ −220 m · 间距 6–60 m · |曲率| ≤ 1/120；动作：内偏 +3.5 m、×1.05，锁存 attacking", 0, DARK, True),
           ("它「能超车」的前提是四个阈值恰好同时满足——换半径、换前车行为就失配；实测总通过 2/100", 0, GOLD, True)],
          "老师可能会问：规则基线到底靠什么超车？它其实是一个带滞回的手写状态机，"
          "每半秒看一次状态。先用两条前置判断：是否已经在攻击中，如果攻击中且已超前十米或离开弯道，就收工回跟车；"
          "否则继续攻击。如果还没开始攻击，就依次检查四条「不出手」条件：离弯道太远、间距大于六十米追不上、"
          "间距小于六米太危险、或者当前曲率超过一百二十分之一说明还在急弯里。四条都不成立，它就发起超车："
          "往里偏三点五米、速度乘一点零五，并锁存 attacking 状态，之后一路保持到超前十米才解除——"
          "这个滞回是为了避免顿挫。所以规则策略能超车的机理非常直接：只要四个阈值同时被满足。"
          "问题也在这里，阈值是手写的绝对值，跟弯道半径和前车行为无关；一旦场景变了，"
          "要么弯内判曲率太大一直跟车，要么放行太晚错过窗口。实测一百次只过两次，就是这个原因。",
          img_w=Inches(8.6), bullets_t=Inches(6.72))

# =================== 三、实验结果 ===================
section("三", "实验结果", "零样本泛化 · 预判性时机 · 低延迟")

content("结果总览", [], "先看结果总览，四个关键指标。")
# metric cards added below
s = prs.slides[-1]
metric_cards(s, [
    ("96%", "", "零样本泛化通过率\n(96/100, 2 碰撞)"),
    ("0.59s", "", "单次决策延迟\n(消费级 8GB GPU)"),
    ("39m", "", "提前攻击距离\n(中位 240m vs 规则 201m)"),
    ("96.3%", "", "未见半径通过率\n(8 场景 77/80)"),
])
notes(s, "这是结果总览，四个关键数字：96% 零样本泛化通过率，0.59 秒决策延迟，"
        "提前 39 米发起攻击，未见半径 96.3% 通过率。下面逐个展开。")
b, tf = tb(s, Inches(0.6), Inches(4.45), Inches(12.1), Inches(0.35))
r = tf.paragraphs[0].add_run(); r.text = "按弯道半径分组（每格 10 seeds，括号内为碰撞数）"
_f(r, 13, bold=True, color=NAVY)
table(s, [
    ["弯道半径", "R=83（极紧）", "R=138", "R=151", "R=188（训练）", "R=208（大半径）"],
    ["场景数 / 次数", "1 / 10", "1 / 10", "3 / 30", "2 / 20", "3 / 30"],
    ["LLM 通过率", "80%（2 碰撞）", "100%", "100%", "95%", "96.7%"],
    ["规则 stub", "0%（1 碰撞）", "0%（2 碰撞）", "0%", "0%", "6.7%"],
    ["公平 MLP", "0%（9 碰撞）", "0%（2 碰撞）", "0%", "0%", "0%（15 碰撞）"],
], Inches(0.6), Inches(4.85), Inches(12.1),
   col_w=[2.3, 2.1, 1.7, 1.7, 2.1, 2.2], row_hh=Inches(0.36),
   size=11.5, header_size=11.5, highlight_row=2)
b3, tf3 = tb(s, Inches(0.6), Inches(7.0), Inches(12.1), Inches(0.5))
r = tf3.paragraphs[0].add_run()
r.text = "规律：弯越紧 LLM 越吃力，但只有 R83 出现碰撞；规则几乎全零，MLP 在每个半径都撞"
_f(r, 12, color=GRAY)

side_fig_slide("零样本泛化：一张地图跑遍所有弯道", os.path.join(MEDIA, "fig_town_overview.png"),
          "图 7　Town04 全局俯视图（真实坐标）",
          [("这是 Town04 整条环形赛道，每条线 = 一次真实闭环", 0, DARK, True),
           ("金色 = 唯一的训练弯道 R188（左上角）", 1, GOLD, False),
           ("R83 / R138 / R151 / R208 分布在赛道其他位置", 1, DARK, False),
           ("这些弯道位置不同、曲率不同，训练一个都没见过", 0, GOLD, True),
           ("每个半径下 10 条轨迹高度重合", 0, DARK, True),
           ("→ 稳定学会，而非碰巧过一次", 0, GRAY, True)],
          "这张图是我最想让大家看的一张。这是 Town04 整条环形赛道的全局俯视图，"
          "上面每一条线都是一次真实的闭环轨迹，用的是仿真里直接记录的世界坐标。"
          "颜色代表弯道半径：金色这条是 R 等于 188，也是训练时唯一用过的半径，就在左上角。"
          "而红色 R83 在左侧、绿色 R208 纵贯中部、紫色 R138 和蓝色 R151 在右下，"
          "这些弯道位置完全不同、曲率也完全不同，模型训练时一个都没见过。"
          "但看轨迹：每个半径下的十条轨迹几乎完全重合，说明它不是碰巧过一次，而是稳定地学会了。"
          "这就是为什么我说它学到的是可迁移的超车判断，而不是记住某一段路。",
          img_h=Inches(4.85))

fig_slide("逐场景通过率：LLM 几乎全绿", os.path.join(MEDIA, "fig_scene_matrix.png"),
          "图 8　10 场景 × 3 策略闭环通过率矩阵（每格 10 seeds，标注碰撞数）",
          [("LLM：7 个场景 10/10，R188 防守与 R208 防守各 9/10，R83 极紧弯 8/10", 0, DARK, True),
           ("规则 stub 只有 R208 变速 2/10，公平 MLP 全 0 且 26 次碰撞", 0, RED, True)],
          "这张矩阵是第一个发现最直接的证据。看 LLM 那一行：十个场景里有七个是一格不落地通过，"
          "R188 防守和 R208 防守各差一个，最紧的 R83 弯道是八比十，还发生了两次碰撞，这是它最弱的场景。"
          "再看下面两行：规则 stub 只有 R208 变速这个场景勉强过了两个，其余全零；"
          "公平 MLP 一个都没过，而且有一百次里有二十六次直接碰撞，在 R83 和 R208 防守上尤其严重。"
          "这个对比非常干净：同样的种子、同样的控制参数，差距不是一点，而是量级上的。",
          img_w=Inches(11.8))

video_slide("闭环实拍（一）：鸟瞰视角", os.path.join(MEDIA, "overtake_bird_llm.mp4"),
            os.path.join(MEDIA, "poster_bird.png"),
            "视频 1　CARLA 闭环鸟瞰实录（LLM 1.5B-short，10 fps 抽帧）",
            [("蓝车 = ego，黄车 = 前车；从跟车、内线切入到完成超越，全程一镜到底", 0, DARK, True)],
            "先看第一段视频，鸟瞰视角，这一镜到底完整记录了整个超车过程。蓝车是我们自己的车，"
            "黄车是前车。可以看到一开始是跟车，决策层发起攻击后，蓝车向内侧切入，"
            "横向拉开足够空间再加速超越。全程没有贴住前车，这就是净空门控在起作用。"
            "这个视频是仿真里直接录的，不是动画示意。",
            vid_w=Inches(8.4), aspect=0.75)

video_slide("闭环实拍（二）：前视视角", os.path.join(MEDIA, "overtake_front_llm.mp4"),
            os.path.join(MEDIA, "poster_front.png"),
            "视频 2　车载前视视角实录（同一 episode）",
            [("前视角看速度与净空：超越瞬间横向间距始终高于安全阈值", 0, DARK, True)],
            "第二段是同一类 episode 的车载前视视角。从驾驶员视角看，最直观的是净空："
            "超车过程中本车和前车之间始终保有安全横向距离，没有出现并排贴脸的情况。"
            "这段视频配合前面的轨迹图，从外面和里面两个视角交叉验证了同一次超车。",
            vid_w=Inches(9.4), aspect=0.5625)

fig_slide("多场景实拍：同一模型跑遍 7 个弯道位置", os.path.join(MEDIA, "fig_keyframes_llm.png"),
          "图 9　LLM 在 7 个不同弯道场景的鸟瞰实拍（(8) 为车载前视）",
          [("7 帧来自 7 个不同的弯道位置与半径，都是同一个 1.5B 模型、同一套控制参数跑出来的", 0, DARK, True),
           ("每个场景里 ego（蓝）都能找到安全窗口完成超越 —— 这是「泛化」最直观的样子", 0, GOLD, True)],
          "这两页我用截图而不是曲线来讲泛化，因为这是最直观的。"
          "这七张图来自七个不同的弯道位置，半径从八十三到二百零八，完全是同一张地图的不同路段。"
          "每一张里蓝车都在做同一件事：找到横向窗口，切入、加速、完成超越。"
          "模型没有针对这些路段做过任何路标级的特化，它看到的就是前方的车和路的曲率。"
          "所以它能在哪儿都能超。",
          img_w=Inches(11.4),
          bullets_t=Inches(6.4))

fig_slide("同样 7 个场景：规则基线几乎不出手", os.path.join(MEDIA, "fig_keyframes_stub.png"),
          "图 10　规则 stub 在同 7 个场景的鸟瞰实拍（与图 9 对照）",
          [("同样的路段、同样的前车，规则基线几乎一直保持跟车 —— 它没有「出手」", 0, RED, True),
           ("闭环结论与画面一致：规则 2/100，公平 MLP 0/100 且 26 次碰撞", 0, DARK, True)],
          "为了让大家看清楚差距在哪，这七张是规则基线在同样七个路段的画面。"
          "注意区别不在「开得多好」，而在于它几乎一直没出手——始终保持跟车。"
          "它其实也能安全地开，问题是在需要超车的时候它不敢超。"
          "这就引出了下一个发现：为什么 LLM 敢在正确的时间出手。",
          img_w=Inches(11.4),
          bullets_t=Inches(6.4))

fig_slide("发现二：超越规则与 MLP 基线", os.path.join(MEDIA, "fig_pass_rate.png"),
          "图 11　同一 N=100、同 seeds、同控制参数下的三方对比",
          [("规则：固定阈值，安全约束下几乎无法超车（2/100）", 0, DARK, True),
           ("公平 MLP：离线 89.9%（仅低 1.7 点），闭环 0/100 且 26 次碰撞", 0, RED, True),
           ("95% Wilson 区间：LLM 90.2–98.4 vs 规则 0.6–7.0 / MLP 0–3.7 —— 完全不重叠", 0, GOLD, True)],
          "第二个发现：LLM 显著超越规则和 MLP 基线。看这三根柱子：LLM 九十六，规则二，MLP 零。"
          "这里最值得注意的是 MLP。它的离线准确率是百分之八十九点九，只比 LLM 低一点七个百分点，"
          "但是在闭环里一个都没过，还撞了二十六次。说明差距根本不在平均准确率，而在时机。"
          "规则的问题正好相反，它太保守，安全约束下几乎永远不超，一百次只过了两次。"
          "有人会问九十六比零是不是运气，我用 Wilson 区间算过：LLM 的下界九十点二，"
          "规则上界只有七，MLP 上界三点七，三个区间完全不重叠，统计上非常稳。",
          img_w=Inches(6.0))

fig_slide("发现三：预判性攻击时机", os.path.join(MEDIA, "fig_timing_dist.png"),
          "图 12　每个点是一个 episode 首次发起攻击时距弯心的剩余距离",
          [("LLM 中位 240 m（210~296 m 自适应）；规则固定 201 m，几乎不随场景变化", 0, DARK, True),
           ("弯越急（R83/R138）、前车越激进（防守/变速），出手越早", 0, GOLD, True)],
          "第三个发现，也是我最想强调的机制：预判性的攻击时机。"
          "这张图横轴是首次发起攻击时距离弯心还有多远，每个点是一次闭环。"
          "LLM 的中位数是二百四十米，而且分布很宽，从二百一十到二百九十六米，"
          "说明它会根据场景调整。规律很清楚：像 R 等于八十三、一百三十八这种很急的弯，"
          "它会早到二百七十、二百九十米就出手；而前车防守或者变速的时候，它也会提前。"
          "对比之下，规则永远是二百零一米，一条竖直线，完全不会看场景。"
          "这就是 LLM 能过、规则和 MLP 过不了的根本原因。",
          img_w=Inches(11.4))

fig_slide("发现四：低延迟在闭环中成立", os.path.join(MEDIA, "fig_latency.png"),
          "图 13　左：100 个 episode 共 2135 次决策的延迟分布；右：单个 episode 内逐次延迟",
          [("中位 0.61 s，P95 0.67 s，最慢一次也只有 0.85 s —— 全部落在 1 Hz 决策窗口内", 0, DARK, True),
           ("30 m/s 下 0.61 s ≈ 18 m，比云端 LLM 的数秒量级小一个数量级", 0, GOLD, True)],
          "第四个发现：低延迟不是离线测出来的，而是在真实闭环里成立的。"
          "我把一百次闭环里的两千一百三十五次决策全部画出来。左边是分布，中位数零点六一，"
          "P95 零点六七，最慢一次零点八五，全部稳稳落在 1 赫兹窗口内。右边是单个 episode 逐次决策，"
          "非常平稳，没有突刺，这对控制系统非常重要。换算成距离，三十米每秒下零点六一秒约十八米，"
          "而云端大模型是几十米，量级完全不同。",
          img_w=Inches(11.4))

# =================== 四、总结 ===================
section("四", "总结与展望", "贡献 · 局限性 · 未来工作")

content("主要贡献", [
    ("一个低延迟两层超车系统：1.5B LLM 在 0.59s 内做战术决策", 0, DARK, True),
    ("96% 零样本泛化：在未见弯道半径上稳定超车", 0, DARK, True),
    ("机制解释：LLM 的价值在「预判性攻击时机」，而非平均准确率", 0, GOLD, True),
    ("公平基线：规则 2% / MLP 0% / LLM 96%，严格同台对比", 0, DARK, True),
], "主要贡献：低延迟两层系统、96% 零样本、预判性时机机制、公平基线对比。")

s = content("局限性与未来工作", [
    ("局限", 0, GOLD, True),
    ("训练仅覆盖单一弯道半径，左弯是方向 OOD，尚未完全解决", 1, DARK, False),
    ("纯仿真验证，尚未上真车；8GB 预算下无法评估更大模型", 1, DARK, False),
    ("未来工作", 0, GOLD, True),
    ("扩展到前车异常行为（急刹 / 变道 / 乱打方向）等更丰富场景", 1, DARK, False),
    ("更严格的评测卫生与「为什么能泛化」的量化消融", 1, DARK, False),
    ("真车部署与延迟实测，保证仿真与真实一致", 1, DARK, False),
], "诚实地说几点局限：一是场景覆盖有限，训练只覆盖单一弯道半径，左弯是方向 OOD，至今没有完全解决；"
   "二是纯仿真，还没上真车。对应的未来工作是：扩展更丰富的场景，尤其是前车异常行为；"
   "做更严格的泛化消融；以及真车部署和延迟实测，确保仿真和真实一致。")

ending()

out = "低延迟LLM超车_答辩版.pptx"
prs.save(out)
print(f"saved {out}, {len(prs.slides._sldIdLst)} slides")
