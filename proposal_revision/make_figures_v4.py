"""Generate the simplified proposal figures (v4) as SVG files."""

import html
import re
from pathlib import Path

OUT = Path(__file__).resolve().parent / "figures_v4"
FONT = "'Microsoft YaHei','PingFang SC','Noto Sans CJK SC',sans-serif"
TEXT, MUTED, RED = "#1F2937", "#4B5563", "#C53030"
GREY = ("#F3F4F6", "#6B7280")
BLUE = ("#DCEBFA", "#2B6CB0")
ORANGE = ("#FDEBD3", "#C05621")
REGION = ("#FAFAFA", "#CBD5E1")
MARKERS = {MUTED: "a-grey", BLUE[1]: "a-blue", ORANGE[1]: "a-orange"}


def rich(s, size):
    """Escape text and turn x_{y} into a subscript tspan."""
    parts = re.split(r"_\{([^}]*)\}", s)
    shift, small = round(size * 0.28, 1), round(size * 0.72, 1)
    out = []
    for i, part in enumerate(parts):
        part = html.escape(part)
        if i % 2:
            out.append(f'<tspan dy="{shift}" font-size="{small}">{part}</tspan>')
        elif i:
            out.append(f'<tspan dy="-{shift}">{part}</tspan>')
        else:
            out.append(part)
    return "".join(out)


class Svg:
    def __init__(self, w, h):
        self.w, self.h, self.items = w, h, []
        self.rect(0, 0, w, h, ("#FFFFFF", "none"), sw=0, rx=0)

    def rect(self, x, y, w, h, style, sw=1.5, rx=6, dash=None):
        fill, stroke = style
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" fill="{fill}" '
            f'stroke="{stroke}" stroke-width="{sw}"{d}/>'
        )

    def text(self, x, y, s, size=14, weight="normal", fill=TEXT, anchor="middle"):
        self.items.append(
            f'<text x="{x}" y="{y}" font-family="{FONT}" font-size="{size}" font-weight="{weight}" '
            f'fill="{fill}" text-anchor="{anchor}">{rich(s, size)}</text>'
        )

    def arrow(self, d, color=MUTED, sw=1.8):
        self.items.append(
            f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}" '
            f'marker-end="url(#{MARKERS[color]})"/>'
        )

    def box(self, x, y, w, h, style, title, subs=(), tsize=14, ssize=11.5, sw=1.5,
            dash=None, weight="bold", sub_fill=MUTED):
        self.rect(x, y, w, h, style, sw=sw, dash=dash)
        block = tsize + sum(ssize + 6 for _ in subs)
        base = y + (h - block) / 2 + tsize * 0.88
        self.text(x + w / 2, round(base, 1), title, tsize, weight)
        for sub in subs:
            base += ssize + 6
            self.text(x + w / 2, round(base, 1), sub, ssize, fill=sub_fill)

    def save(self, name):
        markers = "".join(
            f'<marker id="{mid}" markerWidth="9" markerHeight="9" refX="8" refY="4.5" '
            f'orient="auto" markerUnits="userSpaceOnUse"><path d="M0,0 L9,4.5 L0,9 z" fill="{color}"/></marker>'
            for color, mid in MARKERS.items()
        )
        body = "\n  ".join(self.items)
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" '
            f'viewBox="0 0 {self.w} {self.h}">\n  <defs>{markers}</defs>\n  {body}\n</svg>\n'
        )
        OUT.mkdir(exist_ok=True)
        (OUT / name).write_text(svg, encoding="utf-8")


def figure1():
    s = Svg(1200, 650)
    s.rect(40, 20, 1120, 50, ("#EEF2F7", "#94A3B8"), sw=1.2, rx=8)
    s.text(600, 51, "研究目标：改善教师提供的监督信息，提升轻量学生模型的图像分类性能", 17, "bold")
    columns = [
        (40, BLUE, "研究内容一：多中心原型辅助的强视图蒸馏目标修正",
         "问题：强增强破坏类别线索，教师强视图预测存在偏差",
         ["① 由弱视图可靠特征构建多中心原型库",
          "② 原型匹配与样本级门控，修正强视图目标",
          "③ 在CRLD框架下训练学生，仅替换强视图目标"],
         "对比强基线：CRLD（强视图直接使用教师预测）",
         "评价指标：Top-1/Top-5准确率、常见腐蚀下的准确率"),
        (620, ORANGE, "研究内容二：面向类间差异小类别的教师判别增强蒸馏",
         "问题：类间差异小的类别判别边界模糊，学生继承误判",
         ["① 在强增强视图上统计教师混淆矩阵，确定类别对",
          "② 冻结特征提取网络，调整分类头：扩大间隔、保留暗知识",
          "③ 用增强后的教师在CRLD框架下训练学生"],
         "对比强基线：CRLD（使用原始教师）",
         "评价指标：Top-1准确率、类别对误判率、超类内误判率"),
    ]
    for x0, (tint, color), header, problem, steps, baseline, metrics in columns:
        cx = x0 + 270
        s.arrow(f"M{cx} 70 V97")
        s.rect(x0, 100, 540, 50, (color, color), rx=8)
        s.text(cx, 131, header, 17, "bold", fill="#FFFFFF")
        s.rect(x0, 170, 540, 50, ("#FFFFFF", color), dash="5 4")
        s.text(cx, 200, problem, 14.5)
        s.arrow(f"M{cx} 220 V243", color)
        for i, step in enumerate(steps):
            y = 245 + 75 * i
            s.rect(x0, y, 540, 50, (tint, color))
            s.text(cx, y + 30, step, 14.5)
            s.arrow(f"M{cx} {y + 50} V{y + 73}", color)
        s.rect(x0, 470, 540, 72, ("#FFFFFF", color))
        s.text(cx, 499, baseline, 14, fill=RED)
        s.text(cx, 527, metrics, 14)
    s.rect(40, 575, 1120, 50, ("#EEF2F7", "#94A3B8"), sw=1.2, rx=8)
    s.text(600, 606, "统一实验平台：CIFAR-100、Tiny-ImageNet、ImageNet-1K；各方法使用相同的师生组合与训练设置", 15)
    s.save("fig1_overview.svg")


def figure2():
    s = Svg(1200, 640)
    # Offline stage.
    s.rect(20, 20, 770, 120, REGION, sw=1.2, rx=8)
    s.text(36, 42, "离线阶段：原型库构建（学生训练前完成）", 13, "bold", MUTED, "start")
    offline = [
        (36, 120, GREY, "训练集图像", "弱增强"),
        (186, 110, GREY, "冻结教师", "提取特征与预测"),
        (326, 140, GREY, "可靠样本筛选", "预测正确且置信度高"),
        (496, 130, GREY, "球面K-Means", "按类别分别聚类"),
        (656, 120, BLUE, "多中心原型库", "每类K个中心"),
    ]
    for i, (x, w, style, title, sub) in enumerate(offline):
        s.box(x, 58, w, 62, style, title, [sub])
        if i:
            prev_x, prev_w = offline[i - 1][:2]
            s.arrow(f"M{prev_x + prev_w} 89 H{x - 1}")
    # Legend.
    s.rect(820, 20, 360, 120, REGION, sw=1.2, rx=8)
    s.text(836, 42, "图例", 13, "bold", MUTED, "start")
    s.rect(836, 56, 28, 16, GREY, rx=3)
    s.text(874, 69, "冻结模型，或沿用CRLD的部分", 12.5, anchor="start")
    s.rect(836, 82, 28, 16, BLUE, rx=3)
    s.text(874, 95, "本研究新增模块", 12.5, anchor="start")
    s.text(850, 121, "红字", 12.5, "bold", RED)
    s.text(874, 121, "CRLD中对应的原做法", 12.5, anchor="start")
    # Online stage.
    s.rect(20, 160, 1160, 460, REGION, sw=1.2, rx=8)
    s.text(36, 182, "在线阶段：学生训练", 13, "bold", MUTED, "start")
    s.box(36, 365, 100, 50, GREY, "输入图像")
    s.box(166, 250, 100, 56, GREY, "强视图", ["RandAugment"])
    s.box(166, 480, 100, 56, GREY, "弱视图", ["裁剪+翻转"])
    s.arrow("M136 390 H151 V278 H165")
    s.arrow("M151 390 V508 H165")
    s.box(296, 250, 110, 56, GREY, "冻结教师")
    s.box(296, 480, 110, 56, GREY, "冻结教师")
    s.arrow("M266 278 H295")
    s.arrow("M266 508 H295")
    # Target correction module.
    s.rect(446, 215, 330, 380, ("#F5F9FF", BLUE[1]), sw=1.2, rx=8, dash="6 4")
    s.text(560, 238, "目标修正模块（本研究新增）", 13, "bold", BLUE[1])
    s.box(466, 252, 290, 64, BLUE, "原型匹配", ["余弦相似度 → 类内Log-Mean-Exp → Softmax"])
    s.arrow("M406 278 H465")
    s.text(436, 270, "f_{s}、p_{s}", 12, fill=MUTED)
    s.arrow("M716 120 V251", BLUE[1])
    s.box(466, 366, 290, 76, BLUE, "样本级门控", ["不确定性 × 一致性 × 增益 × 集中度", "输出融合权重 α"])
    s.arrow("M611 316 V365", BLUE[1])
    s.text(619, 346, "p_{proto}", 12, fill=MUTED, anchor="start")
    s.arrow("M406 508 H426 V404 H465")
    s.text(416, 500, "p_{w}", 12, fill=MUTED)
    s.box(466, 492, 290, 76, BLUE, "修正目标", ["α·p_{proto} + (1−α)·p_{s}"], sw=2.2)
    s.arrow("M611 442 V491", BLUE[1])
    s.text(619, 472, "α", 12, fill=MUTED, anchor="start")
    # Student and losses.
    s.box(806, 250, 150, 64, GREY, "学生网络", ["输入弱视图、强视图"])
    s.arrow("M881 314 V359")
    s.text(889, 342, "s_{w}、s_{s}", 12, fill=MUTED, anchor="start")
    s.rect(806, 360, 360, 228, GREY)
    s.text(986, 384, "损失（沿用CRLD结构）", 14, "bold")
    s.text(822, 412, "标签监督：CE(s_{w}, y) + CE(s_{s}, y)", 12.5, anchor="start")
    s.text(822, 438, "弱–弱蒸馏：KL(p_{w} ‖ s_{w})", 12.5, anchor="start")
    s.text(822, 464, "跨视图蒸馏：KL(p_{w} ‖ s_{s}) + KL(p_{s} ‖ s_{w})", 12.5, anchor="start")
    s.rect(818, 482, 336, 92, BLUE, sw=2)
    s.text(832, 508, "强–强蒸馏：KL(修正目标 ‖ s_{s})", 13, "bold", anchor="start")
    s.text(832, 533, "CRLD中为 KL(p_{s} ‖ s_{s})", 12.5, fill=RED, anchor="start")
    s.text(832, 557, "其余三条路径与CRLD相同", 12.5, fill=MUTED, anchor="start")
    s.arrow("M756 530 H817", BLUE[1], sw=2.4)
    s.text(806, 608, "注：p_{w}、p_{s}为教师弱/强视图预测；s_{w}、s_{s}为学生弱/强视图输出", 11.5, fill=MUTED, anchor="start")
    s.save("fig2_mpkd.svg")


def figure3():
    s = Svg(1200, 640)
    stages = [(20, 340, "阶段一  类别对诊断"), (390, 490, "阶段二  教师分类头判别增强（本研究新增）"),
              (910, 270, "阶段三  学生蒸馏")]
    for x, w, title in stages:
        s.rect(x, 20, w, 600, REGION, sw=1.2, rx=8)
        s.rect(x, 20, w, 38, ("#F1F5F9", REGION[1]), sw=1.2, rx=8)
        s.text(x + w / 2, 45, title, 15, "bold")
    # Stage 1.
    s1 = [
        (80, 48, GREY, "训练集图像", []),
        (153, 48, GREY, "多次随机强增强", []),
        (226, 48, GREY, "冻结教师预测", []),
        (299, 60, GREY, "混淆矩阵", ["累计各类别之间的误判次数"]),
        (384, 66, ORANGE, "类间差异小的类别对", ["按误判次数取前N对"]),
    ]
    for i, (y, h, style, title, subs) in enumerate(s1):
        s.box(50, y, 280, h, style, title, subs)
        if i:
            prev_y, prev_h = s1[i - 1][:2]
            s.arrow(f"M190 {prev_y + prev_h} V{y - 1}")
    s.box(50, 476, 280, 44, ("#FFFFFF", MUTED), "检验：所选类别对中属于同一超类的比例",
          tsize=12.5, weight="normal", dash="5 4")
    s.arrow("M190 450 V475")
    s.rect(50, 548, 20, 14, GREY, rx=3)
    s.text(78, 560, "冻结模型或沿用部分", 12, anchor="start")
    s.rect(50, 574, 20, 14, ORANGE, rx=3)
    s.text(78, 586, "本研究新增", 12, anchor="start")
    # Stage 2.
    s.box(415, 80, 185, 56, GREY, "冻结特征提取网络", ["沿用原教师"])
    s.box(415, 166, 185, 56, GREY, "训练集特征", ["预先提取并缓存"])
    s.arrow("M507 136 V165")
    s.box(630, 80, 225, 56, GREY, "原分类头", ["提供参照输出"])
    s.box(630, 166, 225, 56, ORANGE, "调整中的分类头", ["以原分类头为初始值"])
    s.arrow("M600 194 H629")
    s.arrow("M612 194 V108 H629")
    s.box(415, 262, 215, 78, ORANGE, "间隔项", ["所选类别对中的样本：", "扩大真实类别与另一类别的间隔"])
    s.box(645, 262, 210, 78, ORANGE, "保持项", ["全部样本：", "输出分布与原教师保持一致"])
    s.arrow("M742 222 V261", ORANGE[1])
    s.arrow("M690 222 V242 H522 V261", ORANGE[1])
    s.arrow("M855 108 H868 V300 H856")
    s.arrow("M330 417 H375 V301 H414", ORANGE[1])
    s.box(480, 372, 310, 50, ORANGE, "联合优化，得到判别增强后的分类头", tsize=13.5, sw=2.2)
    s.arrow("M522 340 V371", ORANGE[1])
    s.arrow("M750 340 V371", ORANGE[1])
    # Schematic soft labels.
    s.text(635, 458, "教师软标签变化示意（真实类别：豹）", 12.5, "bold", MUTED)
    s.text(635, 476, "间隔项拉开豹与老虎，保持项使其余类别的概率基本不变", 11.5, fill=MUTED)
    groups = [(455, "增强前", (0.46, 0.38, 0.10)), (675, "增强后", (0.64, 0.20, 0.10))]
    colors = ("#C05621", "#F6AD55", "#9CA3AF")
    for gx, label, probs in groups:
        for j, (name, p, color) in enumerate(zip(("豹", "老虎", "狮子"), probs, colors)):
            bx, bh = gx + 52 * j, round(p * 100)
            s.items.append(f'<rect x="{bx}" y="{560 - bh}" width="34" height="{bh}" fill="{color}"/>')
            s.text(bx + 17, 556 - bh, f"{p:.2f}", 10.5, fill=MUTED)
            s.text(bx + 17, 576, name, 12)
        s.items.append(f'<line x1="{gx - 8}" y1="560" x2="{gx + 146}" y2="560" stroke="{MUTED}" stroke-width="1.2"/>')
        s.text(gx + 69, 602, label, 12.5, "bold")
    # Stage 3.
    s.box(935, 80, 220, 70, ORANGE, "判别增强后的教师", ["原特征提取网络 + 增强后的分类头"], ssize=11)
    s.arrow("M790 397 H895 V115 H934", ORANGE[1])
    s.box(935, 190, 220, 70, GREY, "CRLD框架蒸馏", ["损失结构与超参数不变"])
    s.arrow("M1045 150 V189")
    s.box(935, 300, 220, 50, GREY, "轻量学生模型")
    s.arrow("M1045 260 V299")
    s.rect(935, 390, 220, 112, ("#FFF5F5", RED), dash="5 4")
    s.text(1045, 416, "对比设置", 13.5, "bold", RED)
    s.text(1045, 442, "强基线：CRLD + 原始教师", 12)
    s.text(1045, 466, "对照：交叉熵微调分类头 + CRLD", 12)
    s.text(1045, 490, "其余设置均相同", 12, fill=MUTED)
    s.save("fig3_teacher_enhance.svg")


if __name__ == "__main__":
    figure1()
    figure2()
    figure3()
    print("written to", OUT)
