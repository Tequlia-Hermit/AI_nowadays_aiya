"""根据训练/评估结果自动生成实验报告（docx，控制在 5 页以内）。"""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.shared import Cm, Pt, RGBColor

from data import CLASSES, CLASSES_CN
from models import build_model, count_parameters

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(RES, "figures")
HIST = os.path.join(RES, "history")
MET = os.path.join(RES, "metrics")

RUNS = [
    ("baseline_basic", "基线 CNN", "基础"),
    ("resnet18_basic", "ResNet18", "基础"),
    ("se_resnet18_basic", "SE-ResNet18", "基础"),
    ("se_resnet18_strong", "SE-ResNet18", "强"),
]
FINAL_TAG = "se_resnet18_strong"
BODY = 9.5


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def set_cn_font(run, name="宋体", size=BODY, bold=False, color=None):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)
    if color:
        run.font.color.rgb = color


def para(doc, text, size=BODY, bold=False, first_indent=True, align=None,
         space_after=2.5, color=None, name="宋体", line=1.18):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = line
    if first_indent:
        p.paragraph_format.first_line_indent = Pt(size * 2)
    if align is not None:
        p.alignment = align
    run = p.add_run(text)
    set_cn_font(run, name=name, size=size, bold=bold, color=color)
    return p


def heading(doc, text, level=1):
    sizes = {1: 13, 2: 11}
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(7 if level == 1 else 4)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_cn_font(run, name="黑体", size=sizes[level], bold=True,
                color=RGBColor(0x1F, 0x33, 0x55))
    return p


def bullet(doc, text, size=BODY):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.line_spacing = 1.12
    run = p.add_run(text)
    set_cn_font(run, name="宋体", size=size)
    return p


def figure(doc, filename, caption, width=13.5):
    path = os.path.join(FIG, filename)
    if not os.path.exists(path):
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(path, width=Cm(width))
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_after = Pt(3)
    run = cap.add_run(caption)
    set_cn_font(run, name="宋体", size=8.5, color=RGBColor(0x55, 0x55, 0x55))


def table(doc, header, rows, widths=None, font_size=8.5):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        cell = t.rows[0].cells[i]
        cell.text = ""
        run = cell.paragraphs[0].add_run(h)
        cell.paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
        cell.paragraphs[0].paragraph_format.space_after = Pt(0)
        set_cn_font(run, name="黑体", size=font_size, bold=True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            run = cells[i].paragraphs[0].add_run(str(v))
            cells[i].paragraphs[0].alignment = WD_ALIGN_PARAGRAPH.CENTER
            cells[i].paragraphs[0].paragraph_format.space_after = Pt(0)
            set_cn_font(run, name="宋体", size=font_size)
    if widths:
        for row in t.rows:
            for i, w in enumerate(widths):
                row.cells[i].width = Cm(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return t


def add_hyperlink(paragraph, url, text, size=8.5):
    """在段落中插入可点击的外部超链接。"""
    r_id = paragraph.part.relate_to(url, RT.HYPERLINK, is_external=True)
    hyperlink = OxmlElement("w:hyperlink")
    hyperlink.set(qn("r:id"), r_id)
    run = OxmlElement("w:r")
    r_pr = OxmlElement("w:rPr")
    r_fonts = OxmlElement("w:rFonts")
    r_fonts.set(qn("w:ascii"), "Times New Roman")
    r_fonts.set(qn("w:eastAsia"), "宋体")
    color = OxmlElement("w:color")
    color.set(qn("w:val"), "1F4E79")
    underline = OxmlElement("w:u")
    underline.set(qn("w:val"), "single")
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), str(int(size * 2)))
    for e in (r_fonts, color, underline, sz):
        r_pr.append(e)
    run.append(r_pr)
    t = OxmlElement("w:t")
    t.text = text
    run.append(t)
    hyperlink.append(run)
    paragraph._p.append(hyperlink)


def main():
    histories = {tag: load_json(os.path.join(HIST, f"{tag}.json")) for tag, _, _ in RUNS}
    metrics = {tag: load_json(os.path.join(MET, f"{tag}.json")) for tag, _, _ in RUNS}
    final = metrics.get(FINAL_TAG)
    final_hist = histories.get(FINAL_TAG)
    assert final is not None and final_hist is not None, "缺少最终模型的评估结果，请先运行 train.py 与 evaluate.py"

    doc = Document()
    sec = doc.sections[0]
    sec.page_width = Cm(21.0)
    sec.page_height = Cm(29.7)
    sec.top_margin = Cm(1.9)
    sec.bottom_margin = Cm(1.9)
    sec.left_margin = Cm(2.2)
    sec.right_margin = Cm(2.2)

    # 标题与个人信息
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    title.paragraph_format.space_after = Pt(1)
    run = title.add_run("基于 SE-ResNet18 的 CIFAR-10 图像分类")
    set_cn_font(run, name="黑体", size=18, bold=True)
    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.paragraph_format.space_after = Pt(2)
    run = sub.add_run("当代人工智能作业三 实验报告")
    set_cn_font(run, name="黑体", size=10.5)
    info = doc.add_paragraph()
    info.alignment = WD_ALIGN_PARAGRAPH.CENTER
    info.paragraph_format.space_after = Pt(4)
    run = info.add_run("姓名：尚金朝　　学号：10245501440　　日期：2026 年 12 月")
    set_cn_font(run, name="宋体", size=9.5)

    repo_url = "https://github.com/Tequlia-Hermit/AI_nowadays_aiya/tree/master/homework3"
    link_p = doc.add_paragraph()
    link_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    link_p.paragraph_format.space_after = Pt(2)
    run = link_p.add_run("代码仓库：")
    set_cn_font(run, name="宋体", size=8.5, color=RGBColor(0x55, 0x55, 0x55))
    add_hyperlink(link_p, repo_url, repo_url, 8.5)

    heading(doc, "摘要")
    para(doc,
         "本实验在 CIFAR-10 上完成图像分类模型的完整设计与实现：以 VGG 风格小型 CNN 为基线，"
         "针对 32×32 输入改造 ResNet18 并引入 SE 通道注意力，结合随机裁剪、翻转、颜色抖动、旋转、"
         "Random Erasing 数据增强与 Label Smoothing、余弦退火、早停、混合精度训练。"
         f"最终模型测试准确率为 {final['test_acc']*100:.2f}%（Macro-F1 {final['macro_f1']*100:.2f}%），"
         f"较基线提升 {(final['test_acc']-metrics['baseline_basic']['test_acc'])*100:.2f} 个百分点。"
         "并通过混淆矩阵、误分类样本与 Grad-CAM 分析了模型的错误模式与关注区域。", size=BODY)
    kw = doc.add_paragraph()
    kw.paragraph_format.space_after = Pt(3)
    run = kw.add_run("关键词：")
    set_cn_font(run, name="黑体", size=BODY, bold=True)
    run = kw.add_run("CIFAR-10；ResNet；SE 注意力；数据增强；Grad-CAM")
    set_cn_font(run, name="宋体", size=BODY)

    # 1
    heading(doc, "1 任务与数据集")
    para(doc,
         "CIFAR-10 包含 60,000 张 32×32 彩色图像，共 10 个类别（飞机、汽车、鸟、猫、鹿、狗、青蛙、马、船、卡车），"
         "官方训练集 50,000 张、测试集 10,000 张。本实验从训练集中按固定种子随机抽取 5,000 张作为验证集用于调参与早停，"
         "其余 45,000 张用于训练；测试集仅用于最终评估，不参与任何调参。")
    para(doc,
         "预处理为 ToTensor + Normalize（均值 (0.4914, 0.4822, 0.4465)，标准差 (0.2023, 0.2010, 0.2021)）。"
         "训练增强分三档：none；basic（padding=4 随机裁剪 + 水平翻转）；"
         "strong（basic + 颜色抖动 + ±10° 旋转 + p=0.25 的 Random Erasing）。验证与测试仅做归一化。")

    # 2
    heading(doc, "2 模型设计")
    heading(doc, "2.1 基线模型", 2)
    para(doc,
         "基线为 VGG 风格小型 CNN：三个卷积阶段各含两个 3×3 卷积 + BatchNorm + ReLU，通道数 32/64/128，"
         "阶段间 2×2 最大池化；全局平均池化后经 Dropout(0.3) 与全连接层输出 10 类，参数量仅 0.29M。")
    heading(doc, "2.2 ResNet 与 SE 通道注意力", 2)
    para(doc,
         "ResNet 通过残差映射 F(x)=H(x)−x 与恒等捷径 y=F(x)+x 缓解深层网络的梯度消失与退化。"
         "针对 32×32 输入，本文去掉 ImageNet 版本的 7×7 卷积与最大池化，改用 3×3 stem，"
         "stage2–4 以 stride=2 下采样，最终特征图为 4×4。"
         "SE 模块先全局平均池化得到通道描述子，经降维比 16 的两层全连接与 Sigmoid 得到通道权重，"
         "对特征逐通道加权（x̃_c=s_c·x_c），以很小的开销实现通道重标定；"
         "本文将其放在每个残差块第二个卷积之后、残差相加之前。普通 ResNet18 消融版本仅把 SE 换成恒等映射。")
    heading(doc, "2.3 网络结构", 2)
    table(doc,
          ["阶段", "输出尺寸", "结构", "通道数"],
          [["stem", "32×32", "3×3 Conv + BN + ReLU", "64"],
           ["layer1", "32×32", "2 × BasicBlock(含 SE)", "64"],
           ["layer2", "16×16", "2 × BasicBlock(含 SE), stride=2", "128"],
           ["layer3", "8×8", "2 × BasicBlock(含 SE), stride=2", "256"],
           ["layer4", "4×4", "2 × BasicBlock(含 SE), stride=2", "512"],
           ["head", "1×1", "GAP + FC", "10"]],
          widths=[2.0, 2.2, 7.4, 2.2], font_size=8)

    # 3
    heading(doc, "3 训练策略")
    bullet(doc, "损失函数：Label Smoothing（ε=0.1）交叉熵，q_i=(1−ε)y_i+ε/K，抑制过度自信、改善泛化。")
    bullet(doc, "优化器：SGD + Momentum(0.9) + Nesterov，权重衰减 5×10⁻⁴，初始学习率 0.1，Batch Size 128。")
    bullet(doc, "学习率：前 3 个 epoch 线性 warmup，随后余弦退火至 0；验证准确率连续 20 epoch 不提升则早停。")
    bullet(doc, "训练加速：torch.amp 混合精度；所有卷积后接 BatchNorm，基线与分类头前使用 Dropout。")

    # 4
    heading(doc, "4 实验设置")
    para(doc,
         "实验环境为 Python 3.13、PyTorch 2.11、CUDA 12.8，GPU 为 NVIDIA RTX 4060 Laptop（8 GB）。"
         "基线训练 30 epoch；改进模型训练 40 epoch（基础增强）或 80 epoch（强增强），其余超参数一致，见下表。")
    table(doc,
          ["配置项", "基线 CNN", "SE-ResNet18（最终）"],
          [["输入尺寸 / Batch", "32×32 / 128", "32×32 / 128"],
           ["Epochs", "30", "80"],
           ["优化器 / 初始 lr", "SGD / 0.1", "SGD / 0.1"],
           ["权重衰减 / 平滑", "5e-4 / 0.1", "5e-4 / 0.1"],
           ["数据增强", "basic", "strong"],
           ["随机种子", "42", "42"]],
          widths=[4.3, 4.0, 4.6], font_size=8)

    # 5
    heading(doc, "5 结果与分析")
    heading(doc, "5.1 训练过程", 2)
    figure(doc, f"curves_{FINAL_TAG}.png",
           "图 1  SE-ResNet18 训练/验证损失与准确率曲线（80 个 epoch）", width=13.8)
    acc_gap = final_hist["epochs"][-1]["train_acc"] - final_hist["epochs"][-1]["val_acc"]
    para(doc,
         f"训练与验证损失同步下降，余弦退火后期验证准确率稳定在 95% 以上，最佳验证准确率 "
         f"{final_hist['best_val_acc']*100:.2f}%（第 {final_hist['best_epoch']} 个 epoch）。"
         f"最后 epoch 训练/验证准确率相差约 {acc_gap*100:.1f} 个百分点，说明增强、权重衰减、"
         "Label Smoothing 与 Dropout 的联合正则化有效抑制了过拟合；训练中后期训练损失略高于验证损失，"
         "是训练阶段随机增强与 Dropout 带来的正常现象。")

    heading(doc, "5.2 总体与每类准确率", 2)
    per_class = final["per_class_acc"]
    para(doc,
         f"最终模型在 10,000 张测试图像上总体准确率 {final['test_acc']*100:.2f}%，"
         f"Macro-F1 {final['macro_f1']*100:.2f}%；各类别准确率见表 3。汽车最高（98.20%），"
         "猫最低（90.80%）：交通工具轮廓规整、背景单一，而猫狗姿态多变、纹理相似且背景复杂。")
    rows = []
    for i in range(5):
        c1, c2 = CLASSES_CN[i], CLASSES_CN[i + 5]
        k1, k2 = CLASSES[i], CLASSES[i + 5]
        rows.append([f"{c1}（{k1}）", f"{per_class[k1]*100:.2f}",
                     f"{c2}（{k2}）", f"{per_class[k2]*100:.2f}"])
    table(doc, ["类别", "准确率 (%)", "类别", "准确率 (%)"], rows,
          widths=[4.4, 2.6, 4.4, 2.6], font_size=8)

    heading(doc, "5.3 混淆矩阵", 2)
    figure(doc, f"confusion_matrix_norm_{FINAL_TAG}.png",
           "图 2  归一化混淆矩阵（行为真实类别，列为预测类别）", width=9.6)
    pairs = final["confusion_pairs"][:4]
    pair_text = "；".join([f"{a}→{b} {n} 张" for n, a, b in pairs])
    para(doc,
         f"主要混淆对为：{pair_text}。猫与狗毛发纹理、体型和姿态高度相似；飞机与船都呈现"
         "“小目标 + 天空/水面背景”，轮廓与上下文接近；青蛙被误判为猫多与草地背景下的姿态、纹理混淆有关。"
         "在 32×32 下细节损失严重，仅凭全局形状难以区分；汽车与卡车的混淆主要来自远处小型车辆的尺度模糊。")

    heading(doc, "5.4 模型与策略对比", 2)
    rows = []
    for tag, label, aug in RUNS:
        h, m = histories.get(tag), metrics.get(tag)
        if h is None:
            continue
        n_ep = len(h["epochs"])
        n_param = count_parameters(build_model(h["config"]["model"])) / 1e6
        rows.append([label, f"{n_param:.2f}M", aug, n_ep,
                     f"{h['best_val_acc']*100:.2f}",
                     f"{m['test_acc']*100:.2f}" if m else "—",
                     f"{m['macro_f1']*100:.2f}" if m else "—",
                     f"{h['train_time']/60:.1f}"])
    table(doc, ["模型", "参数量", "增强", "Epochs", "验证 acc (%)",
                "测试 acc (%)", "F1 (%)", "时长 (min)"],
          rows, widths=[3.3, 1.8, 1.4, 1.5, 2.6, 2.5, 2.2, 2.2], font_size=8)
    b = metrics.get("baseline_basic")
    r = metrics.get("resnet18_basic")
    s = metrics.get("se_resnet18_basic")
    vr = histories["resnet18_basic"]["best_val_acc"] * 100
    vs = histories["se_resnet18_basic"]["best_val_acc"] * 100
    para(doc,
         "由表 4 可得三点结论。其一，残差结构收益最大：基础增强下 ResNet18 将测试准确率由 "
         f"{b['test_acc']*100:.2f}% 提升到 {r['test_acc']*100:.2f}%，说明深层特征与恒等捷径有效增强了表达能力。"
         f"其二，SE 的增益有限且存在波动：验证集上 {vs:.2f}% 略低于 ResNet18 的 {vr:.2f}%，"
         f"但测试集上高 {(s['test_acc']-r['test_acc'])*100:.2f} 个百分点（{s['test_acc']*100:.2f}% vs "
         f"{r['test_acc']*100:.2f}%），处于单次训练的随机波动范围内，说明在该数据集上通道注意力的边际收益较小，"
         "但几乎不增加开销，可作为默认组件。其三，强增强 + 80 epoch 将准确率进一步推至 "
         f"{final['test_acc']*100:.2f}%，说明更强的正则化与更充分训练能进一步降低泛化误差。")

    heading(doc, "5.5 误分类样本分析", 2)
    figure(doc, f"misclassified_{FINAL_TAG}.png",
           "图 3  高置信度误分类样本（按预测置信度排序）", width=14.6)
    para(doc,
         "误分类可归纳为四类：（1）类间高度相似，如猫狗互相混淆，毛发、体型与姿态在 32×32 下几乎一致；"
         "（2）目标过小或被遮挡，如小尺寸飞机被误判为鸟；（3）背景主导，模型依赖草地、天空、水面等上下文，"
         "如草地中的鹿被判为鸟或狗、天空/水面中的船被判为飞机；（4）图像模糊、逆光或标注歧义，接近数据噪声上限。"
         "前两类需更强的主干与更高分辨率特征，第三类可通过注意力与背景增广改善。")

    heading(doc, "5.6 Grad-CAM 可解释性分析", 2)
    figure(doc, f"gradcam_{FINAL_TAG}.png",
           "图 4  Grad-CAM 可视化（左：原图，右：关注区域，红色越深贡献越大）", width=11.6)
    para(doc,
         "Grad-CAM 利用 layer4 最后一个残差块的梯度对特征图加权，得到类别相关的关注热力图。"
         "正确分类样本的高响应区域基本集中在目标主体上（飞机的机身、船的船体、动物的躯干），"
         "说明模型学到了有语义的区域而非单纯依赖背景；误分类样本的热力图往往分散在背景或多个物体上，"
         "与前面的误差分析一致，也为引入更强的注意力或背景抑制提供了依据。")

    # 6
    heading(doc, "6 总结与改进方向")
    para(doc,
         f"本实验完成了数据处理、模型设计、训练调优与评估解释的完整闭环，SE-ResNet18 在测试集上取得 "
         f"{final['test_acc']*100:.2f}% 的准确率。消融表明：残差结构是性能提升的主要来源，SE 注意力带来小幅但"
         "不够稳定的增益，强增强与更长训练进一步改善泛化。仍存在以下改进空间：")
    bullet(doc, "训练预算有限（80 epoch），延长至 200 epoch 并配合 CutMix/Mixup 通常可再提升 1–2 个百分点。")
    bullet(doc, "仅比较 basic/strong 两档增强，尚未量化单一增强的边际贡献；可系统做增强消融。")
    bullet(doc, "可尝试 CBAM、Non-local/自注意力，并结合 TTA、EMA 与多模型集成进一步降低方差。")

    # 7
    heading(doc, "7 复现说明")
    para(doc,
         "代码按功能拆分为 data.py、models.py、train.py、evaluate.py、gradcam.py、plot_curves.py，"
         "随机种子固定为 42；日志、权重、指标与图片分别保存在 results/ 下的 history、checkpoints、metrics、figures。"
         "完整运行命令见项目根目录 README.md，按顺序执行即可复现全部结果。")

    out = os.path.join(ROOT, "实验报告.docx")
    try:
        doc.save(out)
    except PermissionError:
        out = os.path.join(ROOT, "实验报告_尚金朝.docx")
        doc.save(out)
    print("报告已生成：", out)


if __name__ == "__main__":
    main()
