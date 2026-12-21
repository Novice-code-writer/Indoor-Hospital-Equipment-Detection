"""Apply the author's two-stage hardware correction to replies only."""
import json, shutil
from experiments.scripts.shared.revision_paths import BASE, RECORDS
from experiments.scripts.documentation.apply_source_metadata import word_edit
from experiments.scripts.documentation.complete_source_metadata import sha

UPDATES = {
41: '【硬件信息已按作者确认更正】感谢编辑的建议，原“2 GiB GPU”属于硬件信息误写，现统一说明两个运行阶段：前期运行与调试使用Intel Core i5-4590（3.30 GHz，4核4线程）、16 GB内存和Intel HD Graphics 4600集成显卡，共享系统内存；因运行耗时较长，后期迁移至Intel Core i7-14700KF（20核28线程）、32 GB内存（16 GB × 2，5600 MT/s）、NVIDIA GeForce RTX 5090 D v2工作站补跑，显存由驱动报告为24,455 MiB，驱动版本610.62，操作系统为Windows 11专业版64位（内部版本26100）。后期工作站采用ASUS PRIME Z790-V AX主板及KINGSTON SNV3S2000G 2 TB硬盘。当前GPT配置与既有图像生成记录继续分别表述，draw.io版本按作者确认不再列为待办。本次更正涉及硬件身份与运行阶段，原实验数值保持不变。',
71: 'Thank you for your comment. The statement that the experiments used a GPU with 2 GiB of VRAM was a hardware-description error. The work used two stages of computing resources. Initial runs and debugging were performed on an Intel Core i5-4590 system (3.30 GHz, 4 cores and 4 threads) with 16 GB of RAM and Intel HD Graphics 4600 integrated graphics using shared system memory. Because execution on this system was time-consuming, subsequent supplementary runs were moved to a workstation with an Intel Core i7-14700KF processor (20 cores and 28 threads), 32 GB of RAM running at 5600 MT/s, and an NVIDIA GeForce RTX 5090 D v2 GPU with 24,455 MiB of driver-reported memory. The latter workstation used NVIDIA driver 610.62 and 64-bit Windows 11 Pro, build 26100. The migration was made to reduce execution time; the previously stated 2 GiB VRAM specification was not a hardware-selection criterion. This correction concerns the hardware description and does not alter the reported experimental values.',
164: '【计时、资源与精度敏感性答复及硬件信息已更正】感谢审稿人3的建议，原“2 GiB GPU”属于误写。前期运行与调试使用Intel Core i5-4590、16 GB内存及Intel HD Graphics 4600核显；因耗时较长，后期补跑迁移至Intel Core i7-14700KF、32 GB内存（5600 MT/s）、NVIDIA GeForce RTX 5090 D v2工作站，驱动报告显存24,455 MiB，驱动版本610.62，系统为Windows 11专业版64位、内部版本26100。两个阶段分别说明，不将核显共享内存表述为独立显存。我已经补充材料表23的五组时延条件与输出舍入结果、表24的参数/计算/存储预算及表26的分数/坐标扰动评价，逐帧记录和计算程序按功能归档。正文原单次200帧计时结果保留；新增材料分别用于时延响应、资源预算和输出敏感性分析。表23对既有输出作binary16舍入，表26采用分数±0.005与坐标0.25像素扰动，其分析范围与GPU FP16网络执行分别界定。设备信息更正不改变计时条件、精度设置或原指标；吞吐率、检测精度和时序关联指标按各自记录解释，不以更正后的设备名称替代逐次运行归属记录，也不由数值分析推定新增硬件实测。'
}

def main():
    out = RECORDS/'hardware_reply_correction_20261218'
    out.mkdir(exist_ok=True)
    target = next(p for p in BASE.glob('*12.19*.docx') if not p.name.startswith('~'))
    backup = out/'review_before.docx'
    if backup.exists():
        assert sha(backup)==sha(target), 'Existing backup differs; inspect before replaying.'
    else:
        shutil.copy2(target, backup)
    protected = [p for p in BASE.glob('*manuscript.docx') if not p.name.startswith('~')] + list(BASE.glob('*Materials.xlsx'))
    frozen = {str(p):sha(p) for p in protected}
    changes = word_edit(target, UPDATES)
    assert all(sha(p)==h for p,h in frozen.items())
    audit = dict(files=[dict(path=str(target),backup=str(backup),before_sha256=sha(backup),after_sha256=sha(target))],updates=changes,unchanged_files=frozen,source='Author-confirmed hardware correction in chat; no new benchmark attribution inferred.')
    (out/'change_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'README.md').write_text('Hardware correction to response paragraphs 41, 71 and 164 only. Author confirmed initial integrated-graphics system and later RTX 5090 D v2 workstation. Original reviewer questions, DOI replies, manuscript, materials workbook and experimental values were not edited. change_audit.json records before/after text and hashes; review_before.docx is an internal backup.\n',encoding='utf-8')
    print(target)

if __name__=='__main__':main()
